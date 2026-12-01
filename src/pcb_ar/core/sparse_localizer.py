'''稀疏关键帧定位与“稀疏 + 全图”混合跟踪。

默认用关键帧 ORB 数据库恢复板坐标；若项目同时有低分辨率总览，则周期性用
全图跟踪做校验，在稀疏结果失败或明显不一致时回退到全图结果。
'''

from __future__ import annotations
import math
import time
from dataclasses import dataclass
from typing import Any
import cv2
import numpy as np
from pcb_ar.core.geo import (as_homography, blend_similarity, decompose_similarity, invert_affine, is_valid_similarity)
from pcb_ar.core.board_codes import (CodeConfig, CodeSet, extract_codes, match_codes)
from pcb_ar.core.quad_regions import (boxes_on_quads, detect_quads, match_quads, refine_with_quads)
from pcb_ar.core.sparse_map import (FeatureSet, SparseMap, global_descriptor)
from pcb_ar.core.tracker import GlobalLocalTracker, TrackResult

@dataclass
class SparseLocalizerConfig:
    match_width: 'int' = 1200
    live_features: 'int' = 1800
    ratio: 'float' = 0.76
    min_matches: 'int' = 18
    min_inliers: 'int' = 14
    ransac_px: 'float' = 4.0
    top_k: 'int' = 4
    smoothing: 'float' = 0.65
    max_lost_frames: 'int' = 8
    max_translation_jump: 'float' = 80.0
    max_rotation_jump_deg: 'float' = 8.0
    vote_distance: 'int' = 48
    vote_per_keyframe: 'int' = 500
    vote_query: 'int' = 900
    use_codes: 'bool' = True
    code_candidates: 'int' = 6
    code_min_inliers: 'int' = 12
    use_quads: 'bool' = True
    quad_candidates: 'int' = 6
    snap_to_quads: 'bool' = True
    snap_interval: 'int' = 6

class SparseLocalizer:
    def __init__(self, sparse_map: 'SparseMap', config: 'SparseLocalizerConfig | None'=None) -> 'None':
        if sparse_map.count == 0:
            raise ValueError('稀疏地图没有关键帧')
        self.map = sparse_map
        self.config = config or SparseLocalizerConfig()
        keyframes = sparse_map.sorted_keyframes()
        self._keyframes = keyframes
        per = max(50, int(self.config.vote_per_keyframe))
        descs, owners = [], []
        for i, k in enumerate(keyframes):
            n = k.descriptors.shape[0]
            if n == 0:
                continue
            pick = np.linspace(0, n - 1, min(n, per)).astype(np.int64) if n > per else slice(None)
            sub = k.descriptors[pick]
            descs.append(sub)
            owners.append(np.full(sub.shape[0], i, np.int32))
        self._all_desc = np.vstack(descs) if descs else np.zeros((0, 32), np.uint8)
        self._all_owner = np.concatenate(owners) if owners else np.zeros(0, np.int32)
        self._code_config = CodeConfig()
        self._kf_codes = {}
        self._kf_quads = {}
        self._anchor_ids = []
        self._anchor_boxes = np.zeros((0, 4), np.float64)
        self._snap_ids = []
        self._snap_keyframe = -1
        self._snap_counter = 0
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self._orb = cv2.ORB_create(nfeatures=self.config.live_features, scaleFactor=1.2, nlevels=8, edgeThreshold=19, patchSize=31, fastThreshold=12)
        self._global = sparse_map.global_descriptors()
        self.last_matrix = None
        self.last_result = None
        self.lost_frames = 0
        self.last_keyframe = -1

    def reset(self) -> 'None':
        self.last_matrix = None
        self.last_result = None
        self.lost_frames = 0
        self.last_keyframe = -1
        self._reset_snap()

    def set_anchor_boxes(self, ids: 'list[str]', boxes) -> 'None':
        '''已标注元件框（板坐标 x, y, w, h），用于和实时画面里的元件四边形绑定。'''

        arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4) if len(ids) else np.zeros((0, 4), np.float64)
        self._anchor_ids = [str(i) for i in ids]
        self._anchor_boxes = arr
        self._reset_snap()

    def _reset_snap(self) -> 'None':
        self._snap_ids = []
        self._snap_keyframe = -1
        self._snap_counter = 0

    def _update_snap(self, frame: 'np.ndarray', board_to_live: 'np.ndarray', keyframe_index: 'int') -> 'None':
        if keyframe_index != self._snap_keyframe:
            self._snap_keyframe = keyframe_index
            self._snap_counter = 0
        self._snap_counter += 1
        if (self._snap_counter - 1) % max(1, self.config.snap_interval) != 0:
            return
        self._snap_ids = []
        if keyframe_index < 0:
            return
        ref = self._keyframe_quads(keyframe_index)
        if ref:
            if not any((q.is_component for q in ref)):
                return
        m = as_homography(board_to_live)
        pose = as_homography(self._keyframes[keyframe_index].pose)
        live_to_kf = np.linalg.inv(pose) @ np.linalg.inv(m)
        try:
            live = detect_quads(frame)
            refined, pairs = refine_with_quads(live, ref, live_to_kf)
        except Exception:
            return
        if refined is None:
            return
        matched = [live[k] for k, _r in pairs]
        boxes, ids = self._anchor_boxes, self._anchor_ids
        self._snap_ids = [ids[bi] for bi, _k in boxes_on_quads(m, boxes, matched)]

    def track(self, frame: 'np.ndarray') -> 'TrackResult':
        started = time.perf_counter()
        if frame is None or frame.size == 0:
            return self._failure('空帧', started)
        features = self._extract(frame)
        live_h, live_w = frame.shape[:2]
        candidates = self._candidate_indices(features, live_w, live_h)
        best = self._match_orb_candidates(features, candidates)
        method = '稀疏关键帧定位'
        source = 'sparse'
        live_to_board = None
        inliers = match_count = 0
        keyframe_index = -1
        if best is not None:
            _score, keyframe_index, matrix_work, inliers, match_count = best
            keyframe = self._keyframes[keyframe_index]
            h_work = np.eye(3, dtype=np.float64)
            h_work[:2, :] = matrix_work
            matrix_full = (h_work @ np.diag([features.scale, features.scale, 1.0]))[:2, :].astype(np.float32)
            if is_valid_similarity(matrix_full):
                live_to_board = as_homography(keyframe.pose) @ as_homography(matrix_full)
        if live_to_board is None and self.config.use_codes:
            code = self._match_codes(frame, candidates)
            if code is not None:
                keyframe_index, live_to_board, inliers = code
                match_count = inliers
                method = '基元码定位'
                source = 'codes'
        if live_to_board is None and self.config.use_quads:
            quad = self._match_quads(frame, candidates)
            if quad is not None:
                keyframe_index, live_to_board, inliers = quad
                match_count = inliers
                method = '元件四边形定位'
                source = 'quads'
        if live_to_board is None:
            return self._failure('未匹配到稀疏关键帧', started, inliers, match_count)
        if not self._overlaps_board(live_to_board, live_w, live_h):
            return self._failure('匹配位置超出板图范围', started, inliers, match_count)
        return self._success(live_to_board, keyframe_index, inliers, match_count, method, source, live_w, started, frame)

    def _match_orb_candidates(self, features: 'FeatureSet', candidates: 'list[int]') -> 'tuple[float, int, np.ndarray, int, int] | None':
        if features.descriptors.shape[0] < self.config.min_matches:
            return
        best = None
        for keyframe_index in candidates:
            keyframe = self._keyframes[keyframe_index]
            if keyframe.descriptors.shape[0] < self.config.min_matches:
                continue
            matches = self._match(features.descriptors, keyframe.descriptors)
            if len(matches) < self.config.min_matches:
                continue
            src = np.float32([features.keypoints[m.queryIdx] for m in matches]).reshape(-1, 2)
            dst = np.float32([keyframe.keypoints[m.trainIdx] for m in matches]).reshape(-1, 2)
            matrix_work, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=self.config.ransac_px, maxIters=3500, confidence=0.997, refineIters=10)
            if matrix_work is not None:
                if mask is None:
                    continue
            inliers = int(mask.sum())
            if inliers < self.config.min_inliers:
                continue
            score = inliers + (60 if keyframe_index == self.last_keyframe else 0)
            if best is None or score > best[0]:
                best = float(score), keyframe_index, matrix_work, inliers, len(matches)
            if keyframe_index == self.last_keyframe and inliers >= 60:
                return best
            if not inliers >= 100:
                continue
            return best
        return best

    def _keyframe_codes(self, index: 'int') -> 'CodeSet | None':
        if index not in self._kf_codes:
            try:
                image = self.map.load_keyframe_image(self._keyframes[index])
                self._kf_codes[index] = extract_codes(image, self._code_config)
            except Exception:
                self._kf_codes[index] = None
        return self._kf_codes[index]

    def _match_codes(self, frame: 'np.ndarray', candidates: 'list[int]') -> 'tuple[int, np.ndarray, int] | None':
        '''基元码：同一倍率下按“组合码”查表投票定位（与扫描拍照时的对位方法相同）。'''

        if not candidates:
            return
        live_w = frame.shape[1]
        cache = {}
        best = None
        for index in candidates[:max(1, self.config.code_candidates)]:
            ref = self._keyframe_codes(index)
            if not ref is None or ref.count == 0:
                continue
            kf_w = int(self._keyframes[index].shape[1])
            if kf_w not in cache:
                s = kf_w / float(max(1, live_w))
                work = frame if abs(s - 1.0) < 0.001 else cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
                cache[kf_w] = extract_codes(work, self._code_config), s
            query, s = cache[kf_w]
            try:
                cm = match_codes(query, ref, self._code_config)
            except Exception:
                continue
            if cm.ok and cm.matrix is not None:
                if cm.inliers < self.config.code_min_inliers:
                    continue
            live_to_kf = cm.matrix @ np.diag([s, s, 1.0])
            if not is_valid_similarity(live_to_kf[:2, :].astype(np.float32)):
                continue
            if best is not None and not cm.inliers > best[2]:
                continue
            best = index, as_homography(self._keyframes[index].pose) @ live_to_kf, int(cm.inliers)
            continue
        return best

    def _keyframe_quads(self, index: 'int') -> 'list | None':
        if index not in self._kf_quads:
            try:
                self._kf_quads[index] = detect_quads(self.map.load_keyframe_image(self._keyframes[index]))
            except Exception:
                self._kf_quads[index] = None
        return self._kf_quads[index]

    def _match_quads(self, frame: 'np.ndarray', candidates: 'list[int]') -> 'tuple[int, np.ndarray, int] | None':
        if not candidates:
            return
        live_w = frame.shape[1]
        cache = {}
        best = None
        for index in candidates[:max(1, self.config.quad_candidates)]:
            ref = self._keyframe_quads(index)
            if not ref:
                continue
            kf_w = int(self._keyframes[index].shape[1])
            if kf_w not in cache:
                s = kf_w / float(max(1, live_w))
                work = frame if abs(s - 1.0) < 0.001 else cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
                cache[kf_w] = detect_quads(work), s
            query, s = cache[kf_w]
            qm = match_quads(query, ref)
            if qm is None:
                continue
            live_to_kf = as_homography(qm.matrix) @ np.diag([s, s, 1.0])
            if not is_valid_similarity(live_to_kf[:2, :].astype(np.float32)):
                continue
            if best is not None and not qm.inliers > best[2]:
                continue
            best = index, as_homography(self._keyframes[index].pose) @ live_to_kf, int(qm.inliers)
            continue
        return best

    def _success(self, live_to_board: 'np.ndarray', keyframe_index: 'int', inliers: 'int', match_count: 'int', method: 'str', source: 'str', live_w: 'int', started: 'float', frame: 'np.ndarray | None'=None) -> 'TrackResult':
        board_to_live = invert_affine(live_to_board).astype(np.float32)
        alpha = self.config.smoothing
        if self.last_matrix is not None and self._large_change(self.last_matrix, board_to_live, live_w):
            alpha = 1.0
        smoothed = blend_similarity(self.last_matrix, board_to_live, alpha, pivot=(self.map.board_width / 2.0, self.map.board_height / 2.0))
        self.last_matrix = smoothed
        if keyframe_index >= 0:
            self.last_keyframe = keyframe_index
        self.lost_frames = 0
        confidence = float(np.clip(0.55 * (inliers / max(match_count, 1)) + 0.45 * min(1.0, inliers / 45.0), 0.0, 1.0))
        output = smoothed.copy()
        diagnostics = {'source': 'sparse', 'method': source, 'keyframe_index': keyframe_index}
        if self.config.snap_to_quads and frame is not None and self._anchor_boxes.shape[0] > 0:
            self._update_snap(frame, smoothed, keyframe_index)
            diagnostics['quad_bound'] = len(self._snap_ids)
            diagnostics['quad_bound_ids'] = list(self._snap_ids)
        scale, theta, _ = decompose_similarity(board_to_live)
        result = TrackResult(matrix=output, state='locked', confidence=confidence, inliers=inliers, matches=match_count, latency_ms=(time.perf_counter() - started) * 1000.0, message=method, scale=scale, rotation_deg=math.degrees(theta), diagnostics=diagnostics)
        self.last_result = result
        return result

    def _extract(self, frame: 'np.ndarray') -> 'FeatureSet':
        h, w = frame.shape[:2]
        scale = min(1.0, self.config.match_width / float(w))
        if scale < 1.0:
            work = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            work = frame.copy()
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        gray = self._clahe.apply(gray)
        kps, des = self._orb.detectAndCompute(gray, None)
        if des is None:
            des = np.zeros((0, 32), dtype=np.uint8)
            points = np.zeros((0, 2), dtype=np.float32)
        else:
            points = np.float32([[kp.pt[0], kp.pt[1]] for kp in kps]).reshape(-1, 2)
        return FeatureSet(image=work, gray=gray, scale=scale, keypoints=points, descriptors=des, global_descriptor=global_descriptor(work))

    def _candidate_indices(self, features: 'FeatureSet', live_w: 'int'=0, live_h: 'int'=0) -> 'list[int]':
        keyframes = self._keyframes
        count = len(keyframes)
        if count == 0:
            return []
        candidates = []
        if 0 <= self.last_keyframe < count:
            candidates.append(self.last_keyframe)
        limit = max(1, self.config.top_k) + 2
        if self.last_matrix is not None:
            if live_w > 0 and live_h > 0:
                for index in self._overlapping_keyframes(self.last_matrix, live_w, live_h):
                    if index not in candidates:
                        candidates.append(index)
                    if len(candidates) >= limit:
                        break
            else:
                for index in self._vote_keyframes(features):
                    if index not in candidates:
                        candidates.append(index)
                    if len(candidates) >= limit:
                        break
        if self._global.shape[0] == count:
            distance = np.count_nonzero(self._global != features.global_descriptor.reshape(1, -1), axis=1)
            ranked = np.argsort(distance).tolist()
            for index in ranked[:2]:
                if index not in candidates:
                    candidates.append(int(index))
        if not candidates:
            candidates = list(range(min(count, self.config.top_k)))
        return candidates

    def _overlapping_keyframes(self, board_to_live: 'np.ndarray', live_w: 'int', live_h: 'int') -> 'list[int]':
        corners = np.float32([[0, 0], [live_w, 0], [live_w, live_h], [0, live_h]]).reshape(-1, 1, 2)
        footprint = cv2.transform(corners, invert_affine(board_to_live)[:2, :]).reshape(-1, 2).astype(np.float32)
        scored = []
        for index, keyframe in enumerate(self._keyframes):
            cov = np.asarray(keyframe.coverage, dtype=np.float32).reshape(-1, 2)
            if cov.shape[0] < 3:
                continue
            try:
                area, _ = cv2.intersectConvexConvex(footprint, cov)
            except cv2.error:
                continue
            if area > 0:
                scored.append((float(area), index))
        scored.sort(reverse=True)
        return [index for _area, index in scored]

    def _vote_keyframes(self, features: 'FeatureSet') -> 'list[int]':
        if self._all_desc.shape[0] == 0 or features.descriptors.shape[0] == 0:
            return []
        query = features.descriptors
        if query.shape[0] > self.config.vote_query:
            query = query[np.linspace(0, query.shape[0] - 1, self.config.vote_query).astype(np.int64)]
        matches = self._matcher.match(query, self._all_desc)
        if not matches:
            return []
        train = np.fromiter((m.trainIdx for m in matches), dtype=np.int64, count=len(matches))
        dist = np.fromiter((m.distance for m in matches), dtype=np.float32, count=len(matches))
        owners = self._all_owner[train[dist <= self.config.vote_distance]]
        if owners.size == 0:
            return []
        votes = np.bincount(owners, minlength=len(self._keyframes))
        order = np.argsort(-votes, kind='stable')
        return [int(i) for i in order if votes[i] > 0]

    def _match(self, query: 'np.ndarray', train: 'np.ndarray') -> 'list[cv2.DMatch]':
        knn = self._matcher.knnMatch(query, train, k=2)
        good = []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < self.config.ratio * n.distance:
                good.append(m)
        return good

    def _overlaps_board(self, live_to_board: 'np.ndarray', width: 'int', height: 'int') -> 'bool':
        corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]]).reshape(-1, 2)
        warped = cv2.transform(corners.reshape(-1, 1, 2), as_homography(live_to_board)[:2, :]).reshape(-1, 2)
        x1, y1 = warped[:, 0].min(), warped[:, 1].min()
        x2, y2 = warped[:, 0].max(), warped[:, 1].max()
        return x2 > -50 and y2 > -50 and x1 < self.map.board_width + 50 and y1 < self.map.board_height + 50

    def _large_change(self, previous: 'np.ndarray', current: 'np.ndarray', live_w: 'int') -> 'bool':
        center = np.float32([[self.map.board_width / 2.0, self.map.board_height / 2.0]])
        prev_center = cv2.transform(center.reshape(-1, 1, 2), previous[:2, :]).reshape(2)
        curr_center = cv2.transform(center.reshape(-1, 1, 2), current[:2, :]).reshape(2)
        if float(np.linalg.norm(prev_center - curr_center)) > max(70.0, live_w * 0.06):
            return True
        prev_scale, prev_theta, _ = decompose_similarity(previous)
        curr_scale, curr_theta, _ = decompose_similarity(current)
        delta = abs((curr_theta - prev_theta + math.pi) % (2 * math.pi) - math.pi)
        if math.degrees(delta) > 5.0:
            return True
        return prev_scale > 0 and abs(curr_scale / prev_scale - 1.0) > 0.1

    def _failure(self, message: 'str', started: 'float', inliers: 'int'=0, matches: 'int'=0) -> 'TrackResult':
        self.lost_frames += 1
        self._reset_snap()
        state = 'stale' if self.last_matrix is not None and self.lost_frames <= self.config.max_lost_frames else 'lost'
        self.last_result = TrackResult(matrix=self.last_matrix.copy() if state == 'stale' and self.last_matrix is not None else None, state=state, confidence=0.0, inliers=inliers, matches=matches, latency_ms=(time.perf_counter() - started) * 1000.0, message=message, diagnostics={'source': 'sparse'})
        return self.last_result


class HybridTracker:
    '''稀疏定位为默认，低分辨率全图跟踪做周期校验/失败回退。'''

    def __init__(self, sparse: 'SparseLocalizer | None', full: 'GlobalLocalTracker | None', *, full_interval: 'int'=8, consensus_px: 'float'=24.0) -> 'None':
        if sparse is None and full is None:
            raise ValueError('至少需要稀疏或全图跟踪器之一')
        self.sparse = sparse
        self.full = full
        self.full_interval = max(1, int(full_interval))
        self.consensus_px = float(consensus_px)
        self.frame_index = 0
        self.last_result = None
        self.last_matrix = None
        self.last_full = None
        self._last_full_frame = 0
        self.last_choice = ''

    def reset(self) -> 'None':
        if self.sparse is not None:
            self.sparse.reset()
        if self.full is not None:
            self.full.reset()
        self.frame_index = 0
        self.last_result = None
        self.last_matrix = None
        self.last_full = None
        self.last_choice = ''

    def track(self, frame: 'np.ndarray') -> 'TrackResult':
        self.frame_index += 1
        sparse_result = self.sparse.track(frame) if self.sparse is not None else None
        need_full = self.full is not None and (sparse_result is None or not sparse_result.is_tracking or self.frame_index % self.full_interval == 0)
        full_result = self.full.track(frame) if need_full and self.full is not None else None
        if full_result is not None and full_result.is_tracking:
            self.last_full = full_result
            self._last_full_frame = self.frame_index
        elif self.last_full is not None and self.frame_index - self._last_full_frame > 2 * self.full_interval:
            self.last_full = None
        chosen = sparse_result
        source = 'sparse'
        if sparse_result is not None and sparse_result.is_tracking:
            if full_result is not None and full_result.is_tracking:
                difference = self._matrix_difference(sparse_result.matrix, full_result.matrix)
                if difference > self.consensus_px:
                    if full_result.confidence >= sparse_result.confidence * 0.7:
                        chosen = full_result
                        source = 'full'
                    else:
                        chosen = sparse_result
                        source = 'sparse'
                else:
                    source = 'sparse'
            else:
                source = 'sparse'
        elif full_result is not None:
            chosen = full_result
            source = 'full'
        elif self.last_full is not None and self.last_full.is_tracking and not need_full:
            chosen = self.last_full
            source = 'full-cache'
        if chosen is not None and not chosen.is_tracking and self.last_full is not None and self.last_full.is_tracking:
            chosen = self.last_full
            source = 'full-cache'
        if chosen is None:
            chosen = sparse_result or self._empty_failure(frame)
            source = 'none'
        chosen.diagnostics = dict(chosen.diagnostics or {})
        chosen.diagnostics['source'] = source
        chosen.diagnostics['full_checked'] = bool(need_full)
        chosen.diagnostics['frame_index'] = self.frame_index
        if chosen.message and source == 'full':
            chosen.message = '全图增强 · ' + chosen.message
        self.last_result = chosen
        self.last_matrix = chosen.matrix
        self.last_choice = source
        return chosen

    def _matrix_difference(self, a: 'np.ndarray | None', b: 'np.ndarray | None') -> 'float':
        if a is None or b is None:
            return 1000000000.0
        if self.sparse is not None:
            w, h = self.sparse.map.board_width, self.sparse.map.board_height
            points = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        else:
            points = np.float32([[0, 0], [100, 0], [100, 100], [0, 100]]).reshape(-1, 1, 2)
        pa = cv2.transform(points, as_homography(a)[:2, :]).reshape(-1, 2)
        pb = cv2.transform(points, as_homography(b)[:2, :]).reshape(-1, 2)
        return float(np.sqrt(np.mean(np.sum((pa - pb) ** 2, axis=1))))

    def _empty_failure(self, frame: 'np.ndarray') -> 'TrackResult':
        return TrackResult(matrix=None, state='lost', confidence=0.0, message='没有可用定位结果', diagnostics={'source': 'none'})



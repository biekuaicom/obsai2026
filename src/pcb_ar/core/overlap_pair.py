'''成对保存 A/B 的共同 C 区，供离线拼接只在该区域匹配。'''

from __future__ import annotations
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

@dataclass
class OverlapPair:
    a_index: 'int'
    b_index: 'int'
    c_a: 'tuple[float, float, float, float]'
    c_b: 'tuple[float, float, float, float]'
    score: 'float' = 0.0
    note: 'str' = ''

def overlap_from_poses(a_pose, b_pose, image_size: 'tuple[int, int]', margin: 'float'=12.0) -> 'tuple[tuple[float, float, float, float], tuple[float, float, float, float]] | None':
    '''由两张图的板坐标位姿求各自 C 区矩形（图像局部坐标）。

    a_pose/b_pose: 3x3，图局部坐标 -> 板坐标。
    '''

    import numpy as np
    w, h = image_size
    pa = np.asarray(a_pose, float)
    pb = np.asarray(b_pose, float)
    corners_b = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    board_b = (pb[:2, :2] @ corners_b.T).T + pb[:2, 2]
    a_inv = np.linalg.inv(pa)
    b_in_a = (a_inv[:2, :2] @ board_b.T).T + a_inv[:2, 2]
    x0 = max(0.0, float(b_in_a[:, 0].min()))
    y0 = max(0.0, float(b_in_a[:, 1].min()))
    x1 = min(float(w), float(b_in_a[:, 0].max()))
    y1 = min(float(h), float(b_in_a[:, 1].max()))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return
    corners_a = corners_b
    board_a = (pa[:2, :2] @ corners_a.T).T + pa[:2, 2]
    b_inv = np.linalg.inv(pb)
    a_in_b = (b_inv[:2, :2] @ board_a.T).T + b_inv[:2, 2]
    ux0 = max(0.0, float(a_in_b[:, 0].min()))
    uy0 = max(0.0, float(a_in_b[:, 1].min()))
    ux1 = min(float(w), float(a_in_b[:, 0].max()))
    uy1 = min(float(h), float(a_in_b[:, 1].max()))
    if ux1 - ux0 < 20 or uy1 - uy0 < 20:
        return
    m = float(margin)
    c_a = max(0.0, x0 - m), max(0.0, y0 - m), min(float(w), x1 + m), min(float(h), y1 + m)
    c_b = max(0.0, ux0 - m), max(0.0, uy0 - m), min(float(w), ux1 + m), min(float(h), uy1 + m)
    return c_a, c_b

def overlap_ok(c_a: 'tuple[float, float, float, float]', c_b: 'tuple[float, float, float, float]', image_size: 'tuple[int, int]', min_ratio: 'float'=0.05, min_side: 'float'=20.0) -> 'tuple[bool, str]':
    '''拒绝单线/单点重叠：要求 B 侧 C 区有宽、高和面积。'''

    w, h = image_size
    bw, bh = c_b[2] - c_b[0], c_b[3] - c_b[1]
    aw, ah = c_a[2] - c_a[0], c_a[3] - c_a[1]
    if bw < min_side or bh < min_side or aw < min_side or ah < min_side:
        return (False, 'overlap side < 20px')
    area = min(bw * bh, aw * ah)
    if area < min_ratio * w * h:
        return (False, 'overlap area < 5%')
    return (True, 'ok')

def pose_acceptable(translation_px: 'float', rotation_deg: 'float', scale_error: 'float', shape_error: 'float'=0.0) -> 'tuple[bool, str]':
    '''局部容差判定；不修改已冻结位姿。'''

    if translation_px > 2.0:
        return False, f'translation {translation_px:.2f}px > 2px'
    if rotation_deg > 0.2:
        return False, f'rotation {rotation_deg:.3f}deg > 0.2deg'
    if scale_error > 0.004:
        return False, f'scale {scale_error:.4f} > 0.004'
    if shape_error > 0.01:
        return False, f'shape {shape_error:.4f} > 0.01'
    return (True, 'ok')

def trim_seam_side(mask, side: 'str', width: 'int'=2):
    '''只修剪上层图在接缝一侧的 mask，下层不修。'''

    import numpy as np
    out = np.array(mask, copy=True)
    w = max(0, int(width))
    if w == 0 or out.size == 0:
        return out
    if side == 'left':
        out[:, :w] = False
        return out
    if side == 'right':
        out[:, -w:] = False
        return out
    if side == 'top':
        out[:w, :] = False
        return out
    if side == 'bottom':
        out[-w:, :] = False
    return out

def match_pair_c(a, b, c_a, c_b):
    '''只在成对 C 区矩形内做 ORB+RANSAC，返回 A 全图→B 全图的相似变换。'''

    import cv2
    import numpy as np
    ax0, ay0, ax1, ay1 = [int(round(v)) for v in c_a]
    bx0, by0, bx1, by1 = [int(round(v)) for v in c_b]
    ca = a[max(0, ay0):max(0, ay1), max(0, ax0):max(0, ax1)]
    cb = b[max(0, by0):max(0, by1), max(0, bx0):max(0, bx1)]
    if ca.size == 0 or cb.size == 0:
        return (None, 0)
    ga = cv2.cvtColor(ca, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(cb, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=2500)
    ka, da = orb.detectAndCompute(ga, None)
    kb, db = orb.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return (None, 0)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    try:
        knn = bf.knnMatch(da, db, k=2)
    except cv2.error:
        return (None, 0)
    good = [p[0] for p in knn if len(p) == 2 if p[0].distance < 0.72 * p[1].distance]
    if len(good) < 10:
        return (None, 0)
    src = np.float32([[ka[m.queryIdx].pt[0] + ax0, ka[m.queryIdx].pt[1] + ay0] for m in good])
    dst = np.float32([[kb[m.trainIdx].pt[0] + bx0, kb[m.trainIdx].pt[1] + by0] for m in good])
    m, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=3000)
    if m is None or mask is None:
        return (None, 0)
    return np.vstack([m, [0, 0, 1.0]]).astype(np.float64), int(np.count_nonzero(mask))

def save_overlap_pairs(path: 'str | Path', pairs: 'Iterable[OverlapPair]') -> 'Path':
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = [asdict(p) for p in pairs]
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    return out

def load_overlap_pairs(path: 'str | Path') -> 'list[OverlapPair]':
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    return [OverlapPair(a_index=int(x['a_index']), b_index=int(x['b_index']), c_a=tuple((float(v) for v in x['c_a'])), c_b=tuple((float(v) for v in x['c_b'])), score=float(x.get('score', 0.0)), note=str(x.get('note', ''))) for x in data]


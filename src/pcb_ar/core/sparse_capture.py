'''引导式轻量捕获：稳定检查、红色覆盖、重叠校验、关键帧地图。

这是默认建图流程：不再要求用户连续扫完整板后渲染一张大图，而是让用户
“停在稳定画面→拍第一张→移动并保留一部分红色覆盖→拍下一张”。每次只保存
1200px 关键帧、ORB 特征、板坐标位姿和覆盖多边形；每拍一张立即并入低分辨率
总览，并以所有关键帧覆盖多边形的并集作为红色已拍区域。完成后只整理稀疏地图，
不把全部关键帧攒到最后重新拼接。

本版修正（重叠要求越拍越大 / 越拍越卡 / 位置越拍越偏 / 红区误识别）
--------------------------------------------------------------------
1. capture() 的“最小重叠拒绝”原来把【世界坐标】的覆盖四边形直接画到
   【总览坐标（scale=0.8 且原点带偏移）】的 mask 上再求交。两套坐标的差距随
   离原点的距离线性变大，所以第 2 张约 20% 重叠就能过，第 3 张要约 40%，
   第 5、6 张要 60%~70%。现在改为把覆盖并集 warp 到新关键帧自身视野里统计，
   门槛与已拍张数、位置无关。
2. 预览每帧的匹配候选改为“按上一帧位姿预测视野→取几何上真正重叠的关键帧”，
   数量固定（默认 3），全图检索在丢失时才做且按节拍限频；红区 mask 与面积/外形
   体检在 480px 小图上做；逐帧 ECC 稳定被去掉（只在丢失时用于短时预测）。
   每帧耗时不再随关键帧数量增长。
3. 新关键帧位姿改为与所有重叠的旧关键帧“联合求解”（多锚点），而不是只接在
   单张上逐张累加；并在相机高度不变时锁定相对尺度=1，消除细长重叠带上
   尺度/旋转估计不稳导致的累积漂移。
4. 红区位姿加了时序一致性确认：内点不多且位置相对上一帧突跳（或刚重新找回）
   的结果，必须连续两帧一致才显示/允许拍摄，避免重复纹理误匹配造成整块假红。
'''

from __future__ import annotations
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
import cv2
import numpy as np
from pcb_ar.core.board_rectify import rectify_board
from pcb_ar.core.geo import (as_homography, invert_affine, is_valid_similarity)
from pcb_ar.core.sparse_map import (FeatureSet, SparseKeyframe, SparseMap, extract_features)
from pcb_ar.core.board_align import (_fold, measure_alignment, measure_orientation)
from pcb_ar.core.board_codes import (CodeConfig, CodeSet, extract_codes, match_codes)
from pcb_ar.core.primitives import (PrimitiveSet, cut_component_pairs, extract_primitives, match_primitives)
from pcb_ar.core.board_mask import foreground_mask
from pcb_ar.core.overlap_pair import (OverlapPair, overlap_from_poses, save_overlap_pairs)
from pcb_ar.core.pose_graph import build_pose_edges, optimize_poses
from pcb_ar.core.quad_regions import (Quad, detect_quads, quad_points, refine_with_quads)
from pcb_ar.core.seam_elements import (ElementSet, extract_elements, match_elements)
from pcb_ar.core.structural_map import (StructuralMap, StructuralMatch, extract_structural_map, match_structural_maps, transform_structural_map)
ProgressCb = Callable[[int, int, str], None]

class SparseCaptureError(RuntimeError):
    pass

@dataclass
class SparseCaptureConfig:
    match_width: 'int' = 1200
    keyframe_width: 'int' = 1200
    features: 'int' = 2200
    ratio: 'float' = 0.76
    min_matches: 'int' = 20
    min_inliers: 'int' = 14
    ransac_px: 'float' = 4.0
    stable_frames: 'int' = 2
    max_motion_px: 'float' = 3.0
    min_sharpness: 'float' = 10.0
    min_overlap: 'float' = 0.15
    max_overlap: 'float' = 0.82
    min_pair_overlap: 'float' = 0.2
    min_cross_overlap: 'float' = 0.12
    align_guide: 'bool' = True
    align_min_confidence: 'float' = 0.25
    tilt_min_confidence: 'float' = 0.05
    align_first_tolerance_deg: 'float' = 1.0
    align_first_required: 'bool' = False
    align_tolerance_deg: 'float' = 1.0
    align_block_deg: 'float' = 12.0
    align_rotation_prior: 'bool' = True
    align_max_correction_deg: 'float' = 4.0
    align_absolute: 'bool' = True
    align_strong_confidence: 'float' = 0.45
    align_finish_max_correction_deg: 'float' = 10.0
    align_strong_weight_factor: 'float' = 8.0
    align_snap_min_deg: 'float' = 0.25
    min_keyframes: 'int' = 2
    overview_scale: 'float' = 0.8
    overview_max_side: 'int' = 3200
    overview_max_pixels: 'int' = 8000000
    overview_margin_px: 'int' = 24
    feather_px: 'int' = 10
    defer_image_render: 'bool' = True
    exposure_compensate: 'bool' = True
    jpeg_quality: 'int' = 95
    protect_bodies: 'bool' = True
    seam_refine: 'bool' = True
    seam_min_overlap_px: 'int' = 2500
    seam_min_cc: 'float' = 0.18
    seam_max_shift_px: 'float' = 24.0
    seam_max_rotation_deg: 'float' = 2.5
    red_area_growth_warn: 'float' = 0.45
    red_iou_warn: 'float' = 0.35
    red_shape_warn: 'float' = 1.15
    red_anomaly_frames: 'int' = 2
    pose_graph_optimize: 'bool' = True
    freeze_poses: 'bool' = True
    pose_graph_min_loops: 'int' = 1
    pose_graph_max_loops: 'int' = 1
    rectify_board: 'bool' = True
    rectify_max_side: 'int' = 3200
    rectify_max_pixels: 'int' = 8000000
    preview_mask_width: 'int' = 480
    preview_candidates: 'int' = 3
    global_search_interval: 'int' = 4
    global_search_candidates: 'int' = 4
    max_predict_ticks: 'int' = 10
    strong_inliers: 'int' = 30
    pose_jump_frac: 'float' = 0.06
    hold_still_px: 'float' = 1.5
    lock_scale: 'bool' = True
    lock_scale_tolerance: 'float' = 0.03
    capture_pose_tolerance: 'float' = 0.04
    min_capture_overlap: 'float' = 0.05
    use_codes: 'bool' = True
    code_strong_inliers: 'int' = 12
    code_agree_px: 'float' = 10.0
    dense_refine: 'bool' = True
    dense_refine_anchors: 'int' = 2
    dense_max_shift_px: 'float' = 8.0
    dense_max_rotation_deg: 'float' = 0.6
    finish_global_refine: 'bool' = True
    content_seam: 'bool' = True
    seam_feather_px: 'float' = 4.0
    dense_verify: 'bool' = True
    dense_thumb_width: 'int' = 320
    dense_search_px: 'float' = 100.0
    dense_reject_score: 'float' = 0.3
    dense_strong_score: 'float' = 0.5
    dense_ambiguous_ratio: 'float' = 0.88
    guided_radius_px: 'float' = 9.0
    bridge_edges: 'bool' = True
    bridge_interval: 'int' = 3
    bridge_max_per_pair: 'int' = 4
    lens_self_calibrate: 'bool' = True
    lens_min_abs_k1: 'float' = 0.004
    lens_min_gain: 'float' = 0.12
    lens_max_pairs: 'int' = 160
    tilt_self_calibrate: 'bool' = True
    tilt_min_deg: 'float' = 0.25
    pair_dense_finish: 'bool' = True
    pair_shrink_frac: 'float' = 0.12
    pair_search_px: 'float' = 24.0
    pair_min_score: 'float' = 0.45
    pair_min_overlap_frac: 'float' = 0.04
    pair_max_pairs: 'int' = 120
    anchor_edges: 'bool' = True
    anchor_weight: 'float' = 0.5
    anchor_prior_px: 'float' = 16.0
    ocr_edges: 'bool' = True
    ocr_budget_s: 'float' = 90.0
    align_rotation_weight: 'float' = 800.0
    refine_edge_worsen_px: 'float' = 1.0
    seam_center_priority: 'bool' = True
    pair_board_mask: 'bool' = True
    pair_wide_search_frac: 'float' = 0.2
    pair_jump_margin: 'float' = 0.05
    refine_gate_px: 'float' = 12.0
    refine_outlier_px: 'float' = 4.0
    capture_dense_all: 'bool' = True
    local_adjust: 'bool' = True
    local_adjust_max_move_px: 'float' = 8.0
    refine_prefer_dense: 'bool' = True
    refine_strong_gain: 'float' = 0.6
    refine_strong_edge_px: 'float' = 4.0
    struct_relocate: 'bool' = True
    struct_capture_check: 'bool' = True
    struct_max_features: 'int' = 2500
    struct_min_inliers: 'int' = 20
    struct_agree_px: 'float' = 6.0
    struct_min_votes: 'int' = 2
    struct_pair_radius: 'float' = 1.3
    struct_min_jump_px: 'float' = 15.0
    struct_min_margin: 'int' = 2
    struct_add_edges: 'bool' = True
    struct_full_fallback: 'bool' = True
    struct_max_rot_deg: 'float' = 10.0
    struct_primitives: 'bool' = True
    struct_prim_min_inliers: 'int' = 10
    struct_prim_min_explained: 'float' = 0.3
    struct_cut_check: 'bool' = True
    struct_cut_max_px: 'float' = 6.0

@dataclass
class RedMetrics:
    '''红区面积/外形记忆值，用于快速发现整块假红。'''

    area_px: 'int' = 0
    area_fraction: 'float' = 0.0
    components: 'int' = 0
    largest_share: 'float' = 0.0
    bbox: 'tuple[int, int, int, int]' = (0, 0, 0, 0)
    centroid: 'tuple[float, float]' = (0.0, 0.0)
    extent: 'float' = 0.0
    solidity: 'float' = 0.0
    aspect: 'float' = 0.0
    hu: 'np.ndarray' = field(default_factory=(lambda: np.zeros(7, dtype=np.float64)))
    def shape_distance(self, other: "'RedMetrics | None'") -> 'float':
        if other is None:
            return 0.0
        return float(np.mean(np.abs(self.hu - other.hu)))


def compute_red_metrics(mask: 'np.ndarray') -> 'RedMetrics':
    if mask is None or mask.size == 0:
        return RedMetrics()
    mask_u8 = (mask > 0).astype(np.uint8) * 255
    h, w = mask_u8.shape[:2]
    area = int(np.count_nonzero(mask_u8))
    if area == 0:
        return RedMetrics()
    k = max(1, int(round(min(h, w) * 0.002)))
    kernel = np.ones((k, k), np.uint8)
    clean = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
    if not np.any(clean):
        clean = mask_u8
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(clean, connectivity=8)
    comp_areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 30]
    largest = max(comp_areas) if comp_areas else area
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return RedMetrics(area_px=area, area_fraction=area / float(h * w))
    contour = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(contour)
    ys, xs = np.nonzero(clean)
    gx0, gy0 = int(xs.min()), int(ys.min())
    gw, gh = int(xs.max() - gx0 + 1), int(ys.max() - gy0 + 1)
    extent = float(area) / float(max(1, gw * gh))
    hull = cv2.convexHull(contour)
    solidity = float(cv2.contourArea(contour)) / float(max(1.0, cv2.contourArea(hull)))
    moments = cv2.moments(clean, binaryImage=True)
    hu = cv2.HuMoments(moments).reshape(-1)
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    if moments['m00'] > 0:
        cx = float(moments['m10'] / moments['m00'])
        cy = float(moments['m01'] / moments['m00'])
    else:
        cx, cy = gx0 + gw / 2.0, gy0 + gh / 2.0
    return RedMetrics(area_px=area, area_fraction=area / float(h * w), components=len(comp_areas), largest_share=largest / float(max(1, area)), bbox=(gx0, gy0, gw, gh), centroid=(cx, cy), extent=extent, solidity=solidity, aspect=float(max(gw, gh)) / float(max(1, min(gw, gh))), hu=hu)

@dataclass
class CapturePreview:
    stable: 'bool' = False
    message: 'str' = '等待稳定画面…'
    pose: 'np.ndarray | None' = None
    coverage_polygons: 'list[np.ndarray]' = field(default_factory=list)
    coverage_mask: 'np.ndarray | None' = None
    verified_keyframes: 'int' = 0
    covered_fraction: 'float' = 0.0
    new_fraction: 'float' = 1.0
    matches: 'int' = 0
    inliers: 'int' = 0
    red_metrics: 'RedMetrics' = field(default_factory=RedMetrics)
    red_iou: 'float' = 0.0
    red_area_growth: 'float' = 0.0
    red_shape_distance: 'float' = 0.0
    red_anomaly: 'bool' = False
    red_warning: 'str' = ''
    global_fallback: 'bool' = False
    sharpness: 'float' = 0.0
    motion_px: 'float' = 999.0
    can_capture: 'bool' = False
    reason: 'str' = ''
    match_source: 'str' = ''
    code_units: 'int' = 0
    board_angle: 'float' = 0.0
    angle_confidence: 'float' = 0.0
    angle_state: 'str' = 'none'
    overlap_side: 'float' = 0.0
    overlap_vertical: 'float' = 0.0

@dataclass
class CapturedKeyframe:
    index: 'int'
    shape: 'tuple[int, int]'
    pose: 'np.ndarray'
    coverage: 'np.ndarray'
    keypoints: 'np.ndarray'
    descriptors: 'np.ndarray'
    global_descriptor: 'np.ndarray'
    jpeg: 'bytes'
    timestamp: 'float'
    red_metrics: 'RedMetrics | None' = None
    matches: 'int' = 0
    inliers: 'int' = 0
    pose_source: 'int' = -1
    content_score: 'float' = 0.0
    elements: 'ElementSet | None' = None
    element_inliers: 'int' = 0
    board_mask: 'np.ndarray | None' = None
    seam_applied: 'bool' = False
    seam_cc: 'float' = 0.0
    seam_shift_px: 'float' = 0.0
    seam_rotation_deg: 'float' = 0.0
    codes: 'CodeSet | None' = None
    thumb: 'np.ndarray | None' = None
    align_angle: 'float' = 0.0
    align_confidence: 'float' = 0.0

@dataclass
class CaptureAcceptance:
    accepted: 'bool'
    message: 'str'
    keyframe_index: 'int' = -1

@dataclass
class SparseCaptureResult:
    overview: 'np.ndarray'
    sparse_map: 'SparseMap'
    coverage_polygons: 'list[np.ndarray]'
    keyframe_count: 'int'
    build_seconds: 'float' = 0.0
    rectified: 'bool' = False
    rectify_message: 'str' = ''
    structural_map: 'StructuralMap | None' = None
    structural_match: 'StructuralMatch | None' = None
    pose_graph_optimized: 'bool' = False
    pose_graph_edges: 'int' = 0
    loop_closures: 'int' = 0
    pose_rms_before: 'float' = 0.0
    pose_rms_after: 'float' = 0.0
    element_sets: 'list[ElementSet]' = field(default_factory=list)
    photos: 'list[bytes]' = field(default_factory=list)
    final_elements: 'ElementSet | None' = None
    seam_residuals: 'list[tuple[int, int, float]]' = field(default_factory=list)
    core_pair_edges: 'int' = 0
    anchor_pair_edges: 'int' = 0

@dataclass
class _KfMatch:
    '''当前画面对某张关键帧的定位结果（ORB 纹理与基元码融合后）。'''

    matrix: 'np.ndarray | None' = None
    inliers: 'int' = 0
    good: 'int' = 0
    src: 'np.ndarray | None' = None
    dst: 'np.ndarray | None' = None
    strong: 'bool' = False
    source: 'str' = ''

def _matrix_scale(matrix: 'np.ndarray') -> 'float':
    m = np.asarray(matrix, dtype=np.float64)
    return math.sqrt(max(1e-12, abs(float(np.linalg.det(m[:2, :2])))))

def _apply_h(matrix: 'np.ndarray', points: 'np.ndarray') -> 'np.ndarray':
    m = np.asarray(matrix, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return pts @ m[:2, :2].T + m[:2, 2]

def _rigid_fit(src: 'np.ndarray', dst: 'np.ndarray') -> 'np.ndarray | None':
    '''最小二乘刚体变换（只有旋转+平移，尺度=1），返回 3x3。'''

    s = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    d = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(s) < 2 or len(s) != len(d):
        return
    mu_s = s.mean(axis=0)
    mu_d = d.mean(axis=0)
    cov = (d - mu_d).T @ (s - mu_s)
    try:
        u, _sigma, vt = np.linalg.svd(cov)
    except np.linalg.LinAlgError:
        return
    sign = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
    r = u @ np.diag([1.0, sign]) @ vt
    t = mu_d - r @ mu_s
    out = np.eye(3, dtype=np.float64)
    out[:2, :2] = r
    out[:2, 2] = t
    if not np.all(np.isfinite(out)):
        return
    return out

def _lock_scale_refit(matrix: 'np.ndarray', src_in: 'np.ndarray', dst_in: 'np.ndarray', expected_scale: 'float', tolerance: 'float', max_median_err: 'float') -> 'np.ndarray':
    '''实测尺度与期望尺度足够接近时，固定尺度只重解旋转+平移。

    细长重叠带（例如只有 10% 重叠）上相似变换的尺度估计很不稳，0.5% 的尺度
    误差逐张相乘就是越拍越偏的主要来源之一。不满足条件时原样返回 matrix。
    '''

    if expected_scale <= 0 or len(src_in) < 3:
        return matrix
    measured = _matrix_scale(matrix)
    if abs(measured / expected_scale - 1.0) > tolerance:
        return matrix
    rigid = _rigid_fit(np.asarray(src_in, dtype=np.float64) * expected_scale, dst_in)
    if rigid is None:
        return matrix
    candidate = rigid @ np.diag([expected_scale, expected_scale, 1.0])
    err = np.linalg.norm(_apply_h(candidate, src_in) - np.asarray(dst_in, dtype=np.float64).reshape(-1, 2), axis=1)
    if err.size == 0 or float(np.median(err)) > max_median_err:
        return matrix
    base = np.linalg.norm(_apply_h(matrix, src_in) - np.asarray(dst_in, dtype=np.float64).reshape(-1, 2), axis=1)
    if float(np.median(err)) > max(0.8, 1.25 * float(np.median(base)) + 0.2):
        return matrix
    return candidate

@dataclass
class _PoseEdge:
    '''两张关键帧之间的一组对应点（各自的关键帧像素坐标）。'''

    i: 'int'
    j: 'int'
    pts_i: 'np.ndarray'
    pts_j: 'np.ndarray'
    weight: 'float' = 1.0
    dense: 'bool' = False
    kind: 'str' = ''

def _to_gray(image: 'np.ndarray') -> 'np.ndarray':
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def _board_plane_mask(image: 'np.ndarray') -> 'np.ndarray | None':
    '''板面像素（True）：绿色阻焊及其上的细小丝印/焊盘/过孔；大块非绿色物体
    （插座、端子、电容、芯片本体）连同周围一圈排除。

    绿色占比太低（非绿色板、整幅都是一颗大元件）时返回 None，调用方按整幅处理。
    '''

    if image.ndim != 3:
        return
    h, w = image.shape[:2]
    green = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (35, 40, 25), (95, 255, 255)) > 0
    if float(np.count_nonzero(green)) < 0.2 * h * w:
        return
    k = max(9, int(round(0.04 * w))) | 1
    big = cv2.morphologyEx((~green).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    d = max(5, int(round(0.024 * w))) | 1
    big = cv2.dilate(big, np.ones((d, d), np.uint8)) > 0
    return ~big

def _masked_ncc(fixed: 'np.ndarray', fixed_mask: 'np.ndarray', moving: 'np.ndarray', moving_mask: 'np.ndarray', radius: 'int', min_frac: 'float'=0.5) -> 'tuple[np.ndarray, np.ndarray]':
    '''带掩膜的归一化互相关（Padfield 2012，FFT 实现），只在两边掩膜都有效的
    重叠像素上归一化：平移后重叠变少不会被当成“相关变差”，掩掉的物体完全不参与。

    返回 (ncc, valid)，形状 (2R+1, 2R+1)；索引 [R+dy, R+dx] 表示
    moving(x) 与 fixed(x + d) 的相关。valid=重叠像素数 >= min_frac × 零平移时的重叠。
    '''

    h, w = fixed.shape[:2]
    r = int(radius)
    sh, sw = cv2.getOptimalDFTSize(h + r + 1), cv2.getOptimalDFTSize(w + r + 1)
    mf = fixed_mask.astype(np.float64)
    mm = moving_mask.astype(np.float64)
    f = fixed.astype(np.float64) * mf
    m = moving.astype(np.float64) * mm
    def fft(x: 'np.ndarray') -> 'np.ndarray':
        return np.fft.rfft2(x, s=(sh, sw))

    def corr(fa: 'np.ndarray', fb: 'np.ndarray') -> 'np.ndarray':
        full = np.fft.irfft2(np.conj(fa) * fb, s=(sh, sw))
        idx_y = np.arange(-r, r + 1) % sh
        idx_x = np.arange(-r, r + 1) % sw
        return full[np.ix_(idx_y, idx_x)]

    f_mm, f_mf = fft(mm), fft(mf)
    f_m, f_f = fft(m), fft(f)
    n = np.round(corr(f_mm, f_mf))
    s_m = corr(f_m, f_mf)
    s_f = corr(f_mm, f_f)
    s_mf = corr(f_m, f_f)
    s_mm = corr(fft(m * moving), f_mf)
    s_ff = corr(f_mm, fft(f * fixed))
    n_safe = np.maximum(n, 1.0)
    num = s_mf - s_m * s_f / n_safe
    den = (s_mm - s_m * s_m / n_safe) * (s_ff - s_f * s_f / n_safe)
    ncc = np.where(den > 1e-9, num / np.sqrt(np.maximum(den, 1e-18)), 0.0)
    valid = n >= max(64.0, float(min_frac) * float(n[r, r]))
    return np.clip(np.where(valid, ncc, -1.0), -1.0, 1.0), valid

def _edge_residuals(poses: 'list[np.ndarray]', edges: 'list[_PoseEdge]') -> 'list[float]':
    '''每条约束在给定位姿下的中位残差（世界坐标像素）。'''

    out = []
    n = len(poses)
    for e in edges:
        if 0 <= e.i < n:
            if 0 <= e.j < n:
                if len(e.pts_i) == 0:
                    out.append(0.0)
                    continue
        r = _apply_h(as_homography(poses[e.i]), e.pts_i) - _apply_h(as_homography(poses[e.j]), e.pts_j)
        out.append(float(np.median(np.hypot(r[:, 0], r[:, 1]))))
        continue
    return out

def _undistort_points(points, k1: 'float', width: 'int', height: 'int', zoom: 'float'=1.0, tilt: 'tuple[float, float] | None'=None) -> 'np.ndarray':
    '''相机校正：原图像素 -> 校正后像素。

    先去径向畸变 p = c + (p_d - c)(1 + k1 r^2)（r 以半宽归一化），
    再去梯形（相机没有正对板面）：(x, y) -> (x, y) / (1 + a x + b y)，最后除以 zoom。
    '''

    c = np.array([width / 2.0, height / 2.0])
    n = width / 2.0
    d = (np.asarray(points, dtype=np.float64).reshape(-1, 2) - c) / n
    r2 = np.sum(d * d, axis=1, keepdims=True)
    u = d * (1.0 + k1 * r2) * n
    if tilt is not None:
        u = u / (1.0 + tilt[0] * u[:, :1] + tilt[1] * u[:, 1:2])
    return c + u / zoom

def _undistort_zoom(k1: 'float', width: 'int', height: 'int', tilt: 'tuple[float, float] | None'=None) -> 'float':
    '''校正后四边会向内收的话，整体放大到刚好没有空边。'''

    w2, h2 = width / 2.0, height / 2.0
    side = np.float64([[0, 0], [0, h2], [0, height], [width, 0], [width, h2], [width, height]])
    cap = np.float64([[0, 0], [w2, 0], [width, 0], [0, height], [w2, height], [width, height]])
    us = _undistort_points(side, k1, width, height, 1.0, tilt) - [w2, h2]
    uc = _undistort_points(cap, k1, width, height, 1.0, tilt) - [w2, h2]
    zoom = min(1.0, float(np.min(np.abs(us[:, 0])) / w2), float(np.min(np.abs(uc[:, 1])) / h2))
    return float(max(0.7, zoom))

def _undistort_maps(k1: 'float', width: 'int', height: 'int', zoom: 'float', tilt: 'tuple[float, float] | None'=None) -> 'tuple[np.ndarray, np.ndarray]':
    '''校正图像用的 remap 表：输出像素 -> 原图像素。'''

    n = width / 2.0
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    px = (xs - width / 2.0) * zoom
    py = (ys - height / 2.0) * zoom
    if tilt is not None:
        den = 1.0 - tilt[0] * px - tilt[1] * py
        px, py = px / den, py / den
    ux, uy = px / n, py / n
    dx, dy = ux.copy(), uy.copy()
    for _ in range(5):
        f = 1.0 + k1 * (dx * dx + dy * dy)
        dx, dy = ux / f, uy / f
    return (width / 2.0 + dx * n).astype(np.float32), (height / 2.0 + dy * n).astype(np.float32)

def _similarity_residual(src: 'np.ndarray', dst: 'np.ndarray') -> 'float':
    '''两组点做最小二乘相似变换后的残差平方和。'''

    a = src[:, 0] + (0.0+1.0j) * src[:, 1]
    b = dst[:, 0] + (0.0+1.0j) * dst[:, 1]
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sum(np.abs(a) ** 2))
    if denom < 1e-9:
        return 0.0
    m = np.sum(np.conj(a) * b) / denom
    return float(np.sum(np.abs(b - m * a) ** 2))

def _estimate_k1(edges: 'list', width: 'int', height: 'int', tilt: 'tuple[float, float] | None'=None) -> 'tuple[float, float, float]':
    '''一维搜索径向畸变 k1，使所有重叠对的相似变换残差最小。

    返回 (k1, k1=0 时的均方残差, 最优 k1 时的均方残差)。
    '''

    usable = [e for e in edges if len(e.pts_i) >= 8]
    total = sum((len(e.pts_i) for e in usable))
    if total < 60:
        return (0.0, 0.0, 0.0)
    def cost(k: 'float') -> 'float':
        acc = 0.0
        for e in usable:
            acc += _similarity_residual(_undistort_points(e.pts_i, k, width, height, 1.0, tilt), _undistort_points(e.pts_j, k, width, height, 1.0, tilt))
        return acc / total

    base = cost(0.0)
    grid = np.linspace(-0.2, 0.2, 41)
    values = [cost(float(k)) for k in grid]
    best = float(grid[int(np.argmin(values))])
    fine = np.linspace(best - 0.01, best + 0.01, 21)
    fine_values = [cost(float(k)) for k in fine]
    idx = int(np.argmin(fine_values))
    return float(fine[idx]), float(base), float(fine_values[idx])

def _refine_poses_global(poses: 'list[np.ndarray]', edges: 'list[_PoseEdge]', iterations: 'int'=4, rot_targets: 'list[float | None] | None'=None, rot_weight: 'float'=2000.0, free: 'set[int] | None'=None, rot_weights: 'list[float] | None'=None) -> 'tuple[list[np.ndarray] | None, float, float]':
    '''全局对位平差：所有重叠对的对应点一起最小化，把累积误差摊到整张图。

    每张关键帧只调 旋转增量 + 平移（尺度保持拍摄时的值），第 0 张固定。
    free 给定时只调其中的关键帧（局部平差），其余保持不动。
    返回 (新位姿, 调整前 RMS, 调整后 RMS)，单位为世界坐标像素。
    '''

    n = len(poses)
    if n < 2 or not edges:
        return (None, 0.0, 0.0)
    cur = [as_homography(p).astype(np.float64).copy() for p in poses]
    if free is None:
        free_list = list(range(1, n))
    else:
        free_list = sorted((k for k in free if not k <= 0 if 0 < n))
        if len(free_list) == n:
            free_list = free_list[1:]
    if not free_list:
        return (None, 0.0, 0.0)
    col_of = {k: c for c, k in enumerate(free_list)}
    cols = 3 * len(free_list)
    rot90 = np.array([[0.0, -1.0], [1.0, 0.0]])
    usable = None
    if not usable:
        return (None, 0.0, 0.0)
    def _rms() -> 'float':
        total, count = 0.0, 0
        for e in usable:
            r = _apply_h(cur[e.i], e.pts_i) - _apply_h(cur[e.j], e.pts_j)
            total += float(np.sum(r * r))
            count += int(r.shape[0])
        return math.sqrt(total / max(1, count))

    rms_before = _rms()
    for _ in range(max(1, iterations)):
        ata = np.zeros((cols, cols), dtype=np.float64)
        atb = np.zeros(cols, dtype=np.float64)
        for e in usable:
            pi = _apply_h(cur[e.i], e.pts_i)
            pj = _apply_h(cur[e.j], e.pts_j)
            r = pi - pj
            norm = np.hypot(r[:, 0], r[:, 1])
            huber = np.where(norm <= 3.0, 1.0, 3.0 / np.maximum(norm, 1e-9))
            w2 = np.repeat(np.sqrt(float(e.weight) * huber), 2)
            m = int(r.shape[0])
            blocks = []
            index = []
            for kf_index, pts, sign in (e.i, pi, 1.0), (e.j, pj, -1.0):
                if kf_index not in col_of:
                    continue
                d = (pts - cur[kf_index][:2, 2]) @ rot90.T
                block = np.zeros((2 * m, 3), dtype=np.float64)
                block[0::2, 0] = sign * d[:, 0]
                block[1::2, 0] = sign * d[:, 1]
                block[0::2, 1] = sign
                block[1::2, 2] = sign
                blocks.append(block)
                c = 3 * col_of[kf_index]
                index.extend([c, c + 1, c + 2])
            if not blocks:
                continue
            a = np.hstack(blocks) * w2[:, None]
            b = -r.reshape(-1) * w2
            idx = np.asarray(index, dtype=np.int64)
            ata[np.ix_(idx, idx)] += a.T @ a
            atb[idx] += a.T @ b
            continue
        if rot_targets is not None:
            lever2 = 160000.0
            for k in free_list:
                target = rot_targets[k] if k < len(rot_targets) else None
                if target is not None:
                    current = math.atan2(float(cur[k][(1, 0)]), float(cur[k][(0, 0)]))
                    diff = (target - current + math.pi) % (2.0 * math.pi) - math.pi
                    c = 3 * col_of[k]
                    wk = rot_weight * (rot_weights[k] if rot_weights is not None and k < len(rot_weights) else 1.0)
                    ata[c, c] += wk * lever2
                    atb[c] += wk * lever2 * diff
        try:
            delta = np.linalg.solve(ata + 0.001 * np.eye(cols), atb)
        except np.linalg.LinAlgError:
            break
        for k in free_list:
            c0 = 3 * col_of[k]
            dtheta, dx, dy = (float(v) for v in delta[c0:c0 + 3])
            c, s = math.cos(dtheta), math.sin(dtheta)
            cur[k][:2, :2] = np.array([[c, -s], [s, c]]) @ cur[k][:2, :2]
            cur[k][(0, 2)] += dx
            cur[k][(1, 2)] += dy
        if float(np.max(np.abs(delta))) < 0.001:
            break
    return cur, rms_before, _rms()

def _norm_text(text: 'str') -> 'str':
    return re.sub('[\\W_]', '', str(text)).upper()

def _text_anchor_points(texts_i: 'list', texts_j: 'list', h_ij: 'np.ndarray', shape_i: 'tuple[int, ...]', shape_j: 'tuple[int, ...]', tol: 'float', *, min_len: 'int'=3, margin: 'float'=3.0) -> 'tuple[np.ndarray, np.ndarray]':
    '''两张照片里同一串丝印文字 → 对应点（中心 + 四角）。

    只用：每张照片里只出现一次、至少 min_len 个字符、整串都在画面里（贴边的可能只读到
    半串）、按当前位姿投过去落在 tol 像素内、两边框大小相近的文字。
    '''

    def _usable(texts: 'list', shape: 'tuple[int, ...]') -> 'dict[str, object]':
        h, w = shape[:2]
        seen = {}
        for t in texts:
            key = _norm_text(t.text)
            if len(key) < min_len or len(t.polygon) != 4:
                continue
            b = t.bbox
            if not (b.x < margin or b.y < margin):
                if b.x + b.w > w - margin or b.y + b.h > h - margin:
                    continue
                seen.setdefault(key, []).append(t)
        return {k: v[0] for k, v in seen.items() if len(v) == 1}

    a, b = _usable(texts_i, shape_i), _usable(texts_j, shape_j)
    m = np.asarray(h_ij, dtype=np.float64)[:2, :]
    src = []
    dst = []
    for key in sorted(set(a) & set(b)):
        ti, tj = a[key], b[key]
        pi = np.float64(ti.polygon)
        pj = np.float64(tj.polygon)
        proj = pi @ m[:, :2].T + m[:, 2]
        if np.linalg.norm(proj.mean(axis=0) - pj.mean(axis=0)) > tol:
            continue
        si = math.hypot(m[(0, 0)], m[(1, 0)]) * max(ti.bbox.w, ti.bbox.h)
        sj = max(tj.bbox.w, tj.bbox.h)
        if 0.8 <= sj / max(si, 1e-6):
            if not sj / max(si, 1e-6) <= 1.25:
                continue
        dd = np.linalg.norm(proj[:, None, :] - pj[None, :, :], axis=2)
        src.append(pi.mean(axis=0))
        dst.append(pj.mean(axis=0))
        for k in range(4):
            src.append(pi[k])
            dst.append(pj[int(dd[k].argmin())])
        continue
    return np.float64(src).reshape(-1, 2), np.float64(dst).reshape(-1, 2)

def _intersection_area(a: 'np.ndarray', b: 'np.ndarray') -> 'float':
    try:
        inter, _ = cv2.intersectConvexConvex(np.asarray(a, dtype=np.float32).reshape(-1, 2), np.asarray(b, dtype=np.float32).reshape(-1, 2))
        return float(inter)
    except cv2.error:
        return 0.0

class SparseCaptureSession:
    def __init__(self, config: 'SparseCaptureConfig | None'=None, photo_dir: 'str | Path | None'=None) -> 'None':
        self.config = config or SparseCaptureConfig()
        self.photo_dir = Path(photo_dir) if photo_dir is not None else None
        if self.photo_dir is not None:
            self.photo_dir.mkdir(parents=True, exist_ok=True)
        self.keyframes = []
        self._prev_stability_gray = None
        self._prev_stability_size = None
        self._stable_run = 0
        self._last_frame = None
        self._preview_frame = None
        self._last_preview = None
        self._prev_preview_frame = None
        self._prev_preview_pose = None
        self._pending_pose = None
        self._lost_ticks = 0
        self._capture_board_mask = None
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._code_config = CodeConfig()
        self._last_shift = None
        self._motion_sign = -1.0
        self._motion_votes = -3
        self._tick = 0
        self._prev_pose_tick = -10
        self._prev_strong = False
        self._velocity = None
        self._prev_stability_time = 0.0
        self._coast_run = 0
        self._suspect_run = 0
        self._hann = None
        self._bridge_log = {}
        self._tilt_hist = [], []
        self._last_angle = 0.0
        self._last_angle_confidence = 0.0
        self._tilt = None
        self.bridge_count = 0
        self.code_error = ''
        self._edges = []
        self._pending_edges = []
        self.lens_k1 = 0.0
        self.lens_zoom = 1.0
        self.lens_message = ''
        self.seam_message = ''
        self.core_jumps = 0
        self.refine_dropped = 0
        self.local_adjusts = 0
        self.struct_moves = 0
        self.struct_log = []
        self.orient_log = []
        self.body_patches = 0
        self._struct_feats = {}
        self._prim_feats = {}
        self.prim_pairs = 0
        self.cut_log = []
        self._board_masks = {}
        self._local_undo = {}
        self._lens_applied = False
        self._canvas = None
        self._owner_dist = None
        self._coverage_mask = None
        self._coverage_distance = None
        self._overlap_pairs = []
        self._deferred_pending = False
        self._canvas_rendered = False
        self._canvas_origin = np.zeros(2, dtype=np.float64)
        self._canvas_scale = 1.0
        self._overview_version = 0
        self._merge_error = ''
        self._prev_red_mask = None
        self._prev_red_pose = None
        self._prev_red_metrics = None
        self._capture_red_mask = None
        self._capture_red_pose = None
        self._capture_red_metrics = None
        self._red_anomaly_run = 0
        self._red_memory = []

    @property
    def count(self) -> 'int':
        return len(self.keyframes)

    @property
    def is_active(self) -> 'bool':
        return bool(self.keyframes)

    @property
    def last_preview(self) -> 'CapturePreview | None':
        return self._last_preview

    @property
    def overview_image(self) -> 'np.ndarray | None':
        if self._deferred_pending and not self._canvas_rendered:
            return
        return self._canvas

    @property
    def overview_version(self) -> 'int':
        return self._overview_version

    @property
    def coverage_union_mask(self) -> 'np.ndarray | None':
        return self._coverage_mask

    @property
    def seam_refined_count(self) -> 'int':
        return sum((1 for kf in self.keyframes if kf.seam_applied))

    def _clear_red_guard(self) -> 'None':
        self._prev_red_mask = None
        self._prev_red_pose = None
        self._prev_red_metrics = None
        self._capture_red_mask = None
        self._capture_red_pose = None
        self._capture_red_metrics = None
        self._red_anomaly_run = 0

    def _clear_tracking(self) -> 'None':
        self._prev_preview_frame = None
        self._prev_preview_pose = None
        self._pending_pose = None

    def reset(self) -> 'None':
        self.keyframes.clear()
        self._prev_stability_gray = None
        self._prev_stability_size = None
        self._stable_run = 0
        self._last_frame = None
        self._preview_frame = None
        self._last_preview = None
        self._prev_preview_frame = None
        self._prev_preview_pose = None
        self._pending_pose = None
        self._lost_ticks = 0
        self._capture_board_mask = None
        self._canvas = None
        self._coverage_mask = None
        self._coverage_distance = None
        self._overlap_pairs = []
        self._edges = []
        self._pending_edges = []
        self.lens_k1 = 0.0
        self.lens_zoom = 1.0
        self.lens_message = ''
        self.seam_message = ''
        self.core_jumps = 0
        self.refine_dropped = 0
        self.local_adjusts = 0
        self.struct_moves = 0
        self.struct_log = []
        self.orient_log = []
        self.body_patches = 0
        self._struct_feats = {}
        self._prim_feats = {}
        self.prim_pairs = 0
        self.cut_log = []
        self._board_masks = {}
        self._local_undo = {}
        self._lens_applied = False
        self._owner_dist = None
        self._last_shift = None
        self._prev_pose_tick = -10
        self._prev_strong = False
        self._velocity = None
        self._coast_run = 0
        self._bridge_log = {}
        self.bridge_count = 0
        self._tilt_hist = [], []
        self._last_angle = 0.0
        self._last_angle_confidence = 0.0
        self._tilt = None
        self._deferred_pending = False
        self._canvas_rendered = False
        self._canvas_origin = np.zeros(2, dtype=np.float64)
        self._canvas_scale = 1.0
        self._overview_version = 0
        self._merge_error = ''
        self._prev_red_mask = None
        self._prev_red_pose = None
        self._prev_red_metrics = None
        self._capture_red_mask = None
        self._capture_red_pose = None
        self._capture_red_metrics = None
        self._red_anomaly_run = 0
        self._red_memory.clear()

    def _alias_shift(self, prev32: 'np.ndarray', cur32: 'np.ndarray', expected: 'tuple[float, float]', tolerance: 'float') -> 'tuple[float, float] | None':
        '''在相位相关面上找“与预期位移相符”的峰；找到后再精修到亚像素。'''

        h, w = prev32.shape[:2]
        win = self._hann if self._hann is not None else 1.0
        fa = np.fft.rfft2(prev32 * win)
        fb = np.fft.rfft2(cur32 * win)
        cross = np.conj(fa) * fb
        cross /= np.maximum(np.abs(cross), 1e-9)
        surface = np.fft.irfft2(cross, s=(h, w))
        top = float(surface.max())
        if top <= 0:
            return
        ex, ey = expected
        r = int(math.ceil(tolerance))
        best = None
        for dy in range(int(round(ey)) - r, int(round(ey)) + r + 1):
            for dx in range(int(round(ex)) - r, int(round(ex)) + r + 1):
                if abs(dx) >= w // 2 or abs(dy) >= h // 2:
                    continue
                value = float(surface[dy % h, dx % w])
                if best is None or value > best[0]:
                    best = value, dx, dy
        if best is None or best[0] < 0.6 * top:
            return
        _value, dx, dy = best
        moved = cv2.warpAffine(prev32, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
        rest, response = cv2.phaseCorrelate(moved, cur32, self._hann)
        if response < 0.03 or math.hypot(rest[0], rest[1]) > 3.0:
            return float(dx), float(dy)
        return float(dx + rest[0]), float(dy + rest[1])

    def _stability(self, frame: 'np.ndarray', timestamp: 'float | None'=None) -> 'tuple[bool, float, float, float]':
        h, w = frame.shape[:2]
        target_w = 800
        scale = min(1.0, target_w / float(w))
        work = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        size = gray.shape
        motion = 999.0
        self._last_shift = None
        if self._prev_stability_gray is not None and self._prev_stability_size == size:
            if self._hann is None or self._hann.shape != gray.shape:
                self._hann = cv2.createHanningWindow((gray.shape[1], gray.shape[0]), cv2.CV_32F)
            prev32 = self._prev_stability_gray.astype(np.float32)
            cur32 = gray.astype(np.float32)
            shift, _response = cv2.phaseCorrelate(prev32.copy(), cur32.copy(), self._hann)
            sx, sy = float(shift[0]), float(shift[1])
            now = float(timestamp) if timestamp is not None else time.perf_counter()
            dt = now - self._prev_stability_time
            dt_ok = 0.005 < dt < 0.5
            if dt_ok and self._velocity is not None:
                ex, ey = self._velocity[0] * dt * scale, self._velocity[1] * dt * scale
                expect = math.hypot(ex, ey)
                if expect > 6.0 and math.hypot(sx - ex, sy - ey) > max(5.0, 0.35 * expect):
                    alt = self._alias_shift(prev32, cur32, (ex, ey), max(5.0, 0.3 * expect))
                    if alt is not None:
                        sx, sy = alt
                        _response = max(float(_response), 0.05)
            motion = float(math.hypot(sx, sy) / max(scale, 1e-6))
            if _response > 0.03:
                self._last_shift = sx / max(scale, 1e-6), sy / max(scale, 1e-6)
                self._coast_run = 0
                if dt_ok:
                    v = self._last_shift[0] / dt, self._last_shift[1] / dt
                    self._velocity = v if self._velocity is None else (0.4 * self._velocity[0] + 0.6 * v[0], 0.4 * self._velocity[1] + 0.6 * v[1])
            elif self._velocity is not None and dt_ok and self._coast_run < 3:
                self._last_shift = self._velocity[0] * dt, self._velocity[1] * dt
                self._coast_run += 1
            else:
                self._velocity = None
        self._prev_stability_time = float(timestamp) if timestamp is not None else time.perf_counter()
        self._prev_stability_gray = gray
        self._prev_stability_size = size
        if sharpness < self.config.min_sharpness or motion > self.config.max_motion_px:
            self._stable_run = 0
            return False, sharpness, motion, 0.0
        self._stable_run += 1
        stable = self._stable_run >= self.config.stable_frames
        return stable, sharpness, motion, 1.0

    def _shifted_pose(self, sign: 'float') -> 'np.ndarray | None':
        if self._prev_preview_pose is None or self._last_shift is None:
            return
        if self._prev_pose_tick != self._tick - 1:
            return
        dx, dy = self._last_shift
        step = np.array([[1.0, 0.0, sign * dx], [0.0, 1.0, sign * dy], [0.0, 0.0, 1.0]])
        return as_homography(self._prev_preview_pose) @ step

    def _predict_pose(self) -> 'np.ndarray | None':
        '''上一帧位姿 + 帧间整体位移 = 本帧位姿的预测（航位推算）。'''

        if self._motion_sign == 0.0:
            return
        return self._shifted_pose(self._motion_sign)

    def _calibrate_motion_sign(self, pose: 'np.ndarray', strong: 'bool', prev_strong: 'bool', width: 'int', height: 'int') -> 'None':
        '''连续两帧都是强匹配时，用实测位姿变化标定位移的符号约定。'''

        if not strong or not prev_strong or self._last_shift is None:
            return
        if math.hypot(self._last_shift[0], self._last_shift[1]) < 4.0:
            return
        plus = self._shifted_pose(1.0)
        minus = self._shifted_pose(-1.0)
        if plus is None or minus is None:
            return
        err_plus = self._pose_center_shift(pose, plus, width, height)
        err_minus = self._pose_center_shift(pose, minus, width, height)
        if abs(err_plus - err_minus) < 2.0:
            return
        self._motion_votes = int(np.clip(self._motion_votes + (1 if err_plus < err_minus else -1), -20, 20))
        if self._motion_votes >= 3:
            self._motion_sign = 1.0
            return
        if self._motion_votes <= -3:
            self._motion_sign = -1.0

    @property
    def camera_tilt(self) -> 'tuple[float, float] | None':
        '''梯形量估计（度/半个画面宽）；明显不为 0 说明相机没有正对板面。'''

        return self._tilt

    def _measure_angle(self, image: 'np.ndarray', hint: 'float | None'=None, *, width: 'int'=640, tilt: 'bool'=True) -> 'tuple[float, float]':
        '''板子在这张画面里的绝对方向（LSD 直线段）；顺带累积梯形量统计。'''

        if not self.config.align_guide:
            return (0.0, 0.0)
        if tilt:
            try:
                _a, tilt_conf, measured = measure_alignment(image, None, fixed_tilt=self._tilt)
            except cv2.error:
                tilt_conf, measured = 0.0, (None, None)
            if tilt_conf >= self.config.tilt_min_confidence:
                for k in (0, 1):
                    if measured[k] is not None:
                        self._tilt_hist[k].append(float(measured[k]))
                        del self._tilt_hist[k][:-60]
                if len(self._tilt_hist[0]) >= 8 and len(self._tilt_hist[1]) >= 8:
                    self._tilt = float(np.median(self._tilt_hist[0])), float(np.median(self._tilt_hist[1]))
        try:
            return measure_orientation(image, hint, width=width)
        except cv2.error:
            return (0.0, 0.0)

    def _fill_alignment(self, preview: 'CapturePreview', frame: 'np.ndarray', tolerance: 'float') -> 'None':
        angle, confidence = self._measure_angle(frame, width=480, tilt=self._tick % 3 == 0)
        if confidence >= self.config.align_min_confidence:
            self._last_angle = float(angle)
            self._last_angle_confidence = float(confidence)
        else:
            angle = self._last_angle
        preview.board_angle = float(angle)
        preview.angle_confidence = max(float(confidence), self._last_angle_confidence)
        if not self.config.align_guide or preview.angle_confidence < self.config.align_min_confidence:
            preview.angle_state = 'none'
            return
        if abs(angle) <= tolerance:
            preview.angle_state = 'ok'
            return
        if abs(angle) <= self.config.align_block_deg:
            preview.angle_state = 'warn'
            return
        preview.angle_state = 'bad'

    def _pair_overlaps(self, pose_full: 'np.ndarray', width: 'int', height: 'int') -> 'tuple[float, float, float]':
        '''当前视野与单张已拍照片的重叠比例：(最大值, 同一行最大值, 同一列最大值)。'''

        corners = np.float64([[0, 0], [width, 0], [width, height], [0, height]])
        view = _apply_h(as_homography(pose_full), corners)
        area = max(1.0, abs(float(cv2.contourArea(view.astype(np.float32)))))
        vc = view.mean(axis=0)
        span_x = float(np.linalg.norm(view[1] - view[0]))
        span_y = float(np.linalg.norm(view[3] - view[0]))
        best = side = vertical = 0.0
        for kf in self.keyframes:
            frac = _intersection_area(view, kf.coverage) / area
            if frac < 0.03:
                continue
            best = max(best, frac)
            kc = np.asarray(kf.coverage, dtype=np.float64).reshape(-1, 2).mean(axis=0)
            dx = abs(float(vc[0] - kc[0])) / max(span_x, 1.0)
            dy = abs(float(vc[1] - kc[1])) / max(span_y, 1.0)
            if dy < 0.35 and dx >= dy:
                side = max(side, frac)
                continue
            if not dx < 0.35:
                continue
            if not dy > dx:
                continue
            vertical = max(vertical, frac)
            continue
        return best, side, vertical

    def _mask_scale(self, width: 'int') -> 'float':
        return min(1.0, float(self.config.preview_mask_width) / float(max(1, width)))

    def preview(self, frame: 'np.ndarray', timestamp: 'float | None'=None) -> 'CapturePreview':
        if frame is None or frame.size == 0:
            preview = CapturePreview(message='没有画面', reason='empty')
            self._last_preview = preview
            return preview
        self._last_frame = frame
        self._preview_frame = frame
        self._tick += 1
        prev_strong = self._prev_strong
        self._prev_strong = False
        stable, sharpness, motion, _ = self._stability(frame, timestamp)
        preview = CapturePreview(stable=stable, sharpness=sharpness, motion_px=motion)
        if not self.keyframes:
            self._clear_red_guard()
            preview.coverage_polygons = []
            preview.covered_fraction = 0.0
            preview.new_fraction = 1.0
            self._fill_alignment(preview, frame, self.config.align_first_tolerance_deg)
            preview.can_capture = stable
            if self.config.align_first_required and preview.angle_state in ('warn', 'bad'):
                preview.can_capture = False
                preview.message = f'请先把电路板摆正：当前偏 {preview.board_angle:+.1f}°（板边与画面边平行、圆形指示变绿后再拍第一张）'
                preview.reason = 'align_first'
            elif stable:
                preview.message = '板子已摆正，画面稳定，可以拍摄第一张' if preview.angle_state == 'ok' else '画面稳定，可以拍摄第一张（画面里直线太少，无法检查是否摆正）'
                preview.reason = 'ready_first'
            else:
                preview.message = f'请保持稳定：清晰度 {sharpness:.0f}，移动 {motion:.1f}px'
                preview.reason = 'unstable_first'
            self._last_preview = preview
            return preview
        fh, fw = frame.shape[:2]
        mask_scale = self._mask_scale(fw)
        features = extract_features(frame, max_width=self.config.match_width, nfeatures=self.config.features)
        if features.descriptors.size == 0:
            self._clear_red_guard()
            self._lost_ticks += 1
            preview.message = '特征不足，请对准丝印/焊盘/定位孔'
            preview.reason = 'no_features'
            self._last_preview = preview
            return preview
        local_candidates = self._select_preview_candidates(fw, fh)
        codes = self._extract_codes(features.image)
        preview.code_units = codes.count if codes is not None else 0
        cur_small = self._make_small(features)
        prior_work = None
        predicted_now = self._predict_pose()
        if predicted_now is not None:
            fs = max(features.scale, 1e-6)
            prior_work = as_homography(predicted_now) @ np.diag([1.0 / fs, 1.0 / fs, 1.0])
        best, best_good_count = self._match_preview_candidates(features, codes, local_candidates, cur_small, prior_work)
        if best is None:
            self._lost_ticks += 1
            interval = max(1, int(self.config.global_search_interval))
            if len(self.keyframes) > len(local_candidates) and (self._lost_ticks - 1) % interval == 0:
                local_ids = {kf.index for kf in local_candidates}
                remaining = [kf for kf in self.keyframes if kf.index not in local_ids]
                remaining = self._rank_global_candidates(features, codes, remaining)
                preview.global_fallback = True
                best, global_good = self._match_preview_candidates(features, codes, remaining[:max(1, int(self.config.global_search_candidates))], cur_small, None)
                best_good_count = max(best_good_count, global_good)
        if best is None:
            self._pending_pose = None
            predicted = None
            if self._lost_ticks <= self.config.max_predict_ticks:
                predicted = self._predict_pose()
            if predicted is None and self._lost_ticks <= self.config.max_predict_ticks and self._prev_preview_frame is not None and self._prev_preview_pose is not None:
                frame_motion = self._frame_motion(self._prev_preview_frame, frame)
                if frame_motion is not None:
                    predicted = as_homography(self._prev_preview_pose) @ frame_motion
                    if not is_valid_similarity(predicted):
                        predicted = None
            if predicted is not None:
                preview.pose = predicted
                red_mask = self._warp_coverage_to_view(predicted, fw, fh, mask_scale)
                preview.coverage_polygons = []
                preview.coverage_mask = red_mask
                preview.red_metrics = compute_red_metrics(red_mask)
                preview.covered_fraction = preview.red_metrics.area_fraction
                preview.new_fraction = max(0.0, 1.0 - preview.covered_fraction)
                preview.can_capture = False
                preview.matches = best_good_count
                preview.message = f'未匹配关键帧，红区按运动预测锁定（{preview.covered_fraction:.0%}）；请回到红色重叠区再拍'
                preview.reason = 'motion_only'
                self._prev_preview_frame = frame.copy()
                self._prev_preview_pose = predicted
                self._prev_pose_tick = self._tick
                self._last_preview = preview
                return preview
            self._clear_red_guard()
            self._clear_tracking()
            preview.matches = best_good_count
            preview.message = f'局部与全局都没匹配上（最佳 {best_good_count}），请回退一点'
            preview.reason = 'no_matches'
            self._last_preview = preview
            return preview
        matched_keyframe, matrix_full, match = best
        inliers, good_count = match.inliers, match.good
        preview.match_source = match.source
        preview.matches = good_count
        preview.inliers = inliers
        pose_full = as_homography(matched_keyframe.pose) @ as_homography(matrix_full)
        slack = max(8.0, self.config.pose_jump_frac * fw)
        motion_valid = motion < 900.0
        tracking = self._prev_preview_pose is not None
        shift_prev = self._pose_center_shift(pose_full, self._prev_preview_pose, fw, fh) if tracking else float('inf')
        allowed = slack + 1.5 * motion if motion_valid else float('inf')
        suspicious = not match.strong and (not tracking or shift_prev > allowed)
        self._calibrate_motion_sign(pose_full, match.strong, prev_strong, fw, fh)
        predicted_pose = self._predict_pose()
        if predicted_pose is not None and not match.strong:
            gap = self._pose_center_shift(pose_full, predicted_pose, fw, fh)
            if gap <= max(6.0, 0.02 * fw):
                pose_full = self._blend_pose(predicted_pose, pose_full, 0.25)
                suspicious = False
                preview.match_source = f'{match.source}+运动'
            elif gap > slack:
                suspicious = True
        hold_prediction = False
        if not suspicious:
            self._suspect_run = 0
        if suspicious:
            confirmed = self._pending_pose is not None and motion_valid and self._pose_center_shift(pose_full, self._pending_pose, fw, fh) <= slack + 1.5 * motion
            self._suspect_run += 1
            if predicted_pose is not None and self._suspect_run <= 6:
                self._pending_pose = pose_full.copy()
                pose_full = predicted_pose
                preview.match_source = '运动(特征位置待确认)'
                hold_prediction = True
            elif not confirmed:
                self._pending_pose = pose_full.copy()
                preview.can_capture = False
                preview.message = f'位置确认中（内点 {inliers}）…请停稳，或多保留一点红色重叠'
                preview.reason = 'pose_unconfirmed'
                self._last_preview = preview
                return preview
        elif tracking and motion <= self.config.hold_still_px and shift_prev <= 0.25 * slack:
            pose_full = self._blend_pose(self._prev_preview_pose, pose_full, 0.35)
        if not hold_prediction:
            self._pending_pose = None
        self._lost_ticks = 0
        preview.pose = pose_full
        red_mask = self._warp_coverage_to_view(pose_full, fw, fh, mask_scale)
        preview.coverage_polygons = []
        preview.coverage_mask = red_mask
        preview.verified_keyframes = 1 if np.any(red_mask) else 0
        preview.red_metrics = compute_red_metrics(red_mask)
        preview.covered_fraction = preview.red_metrics.area_fraction
        preview.new_fraction = max(0.0, 1.0 - preview.covered_fraction)
        self._evaluate_red_guard(preview, red_mask, pose_full)
        self._fill_alignment(preview, frame, self.config.align_tolerance_deg)
        pair_best, preview.overlap_side, preview.overlap_vertical = self._pair_overlaps(pose_full, fw, fh)
        cfg = self.config
        need_cross = preview.overlap_side >= 0.03 and preview.overlap_vertical >= 0.03
        if preview.covered_fraction < cfg.min_overlap:
            preview.can_capture = False
            preview.message = f'红色重叠 {preview.covered_fraction:.0%}，至少需要 {cfg.min_overlap:.0%}（建议 30%~50%）；请往已拍区域退回一些'
            preview.reason = 'overlap_low'
        elif pair_best < cfg.min_pair_overlap:
            preview.can_capture = False
            preview.message = f'与任何一张已拍照片的重叠都不到 {cfg.min_pair_overlap:.0%}（当前最多 {pair_best:.0%}）；请对着相邻那张多退回一些'
            preview.reason = 'overlap_low'
        elif need_cross and min(preview.overlap_side, preview.overlap_vertical) < cfg.min_cross_overlap:
            preview.can_capture = False
            which = '左右' if preview.overlap_side < preview.overlap_vertical else '上下'
            preview.message = f'{which}方向的重叠只有 {min(preview.overlap_side, preview.overlap_vertical):.0%}，至少需要 {cfg.min_cross_overlap:.0%}（左右 {preview.overlap_side:.0%} · 上下 {preview.overlap_vertical:.0%}）'
            preview.reason = 'overlap_low'
        elif preview.angle_state == 'bad':
            preview.can_capture = False
            preview.message = f'电路板偏了 {preview.board_angle:+.1f}°，请转正到 ±{cfg.align_block_deg:.0f}° 以内再拍'
            preview.reason = 'align'
        elif preview.covered_fraction > self.config.max_overlap:
            preview.can_capture = False
            preview.message = f'红色覆盖 {preview.covered_fraction:.0%}，移动太少；请移动到一个新的板区域'
            preview.reason = 'overlap_high'
        elif not stable:
            preview.can_capture = False
            preview.message = '位置已对好，但画面未稳定；请停稳后再拍'
            preview.reason = 'unstable'
        else:
            preview.can_capture = True
            preview.message = f'可拍摄 · 重叠 {preview.covered_fraction:.0%} · {match.source} {inliers} · 基元 {preview.code_units}'
            if preview.angle_state == 'warn':
                preview.message += f' · 偏 {preview.board_angle:+.1f}°（建图时按板子方向自动转正）'
            if self.code_error:
                preview.message += f'（基元码异常：{self.code_error}）'
            preview.reason = 'ready'
        if hold_prediction and preview.can_capture:
            preview.can_capture = False
            preview.message = '位置核对中（画面里有与别处相同的元件）…请稍停或稍微移动'
            preview.reason = 'pose_unconfirmed'
        if preview.red_anomaly and preview.can_capture:
            preview.message += f'（红区面积/外形波动：{preview.red_warning}）'
        if match.strong and match.matrix is not None and not hold_prediction:
            self._maybe_bridge(features, codes, cur_small, matched_keyframe, match, local_candidates, motion)
        self._prev_preview_frame = frame.copy()
        self._prev_preview_pose = pose_full.copy()
        self._prev_pose_tick = self._tick
        self._prev_strong = bool(match.strong) and not hold_prediction
        self._last_preview = preview
        return preview

    def _select_preview_candidates(self, width: 'int', height: 'int') -> 'list[CapturedKeyframe]':
        '''挑选本帧要匹配的关键帧，数量固定为 preview_candidates。'''

        limit = max(1, int(self.config.preview_candidates))
        if self._prev_preview_pose is not None:
            corners = np.float64([[0, 0], [width, 0], [width, height], [0, height]])
            view_world = _apply_h(as_homography(self._prev_preview_pose), corners)
            scored = []
            for kf in self.keyframes:
                area = _intersection_area(view_world, kf.coverage)
                if area > 1.0:
                    scored.append((area, kf.index, kf))
            if scored:
                scored.sort(key=(lambda item: (-item[0], -item[1])))
                return [item[2] for item in scored[:limit]]
        return list(reversed(self.keyframes[-limit:]))

    def _extract_codes(self, image: 'np.ndarray') -> 'CodeSet | None':
        if not self.config.use_codes:
            return
        try:
            return extract_codes(image, self._code_config)
        except Exception as exc:
            self.code_error = f'{type(exc).__name__}: {exc}'

    def _refit(self, matrix: 'np.ndarray', src: 'np.ndarray', dst: 'np.ndarray', expected_scale: 'float') -> 'np.ndarray':
        if not self.config.lock_scale:
            return matrix
        return _lock_scale_refit(matrix, src, dst, expected_scale, self.config.lock_scale_tolerance, self.config.ransac_px)

    def _maybe_bridge(self, features: 'FeatureSet', codes: 'CodeSet | None', cur_small: 'np.ndarray | None', main_kf: 'CapturedKeyframe', main: '_KfMatch', candidates: 'list[CapturedKeyframe]', motion: 'float') -> 'None':
        '''扫描桥接：这一帧同时可靠地对上了两张关键帧，就给它们加一条位置约束。

        两张照片各只拍到长插座的一半时，它们之间的直接重叠很窄且全是重复引脚；
        移动经过时“一眼看到两半”的画面能把两张照片的相对位置钉住，
        完成建图时的全局平差会用到这些约束。
        '''

        cfg = self.config
        if not cfg.bridge_edges or self._tick % max(1, int(cfg.bridge_interval)) != 0:
            return
        if motion > 12.0 or main.matrix is None:
            return
        work_h, work_w = features.image.shape[:2]
        center_world = _apply_h(as_homography(main_kf.pose) @ main.matrix, np.float64([[work_w / 2.0, work_h / 2.0]]))[0]
        for other in candidates:
            if other.index == main_kf.index:
                continue
            key = min(other.index, main_kf.index), max(other.index, main_kf.index)
            seen = self._bridge_log.setdefault(key, [])
            if len(seen) >= int(cfg.bridge_max_per_pair):
                continue
            if any((math.hypot(center_world[0] - x, center_world[1] - y) < 0.08 * work_w for x, y in seen)):
                continue
            prior = np.linalg.inv(as_homography(other.pose)) @ as_homography(main_kf.pose) @ main.matrix
            km = self._match_to_keyframe(features, other, codes, cur_small=cur_small, prior=prior)
            if km.matrix is not None:
                if not km.strong:
                    continue
            gx, gy = np.meshgrid(np.linspace(0.1 * work_w, 0.9 * work_w, 6), np.linspace(0.1 * work_h, 0.9 * work_h, 5))
            pts = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=1)
            self._edges.append(_PoseEdge(main_kf.index, other.index, _apply_h(main.matrix, pts), _apply_h(km.matrix, pts), 0.6, True, 'bridge'))
            seen.append((float(center_world[0]), float(center_world[1])))
            self.bridge_count += 1
            return

    def _make_small(self, features: 'FeatureSet') -> 'np.ndarray | None':
        if not self.config.dense_verify:
            return
        gray = features.gray
        k = float(self.config.dense_thumb_width) / float(max(1, self.config.keyframe_width))
        size = max(16, int(round(gray.shape[1] * k))), max(16, int(round(gray.shape[0] * k)))
        return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

    def _dense_check(self, cur_small: 'np.ndarray', keyframe: 'CapturedKeyframe', h3: 'np.ndarray', prior: 'np.ndarray | None', work_size: 'tuple[int, int]') -> 'tuple[float, float, float, bool] | None':
        '''稠密核对。返回 (dx, dy, 相关分数, 是否有多个同样好的位置)。

        dx, dy 是关键帧像素：把 h3 改成 平移(dx,dy)·h3 之后重叠区对得最齐。
        重叠太小或没有纹理时返回 None（无法判断）。
        '''

        thumb = keyframe.thumb
        if thumb is None or cur_small is None:
            return
        th, tw = thumb.shape[:2]
        sk = tw / float(keyframe.shape[1])
        sc = cur_small.shape[1] / float(max(1, work_size[0]))
        m = np.diag([sk, sk, 1.0]) @ as_homography(h3) @ np.diag([1.0 / sc, 1.0 / sc, 1.0])
        corners = _apply_h(m, np.float64([[0, 0], [cur_small.shape[1], 0], [cur_small.shape[1], cur_small.shape[0]], [0, cur_small.shape[0]]]))
        xs = np.sort(corners[:, 0])
        ys = np.sort(corners[:, 1])
        x0 = int(math.ceil(max(0.0, xs[1]))) + 1
        x1 = int(math.floor(min(float(tw), xs[2]))) - 1
        y0 = int(math.ceil(max(0.0, ys[1]))) + 1
        y1 = int(math.floor(min(float(th), ys[2]))) - 1
        if x1 - x0 < 20 or y1 - y0 < 20 or (x1 - x0) * (y1 - y0) < 1400:
            return
        warped = cv2.warpAffine(cur_small, m[:2, :], (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        template = warped[y0:y1, x0:x1]
        if float(template.std()) < 5.0:
            return
        r = max(4, int(round(self.config.dense_search_px * sk)))
        padded = cv2.copyMakeBorder(thumb, r, r, r, r, cv2.BORDER_REFLECT_101)
        search = padded[y0:y1 + 2 * r, x0:x1 + 2 * r]
        res = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        py, px = np.unravel_index(int(np.argmax(res)), res.shape)
        peak = float(res[py, px])
        local_max = (res >= cv2.dilate(res, np.ones((5, 5), np.uint8)) - 1e-6) & (res >= self.config.dense_ambiguous_ratio * peak)
        cand = np.argwhere(local_max)
        far = [c for c in cand if abs(int(c[0]) - py) > 2 if abs(int(c[1]) - px) > 2]
        ambiguous = peak > 0 and len(far) > 0
        if ambiguous:
            if prior is not None:
                center = np.float64([[work_size[0] / 2.0, work_size[1] / 2.0]])
                want = (_apply_h(prior, center)[0] - _apply_h(h3, center)[0]) * sk
                best_d = None
                for c in cand:
                    if float(res[int(c[0]), int(c[1])]) < 0.96 * peak:
                        continue
                    d = math.hypot(float(c[1]) - r - want[0], float(c[0]) - r - want[1])
                    if best_d is None or d < best_d:
                        best_d, py, px = d, int(c[0]), int(c[1])
                peak = float(res[py, px])
                if best_d is not None and best_d <= 2.5:
                    ambiguous = False
        fx, fy = float(px), float(py)
        if 0 < px < res.shape[1] - 1:
            c2, b, a = float(res[py, px + 1]), float(res[py, px]), float(res[py, px - 1])
            den = a - 2 * b + c2
            if den < -1e-6:
                fx += 0.5 * (a - c2) / den
        if 0 < py < res.shape[0] - 1:
            c2, b, a = float(res[py + 1, px]), float(res[py, px]), float(res[py - 1, px])
            den = a - 2 * b + c2
            if den < -1e-6:
                fy += 0.5 * (a - c2) / den
        return (fx - r) / sk, (fy - r) / sk, peak, bool(ambiguous)

    def _match_orb_guided(self, features: 'FeatureSet', keyframe: 'CapturedKeyframe', h3_init: 'np.ndarray') -> 'tuple[np.ndarray | None, int, np.ndarray | None, np.ndarray | None]':
        '''引导匹配：每个特征点只在“预测位置附近”找对应点。

        普通匹配遇到一排一模一样的引脚会因为“最像的有好几个”而全部丢弃；
        已知大致位置后，半径内只剩唯一的那个，重复结构反而提供大量可靠对应点。
        '''

        if features.descriptors.size == 0 or keyframe.descriptors.size == 0:
            return (None, 0, None, None)
        pred = _apply_h(h3_init, features.keypoints).astype(np.float32)
        kp = np.asarray(keyframe.keypoints, dtype=np.float32).reshape(-1, 2)
        radius = float(self.config.guided_radius_px)
        dx = pred[:, None, 0] - kp[None, :, 0]
        near = np.abs(dx) <= radius
        dy = pred[:, None, 1] - kp[None, :, 1]
        near &= np.abs(dy) <= radius
        if int(np.count_nonzero(near.any(axis=1))) < self.config.min_inliers:
            return (None, 0, None, None)
        try:
            matches = self._matcher.match(features.descriptors, keyframe.descriptors, near.astype(np.uint8))
        except cv2.error:
            return (None, 0, None, None)
        matches = [m for m in matches if m.distance <= 70]
        if len(matches) < self.config.min_inliers:
            return None, len(matches), None, None
        src = np.float32([features.keypoints[m.queryIdx] for m in matches]).reshape(-1, 2)
        dst = np.float32([kp[m.trainIdx] for m in matches]).reshape(-1, 2)
        matrix, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=1500, confidence=0.995, refineIters=10)
        if matrix is None or mask is None:
            return (None, 0, None, None)
        inl = mask.reshape(-1) > 0
        n = int(np.count_nonzero(inl))
        if n < self.config.min_inliers:
            return None, n, None, None
        h3 = np.eye(3, dtype=np.float64)
        h3[:2, :] = matrix
        work_h, work_w = features.image.shape[:2]
        h3 = self._refit(h3, src[inl], dst[inl], float(keyframe.shape[1]) / float(max(1, work_w)))
        if not is_valid_similarity(h3):
            return None, n, None, None
        if self._pose_center_shift(h3, h3_init, work_w, work_h) > 1.5 * radius:
            return None, n, None, None
        return h3, n, src[inl], dst[inl]

    def _match_to_keyframe(self, features: 'FeatureSet', keyframe: 'CapturedKeyframe', codes: 'CodeSet | None'=None, *, max_iters: 'int'=2000, cur_small: 'np.ndarray | None'=None, prior: 'np.ndarray | None'=None) -> '_KfMatch':
        '''特征匹配（纹理+基元码）之后，再用稠密核对把关。

        prior：运动预测给出的 工作坐标 -> 关键帧像素 变换（可无）。
        * 特征给出的位置核对通过：采用；
        * 核对发现“错开一段”（重复引脚的典型错误）：平移到对齐的位置，
          再用引导匹配取精确对应点；
        * 核对分数很低：位置是认错的，丢弃；有运动预测时改从预测位置核对；
        * 特征完全匹配不上但有运动预测：从预测位置做稠密定位。
        '''

        km = self._match_fused(features, keyframe, codes, max_iters=max_iters)
        if not self.config.dense_verify or cur_small is None or keyframe.thumb is None:
            return km
        work_h, work_w = features.image.shape[:2]
        size = work_w, work_h
        cfg = self.config
        attempts = []
        if km.matrix is not None:
            attempts.append((km.matrix, True))
        if prior is not None and is_valid_similarity(prior):
            attempts.append((prior, False))
        jump = len(attempts) == 2 and self._pose_center_shift(km.matrix, prior, work_w, work_h) > 0.08 * work_w
        if jump:
            attempts.reverse()
        unverifiable = False
        prior_unverifiable = False
        for init, from_features in attempts:
            try:
                chk = self._dense_check(cur_small, keyframe, init, prior, size)
            except cv2.error:
                chk = None
            if chk is None:
                unverifiable = unverifiable or from_features
                prior_unverifiable = prior_unverifiable or not from_features
                continue
            dx, dy, score, ambiguous = chk
            if score < cfg.dense_reject_score:
                continue
            if jump:
                if not from_features:
                    if score < cfg.dense_strong_score:
                        continue
            sure = score >= cfg.dense_strong_score and not ambiguous
            if jump and from_features and prior_unverifiable:
                sure = False
            moved = math.hypot(dx, dy)
            if from_features and moved <= 6.0:
                km.strong = bool(km.strong and sure)
                if ambiguous and prior is None:
                    km.source += '(重复图案)'
                return km
            shifted = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]]) @ as_homography(init)
            g_h, g_n, g_src, g_dst = self._match_orb_guided(features, keyframe, shifted)
            if g_h is not None and g_src is not None and g_dst is not None:
                return _KfMatch(g_h, g_n, km.good, g_src, g_dst, sure, '稠密+引导')
            grid = self._overlap_grid(shifted, size, keyframe.shape)
            if grid is None:
                continue
            return _KfMatch(shifted, max(self.config.min_inliers, int(score * 40)), km.good, grid[0], grid[1], bool(sure and score >= 0.6), '稠密')
        if unverifiable and km.matrix is not None:
            km.strong = False
            return km
        return _KfMatch(None, km.inliers, km.good)

    def _match_fused(self, features: 'FeatureSet', keyframe: 'CapturedKeyframe', codes: 'CodeSet | None'=None, *, max_iters: 'int'=2000) -> '_KfMatch':
        '''当前画面 -> 某关键帧：ORB 纹理匹配与基元码匹配各算一次，再融合。

        * 两者都成功且位置一致：互相印证，合并两边的对应点重新拟合，标记为强匹配；
        * 只有一方成功：采用它，数量足够才算强匹配；
        * 两者矛盾：说明其中一个被重复纹理/重复焊盘骗了，结果只作为弱匹配，
          交给预览的时序确认去裁决，不会直接画红区。
        '''

        h_orb, n_orb, good, s_orb, d_orb = self._match_orb(features, keyframe, max_iters=max_iters)
        cm = None
        if self.config.use_codes and codes is not None and keyframe.codes is not None:
            try:
                cm = match_codes(codes, keyframe.codes, self._code_config)
            except Exception as exc:
                self.code_error = f'{type(exc).__name__}: {exc}'
                cm = None
        code_ok = cm is not None and cm.ok and cm.matrix is not None and cm.src is not None and cm.dst is not None
        if h_orb is None and not code_ok:
            return _KfMatch(None, n_orb, good)
        work_h, work_w = features.image.shape[:2]
        expected = float(keyframe.shape[1]) / float(max(1, work_w))
        h_code = None
        if code_ok:
            h_code = self._refit(cm.matrix, cm.src, cm.dst, expected)
            if not is_valid_similarity(h_code):
                h_code = None
                code_ok = False
        if h_orb is not None and code_ok and h_code is not None:
            shift = self._pose_center_shift(h_orb, h_code, work_w, work_h)
            if shift <= self.config.code_agree_px:
                src = np.vstack([s_orb, cm.src]).astype(np.float32)
                dst = np.vstack([d_orb, cm.dst]).astype(np.float32)
                joint = self._refit(h_orb, src, dst, expected)
                return _KfMatch(joint, n_orb + cm.inliers, good, src, dst, True, '纹理+基元码')
            if cm.inliers >= self.config.code_strong_inliers and n_orb < self.config.strong_inliers:
                return _KfMatch(h_code, cm.inliers, good, cm.src, cm.dst, False, '基元码(纹理不一致)')
            return _KfMatch(h_orb, n_orb, good, s_orb, d_orb, False, '纹理(基元码不一致)')
        if h_orb is not None:
            return _KfMatch(h_orb, n_orb, good, s_orb, d_orb, n_orb >= self.config.strong_inliers, '纹理')
        if h_code is None:
            return _KfMatch(None, n_orb, good)
        return _KfMatch(h_code, cm.inliers, good, cm.src, cm.dst, cm.inliers >= self.config.code_strong_inliers, '基元码')

    def _rank_global_candidates(self, features: 'FeatureSet', codes: 'CodeSet | None', remaining: 'list[CapturedKeyframe]') -> 'list[CapturedKeyframe]':
        '''丢失后重新找回：优先按基元码一致数量给全部关键帧排序（每张约 1ms）。'''

        if codes is not None:
            if self.config.use_codes and codes.count > 0:
                scored = []
                for kf in remaining:
                    score = 0
                    if kf.codes is not None:
                        try:
                            score = int(match_codes(codes, kf.codes, self._code_config).inliers)
                        except Exception:
                            score = 0
                    scored.append((score, kf))
                if any((score > 0 for score, _kf in scored)):
                    scored.sort(key=(lambda item: -item[0]))
                    return [kf for _score, kf in scored]
        return sorted(remaining, key=(lambda kf: int(np.count_nonzero(features.global_descriptor != kf.global_descriptor))))

    def _match_orb(self, features: 'FeatureSet', keyframe: 'CapturedKeyframe', *, max_iters: 'int'=2000) -> 'tuple[np.ndarray | None, int, int, np.ndarray | None, np.ndarray | None]':
        '''当前特征 -> 某关键帧 的 ORB+RANSAC 匹配。

        返回 (3x3 矩阵[特征工作坐标 -> 关键帧像素], 内点数, good 数,
        内点源坐标, 内点目标坐标)。失败时矩阵为 None。
        '''

        if features.descriptors.size == 0 or keyframe.descriptors.size == 0:
            return (None, 0, 0, None, None)
        try:
            knn = self._matcher.knnMatch(features.descriptors, keyframe.descriptors, k=2)
        except cv2.error:
            return (None, 0, 0, None, None)
        good = []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < self.config.ratio * n.distance:
                good.append(m)
        good_count = len(good)
        if good_count < self.config.min_matches:
            return None, 0, good_count, None, None
        src = np.float32([features.keypoints[m.queryIdx] for m in good]).reshape(-1, 2)
        dst = np.float32([keyframe.keypoints[m.trainIdx] for m in good]).reshape(-1, 2)
        matrix, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=self.config.ransac_px, maxIters=max_iters, confidence=0.997, refineIters=10)
        if matrix is None or mask is None:
            return None, 0, good_count, None, None
        inlier_mask = mask.reshape(-1) > 0
        inliers = int(np.count_nonzero(inlier_mask))
        if inliers < self.config.min_inliers:
            return None, inliers, good_count, None, None
        src_in = src[inlier_mask]
        dst_in = dst[inlier_mask]
        h3 = np.eye(3, dtype=np.float64)
        h3[:2, :] = matrix
        if self.config.lock_scale:
            work_w = float(max(1, features.image.shape[1]))
            expected = float(keyframe.shape[1]) / work_w
            h3 = _lock_scale_refit(h3, src_in, dst_in, expected, self.config.lock_scale_tolerance, self.config.ransac_px)
        if not is_valid_similarity(h3):
            return None, inliers, good_count, None, None
        return h3, inliers, good_count, src_in, dst_in

    def _match_preview_candidates(self, features: 'FeatureSet', codes: 'CodeSet | None', candidates: 'list[CapturedKeyframe]', cur_small: 'np.ndarray | None'=None, prior_work: 'np.ndarray | None'=None) -> 'tuple[tuple[CapturedKeyframe, np.ndarray, _KfMatch] | None, int]':
        '''在候选里取最可靠的一张：强匹配优先，其次一致数量最多。'''

        best = None
        best_rank = (-1, -1)
        best_good_count = 0
        for candidate in candidates:
            prior = None
            if prior_work is not None:
                prior = np.linalg.inv(as_homography(candidate.pose)) @ prior_work
            match = self._match_to_keyframe(features, candidate, codes, max_iters=3000, cur_small=cur_small, prior=prior)
            best_good_count = max(best_good_count, match.good)
            if match.matrix is None:
                continue
            matrix_full = match.matrix @ np.diag([features.scale, features.scale, 1.0])
            matrix_full = matrix_full[:2, :].astype(np.float32)
            if not is_valid_similarity(matrix_full):
                continue
            agree = prior is not None and self._pose_center_shift(match.matrix, prior, features.image.shape[1], features.image.shape[0]) <= max(12.0, 0.04 * features.image.shape[1])
            rank = (2 if agree else 0) + (1 if match.strong else 0), match.inliers
            if rank > best_rank:
                best = candidate, matrix_full, match
                best_rank = rank
            if not match.strong:
                continue
            if not agree and prior is not None:
                continue
            return best, best_good_count
        return best, best_good_count

    def _project_coverage(self, pose_current: 'np.ndarray', width: 'int', height: 'int') -> 'list[np.ndarray]':
        inv = invert_affine(pose_current)
        result = []
        for kf in self.keyframes:
            poly = np.asarray(kf.coverage, dtype=np.float32).reshape(-1, 1, 2)
            mapped = cv2.transform(poly, inv).reshape(-1, 2)
            if mapped[:, 0].max() < -20 or mapped[:, 1].max() < -20:
                continue
            if mapped[:, 0].min() > width + 20 or mapped[:, 1].min() > height + 20:
                continue
            result.append(mapped)
        return result

    def _warp_coverage_to_view(self, pose_current: 'np.ndarray', width: 'int', height: 'int', scale: 'float'=1.0) -> 'np.ndarray':
        '''把板级覆盖并集 warp 到某视野（pose_current: 视野像素 -> 世界）。

        scale<1 时输出按比例缩小的 mask（宽高比不变），用于廉价预览/统计。
        '''

        k = float(scale) if scale and scale > 0 else 1.0
        out_w = max(1, int(round(width * k)))
        out_h = max(1, int(round(height * k)))
        if self._coverage_mask is None:
            return np.zeros((out_h, out_w), dtype=np.uint8)
        combined = self._world_to_overview() @ as_homography(pose_current)
        try:
            inverse = np.diag([k, k, 1.0]) @ np.linalg.inv(combined)
            return cv2.warpAffine(self._coverage_mask, inverse[:2, :].astype(np.float32), (out_w, out_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        except (np.linalg.LinAlgError, cv2.error):
            return np.zeros((out_h, out_w), dtype=np.uint8)

    @staticmethod
    def _rasterize_coverage(polygons: 'list[np.ndarray]', width: 'int', height: 'int') -> 'np.ndarray':
        mask = np.zeros((height, width), dtype=np.uint8)
        for poly in polygons:
            pts = np.round(poly).astype(np.int32)
            if pts.shape[0] >= 3:
                cv2.fillPoly(mask, [pts], 255)
        return mask

    def _coverage_fraction(self, polygons: 'list[np.ndarray]', width: 'int', height: 'int') -> 'float':
        if not polygons:
            return 0.0
        mask = self._rasterize_coverage(polygons, width, height)
        return float(np.count_nonzero(mask)) / float(max(1, width * height))

    def _evaluate_red_guard(self, preview: 'CapturePreview', red_mask: 'np.ndarray', pose_current: 'np.ndarray') -> 'None':
        '''面积 + 外形记忆的快速 guard。

        这是“体检”，不是唯一判据：面积合法变化（例如回到旧区域）可能被
        短期标记，但必须连续多帧异常才禁用拍摄，避免误杀正常移动。
        '''

        metrics = preview.red_metrics
        if self._capture_red_metrics is not None and self._capture_red_mask is not None and self._capture_red_pose is not None and self._capture_red_metrics.area_px > 0:
            prev = self._capture_red_metrics
            prev_mask = self._capture_red_mask
            prev_pose = self._capture_red_pose
        else:
            prev = self._prev_red_metrics
            prev_mask = self._prev_red_mask
            prev_pose = self._prev_red_pose
        if prev is not None and prev_mask is not None and prev_pose is not None and prev.area_px > 0 and prev_mask.shape == red_mask.shape:
            try:
                full_w = float(self._last_frame.shape[1]) if self._last_frame is not None else float(red_mask.shape[1])
                k = float(red_mask.shape[1]) / max(1.0, full_w)
                to_small = np.diag([k, k, 1.0])
                to_full = np.diag([1.0 / k, 1.0 / k, 1.0])
                mapping = to_small @ np.linalg.inv(as_homography(pose_current)) @ as_homography(prev_pose) @ to_full
                warped = cv2.warpAffine(prev_mask, mapping[:2, :].astype(np.float32), (red_mask.shape[1], red_mask.shape[0]), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                inter = int(np.count_nonzero((warped > 0) & (red_mask > 0)))
                union = int(np.count_nonzero((warped > 0) | (red_mask > 0)))
                preview.red_iou = float(inter) / float(max(1, union))
            except (cv2.error, np.linalg.LinAlgError):
                preview.red_iou = 0.0
            preview.red_area_growth = float(metrics.area_px - prev.area_px) / float(max(1, prev.area_px))
            preview.red_shape_distance = metrics.shape_distance(prev)
            anomaly = False
            reasons = []
            if preview.red_area_growth > self.config.red_area_growth_warn and preview.red_iou < self.config.red_iou_warn:
                anomaly = True
                reasons.append(f'面积{preview.red_area_growth:+.0%}')
            if preview.red_area_growth > self.config.red_area_growth_warn * 1.8:
                anomaly = True
                reasons.append('面积突增')
            if preview.red_shape_distance > self.config.red_shape_warn and preview.red_area_growth > 0.2:
                anomaly = True
                reasons.append('外形突变')
            if metrics.components > prev.components + 2 and metrics.largest_share < 0.55:
                anomaly = True
                reasons.append('红区碎裂')
            if anomaly:
                self._red_anomaly_run += 1
                preview.red_warning = '，'.join(reasons)
            else:
                self._red_anomaly_run = 0
                preview.red_warning = ''
            preview.red_anomaly = self._red_anomaly_run >= self.config.red_anomaly_frames
        else:
            self._red_anomaly_run = 0
        self._prev_red_mask = red_mask.copy()
        self._prev_red_pose = np.asarray(pose_current, dtype=np.float64).reshape(3, 3).copy()
        self._prev_red_metrics = metrics

    def _world_bounds(self) -> 'tuple[float, float, float, float] | None':
        if not self.keyframes:
            return
        polys = [np.asarray(kf.coverage, dtype=np.float64).reshape(-1, 2) for kf in self.keyframes]
        pts = np.vstack(polys)
        return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())

    def _fit_overview_scale(self, span_x: 'float', span_y: 'float') -> 'float':
        span_x = max(span_x, 1.0)
        span_y = max(span_y, 1.0)
        scale = float(self.config.overview_scale)
        scale = min(scale, self.config.overview_max_side / span_x, self.config.overview_max_side / span_y)
        scale = min(scale, math.sqrt(self.config.overview_max_pixels / (span_x * span_y)))
        return max(0.08, min(1.0, scale))

    def _bounds_with_margin(self, scale: 'float') -> 'tuple[float, float, float, float] | None':
        bounds = self._world_bounds()
        if bounds is None:
            return
        margin = self.config.overview_margin_px / max(scale, 1e-6)
        return bounds[0] - margin, bounds[1] - margin, bounds[2] + margin, bounds[3] + margin

    def _canvas_size(self, bounds: 'tuple[float, float, float, float]', scale: 'float') -> 'tuple[int, int]':
        return max(1, int(math.ceil((bounds[2] - bounds[0]) * scale))), max(1, int(math.ceil((bounds[3] - bounds[1]) * scale)))

    def _world_to_overview(self) -> 'np.ndarray':
        s = self._canvas_scale
        ox, oy = float(self._canvas_origin[0]), float(self._canvas_origin[1])
        return np.array([[s, 0, -ox * s], [0, s, -oy * s], [0, 0, 1]], dtype=np.float64)

    def _allocate_canvas(self, origin: 'tuple[float, float]', scale: 'float', size: 'tuple[int, int]', with_image: 'bool'=True) -> 'None':
        width, height = size
        if with_image:
            self._canvas = np.zeros((height, width, 3), dtype=np.uint8)
            self._owner_dist = np.full((height, width), 255, dtype=np.uint8)
        else:
            self._canvas = np.zeros((1, 1, 3), dtype=np.uint8)
            self._owner_dist = None
        self._coverage_mask = np.zeros((height, width), dtype=np.uint8)
        self._coverage_distance = None
        self._canvas_origin = np.array(origin, dtype=np.float64)
        self._canvas_scale = float(scale)

    def _expand_canvas(self, new_origin: 'tuple[float, float]', new_size: 'tuple[int, int]') -> 'None':
        if self._canvas is None or self._coverage_mask is None:
            raise AssertionError
        old = self._canvas
        old_mask = self._coverage_mask
        old_origin = self._canvas_origin.copy()
        scale = self._canvas_scale
        new_w, new_h = new_size
        has_image = old.shape[:2] == old_mask.shape[:2]
        dx = int(round((old_origin[0] - new_origin[0]) * scale))
        dy = int(round((old_origin[1] - new_origin[1]) * scale))
        canvas = np.zeros((new_h, new_w, 3), dtype=np.uint8) if has_image else np.zeros((1, 1, 3), dtype=np.uint8)
        mask = np.zeros((new_h, new_w), dtype=np.uint8)
        old_owner = self._owner_dist
        keep_owner = has_image and old_owner is not None and old_owner.shape == old_mask.shape
        owner = np.full((new_h, new_w), 255, dtype=np.uint8) if keep_owner else None
        x0, y0 = max(0, dx), max(0, dy)
        sx0, sy0 = max(0, -dx), max(0, -dy)
        copy_w = min(old_mask.shape[1] - sx0, new_w - x0)
        copy_h = min(old_mask.shape[0] - sy0, new_h - y0)
        if copy_w > 0 and copy_h > 0:
            if has_image:
                canvas[y0:y0 + copy_h, x0:x0 + copy_w] = old[sy0:sy0 + copy_h, sx0:sx0 + copy_w]
            if owner is not None and old_owner is not None:
                owner[y0:y0 + copy_h, x0:x0 + copy_w] = old_owner[sy0:sy0 + copy_h, sx0:sx0 + copy_w]
            mask[y0:y0 + copy_h, x0:x0 + copy_w] = old_mask[sy0:sy0 + copy_h, sx0:sx0 + copy_w]
        self._owner_dist = owner
        self._canvas = canvas
        self._coverage_mask = mask
        self._coverage_distance = None
        self._canvas_origin = np.array(new_origin, dtype=np.float64)

    def _blend_keyframe(self, keyframe: 'CapturedKeyframe', image: 'np.ndarray') -> 'None':
        '''把一张关键帧并入总览。

        只在该关键帧落在总览里的包围盒（ROI）内运算；重叠区的归属由
        “内容接缝”决定，接缝两侧再做几个像素的羽化。
        '''

        if self._canvas is None or self._coverage_mask is None:
            raise AssertionError
        try:
            self._blend_keyframe_roi(keyframe, image)
            return
        except cv2.error:
            self._blend_keyframe_legacy(keyframe, image)

    def _blend_keyframe_roi(self, keyframe: 'CapturedKeyframe', image: 'np.ndarray') -> 'None':
        canvas_h, canvas_w = self._canvas.shape[:2]
        transform = self._world_to_overview() @ as_homography(keyframe.pose)
        h, w = image.shape[:2]
        corners = _apply_h(transform, np.float64([[0, 0], [w, 0], [w, h], [0, h]]))
        x0 = max(0, int(math.floor(float(corners[:, 0].min()))) - 2)
        y0 = max(0, int(math.floor(float(corners[:, 1].min()))) - 2)
        x1 = min(canvas_w, int(math.ceil(float(corners[:, 0].max()))) + 3)
        y1 = min(canvas_h, int(math.ceil(float(corners[:, 1].max()))) + 3)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        local = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]]) @ transform
        size = x1 - x0, y1 - y0
        warped = cv2.warpAffine(image, local[:2, :], size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        valid_src = np.full((h, w), 255, dtype=np.uint8)
        valid_src[:2, :] = 0
        valid_src[-2:, :] = 0
        valid_src[:, :2] = 0
        valid_src[:, -2:] = 0
        mask = cv2.warpAffine(valid_src, local[:2, :], size, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        if not np.any(mask):
            return
        canvas_roi = self._canvas[y0:y1, x0:x1]
        cover_roi = self._coverage_mask[y0:y1, x0:x1]
        owner_roi = None
        new_dist = None
        if self._owner_dist is not None and self._owner_dist.shape == self._coverage_mask.shape:
            owner_roi = self._owner_dist[y0:y1, x0:x1]
            new_dist = cv2.warpAffine(self._center_distance_map(h, w), local[:2, :], size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        existing = cover_roi > 0
        new_area = mask & ~existing
        overlap = mask & existing
        overlap_px = int(np.count_nonzero(overlap))
        if self.config.exposure_compensate and overlap_px > 300:
            old_mean = canvas_roi[overlap].astype(np.float32).mean(axis=0)
            new_mean = warped[overlap].astype(np.float32).mean(axis=0)
            gain = np.clip(old_mean / np.maximum(new_mean, 1.0), 0.75, 1.35)
            warped = np.clip(warped.astype(np.float32) * gain.reshape(1, 1, 3), 0, 255).astype(np.uint8)
        write = new_area.copy()
        if overlap_px > 0 and np.any(new_area):
            take_new = None
            if self.config.content_seam:
                try:
                    prefer = self.config.seam_center_priority
                    take_new = self._content_seam(canvas_roi, warped, overlap, new_area, mask, new_dist if prefer else None, owner_roi if prefer else None)
                except cv2.error:
                    take_new = None
            if take_new is None:
                take_new = self._straight_seam(overlap, existing, mask)
            write |= take_new
        if np.any(write):
            feather = float(self.config.seam_feather_px)
            band = None
            if feather >= 1.0 and overlap_px > 0:
                dist = cv2.distanceTransform(write.astype(np.uint8), cv2.DIST_L2, 3)
                band = write & overlap & (dist < feather)
            if band is not None and np.any(band):
                solid = write & ~band
                canvas_roi[solid] = warped[solid]
                alpha = np.clip(dist[band] / feather, 0.0, 1.0).reshape(-1, 1)
                mixed = alpha * warped[band].astype(np.float32) + (1.0 - alpha) * canvas_roi[band].astype(np.float32)
                canvas_roi[band] = np.clip(mixed, 0, 255).astype(np.uint8)
            else:
                canvas_roi[write] = warped[write]
            if owner_roi is not None and new_dist is not None:
                owner_roi[write] = new_dist[write]
        cover_roi[mask] = 255
        self._coverage_distance = None
        self._overview_version += 1

    def _protect_package_bodies(self) -> 'int':
        '''芯片/器件本体整块取自同一张照片，返回处理的器件数。

        芯片本体内部没有“板面空白”，接缝在里面怎么走都会切过字符：两张照片
        哪怕只差 1~2 px、亮度略有不同，字就被切断、重影或被羽化抹淡，而这些字
        正是识别芯片型号的依据。这里在合成好的总览上找出一个个器件块（非绿色、
        开运算去掉细丝印/走线后剩下的大块），对每块找完整拍到它（连外扩一圈）
        的照片，取它最居中的那张整块贴回去：亮度按外圈板面匹配，外扩带内羽化，
        本体及字符本身是那张照片的原样。没有任何一张拍全的器件保持原样。
        '''

        canvas, cover = self._canvas, self._coverage_mask
        if canvas is None or cover is None or cover.shape != canvas.shape[:2] or not self.keyframes:
            return 0
        H, W = canvas.shape[:2]
        valid = cover > 0
        green = cv2.inRange(cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV), (35, 40, 25), (95, 255, 255)) > 0
        n_valid = int(np.count_nonzero(valid))
        if n_valid == 0 or np.count_nonzero(green & valid) < 0.2 * n_valid:
            return 0
        scale = float(self._canvas_scale)
        body = (~green & valid).astype(np.uint8)
        body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        rs = max(4, int(round(9.0 * scale)))
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rs + 1, 2 * rs + 1))
        seeds = cv2.erode(body, disc)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(seeds, connectivity=4)
        if count <= 1:
            return 0
        w2o = self._world_to_overview()
        frames = []
        for kf in self.keyframes:
            t = w2o @ as_homography(kf.pose)
            kh, kw = kf.shape
            frames.append((kf, t, np.linalg.inv(t), kw, kh))
        pad = max(3, int(round(8.0 * scale)))
        ring_w = max(3, int(round(6.0 * scale)))
        grow = rs + pad
        min_area = 60.0 * scale * scale
        images = {}
        patched = 0
        for label in range(1, count):
            sx, sy, sw, sh, area = (int(v) for v in stats[label])
            if area < min_area or sw * sh > 0.03 * H * W:
                continue
            x0, y0 = max(0, sx - grow - ring_w - 1), max(0, sy - grow - ring_w - 1)
            x1, y1 = min(W, sx + sw + grow + ring_w + 1), min(H, sy + sh + grow + ring_w + 1)
            seed = (labels[y0:y1, x0:x1] == label).astype(np.uint8)
            comp = cv2.dilate(seed, disc) & body[y0:y1, x0:x1]
            region = cv2.dilate(comp, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
            ys, xs = np.nonzero(region)
            if xs.size == 0:
                continue
            bx0, bx1 = x0 + float(xs.min()), x0 + float(xs.max()) + 1.0
            by0, by1 = y0 + float(ys.min()), y0 + float(ys.max()) + 1.0
            box = np.float64([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]])
            best, best_d = -1, float('inf')
            for idx, (_kf, _t, inv, kw, kh) in enumerate(frames):
                p = _apply_h(inv, box)
                m = 3.0
                if not (p[:, 0].min() < m or p[:, 1].min() < m):
                    if p[:, 0].max() > kw - m or p[:, 1].max() > kh - m:
                        continue
                    c = p.mean(axis=0)
                    d = max(abs(c[0] - kw / 2.0) / kw, abs(c[1] - kh / 2.0) / kh)
                    if not d < best_d:
                        continue
                    best, best_d = idx, d
            if best < 0:
                continue
            kf, t, _inv, _kw, _kh = frames[best]
            image = images.get(best)
            if image is None:
                image = cv2.imdecode(np.frombuffer(kf.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                images[best] = image
            local = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]]) @ t
            warped = cv2.warpAffine(image, local[:2, :], (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            outer = cv2.dilate(region, np.ones((2 * ring_w + 1, 2 * ring_w + 1), np.uint8))
            roi = canvas[y0:y1, x0:x1]
            ring = (outer > 0) & (region == 0) & green[y0:y1, x0:x1] & valid[y0:y1, x0:x1]
            if np.count_nonzero(ring) >= 30:
                gain = roi[ring].astype(np.float32).mean(axis=0) / np.maximum(warped[ring].astype(np.float32).mean(axis=0), 1.0)
                warped = np.clip(warped.astype(np.float32) * np.clip(gain, 0.8, 1.25), 0, 255)
            alpha = np.clip(cv2.distanceTransform(region, cv2.DIST_L2, 3) / float(pad), 0.0, 1.0)[(..., None)]
            roi[:] = np.clip(alpha * warped + (1.0 - alpha) * roi.astype(np.float32), 0, 255).astype(np.uint8)
            patched += 1
            continue
        if patched:
            self._overview_version += 1
        return patched

    def _center_distance_map(self, h: 'int', w: 'int') -> 'np.ndarray':
        '''照片像素离照片中心的归一化距离（切比雪夫：0=中心，200=边缘）。'''

        cache = getattr(self, '_center_dist_cache', None)
        if cache is not None and cache.shape == (h, w):
            return cache
        dx = np.abs(np.arange(w, dtype=np.float32) - (w - 1) / 2.0) / max(1.0, w / 2.0)
        dy = np.abs(np.arange(h, dtype=np.float32) - (h - 1) / 2.0) / max(1.0, h / 2.0)
        out = np.clip(np.maximum.outer(dy, dx) * 200.0, 0, 200).astype(np.uint8)
        self._center_dist_cache = out
        return out

    @staticmethod
    def _content_seam(canvas_roi: 'np.ndarray', warped: 'np.ndarray', overlap: 'np.ndarray', new_area: 'np.ndarray', mask: 'np.ndarray', new_dist: 'np.ndarray | None'=None, old_dist: 'np.ndarray | None'=None) -> 'np.ndarray | None':
        '''内容接缝：返回重叠区中应取新图的像素。

        代价 = 两图差异（错位、高元件视差处大）+ 是否是“物体”（非板面：元件、
        引脚、焊盘、文字）。用分水岭从“旧图一侧”和“新图一侧”同时向重叠区生长：
        先各自占满代价高的物体，最后在代价低的地方——两图一致的板面空白处——
        相遇，那里就是接缝。于是每个元件/基础单元整体来自同一张照片。

        给了 new_dist/old_dist（各像素离各自照片中心的远近）时，重叠区里
        明显更靠近某一张照片中心的板面也作为那一侧的种子：接缝大致落在两张照片
        中心的中线附近，元件整体取自它更居中（畸变、视差、暗角都最小）的那张。
        '''

        g_old = cv2.cvtColor(canvas_roi, cv2.COLOR_BGR2GRAY)
        g_new = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        diff = cv2.GaussianBlur(cv2.absdiff(g_old, g_new), (0, 0), 2.0)
        green_new = cv2.inRange(cv2.cvtColor(warped, cv2.COLOR_BGR2HSV), (35, 40, 25), (95, 255, 255))
        green_old = cv2.inRange(cv2.cvtColor(canvas_roi, cv2.COLOR_BGR2HSV), (35, 40, 25), (95, 255, 255))
        overlap_px = max(1, int(np.count_nonzero(overlap)))
        if int(np.count_nonzero((green_new > 0) & overlap)) >= 0.2 * overlap_px:
            is_object = (green_new == 0) | (green_old == 0)
        else:
            edges = cv2.Canny(g_old, 40, 120) | cv2.Canny(g_new, 40, 120)
            density = cv2.blur((edges > 0).astype(np.float32), (9, 9))
            is_object = density > 0.08
        is_object = cv2.dilate(is_object.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        cost = np.minimum(255.0, diff.astype(np.float32) * 3.0 + is_object.astype(np.float32) * 90.0)
        relief = ((255.0 - cost) // 24 * 24).astype(np.uint8)
        markers = np.zeros(mask.shape, dtype=np.int32)
        markers[~mask] = 1
        markers[new_area] = 2
        if new_dist is not None and old_dist is not None:
            known = old_dist < 255
            plain = overlap & ~is_object & known
            nd = new_dist.astype(np.int16)
            od = old_dist.astype(np.int16)
            markers[plain & (nd + 30 < od)] = 2
            markers[plain & (od + 30 < nd)] = 1
        if not np.any(markers == 1):
            return overlap.copy()
        cv2.watershed(cv2.cvtColor(relief, cv2.COLOR_GRAY2BGR), markers)
        return (markers == 2) & overlap

    @staticmethod
    def _straight_seam(overlap: 'np.ndarray', existing: 'np.ndarray', mask: 'np.ndarray') -> 'np.ndarray':
        '''备用：重叠区包围盒中线的直线接缝。'''

        take = np.zeros(mask.shape, dtype=bool)
        ys, xs = np.where(overlap)
        if xs.size == 0:
            return take
        oy, ox = np.where(existing)
        ny, nx = np.where(mask)
        old_cx = float(ox.mean()) if ox.size else 0.0
        old_cy = float(oy.mean()) if oy.size else 0.0
        new_cx = float(nx.mean()) if nx.size else 0.0
        new_cy = float(ny.mean()) if ny.size else 0.0
        span_x = int(xs.max() - xs.min()) + 1
        span_y = int(ys.max() - ys.min()) + 1
        if span_x >= span_y:
            seam = (float(xs.min()) + float(xs.max())) / 2.0
            cols = np.arange(mask.shape[1])[None, :]
            if new_cx >= old_cx:
                take = overlap & (cols >= seam + 2)
                return take
            take = None & (cols <= seam - 2)
            return take
        seam = (float(ys.min()) + float(ys.max())) / 2.0
        rows = np.arange(mask.shape[0])[:, None]
        take = overlap & (rows >= seam + 2 if new_cy >= old_cy else rows <= seam - 2)
        return take

    def _refine_pair_dense(self, current: 'np.ndarray', keyframe: 'CapturedKeyframe', h3: 'np.ndarray', target: 'np.ndarray | None'=None, shrink_frac: 'float'=0.0, max_shift_px: 'float | None'=None, target_mask: 'np.ndarray | None'=None) -> 'np.ndarray | None':
        '''稠密对位：在重叠区用 ECC 把“新图->旧关键帧”的变换精修到亚像素。

        特征点只有几十上百个且分布不均；ECC 用重叠区全部像素。为了不被高元件
        （电解电容、接线端子）顶部的视差带偏，先剔除初始对位后差异最大的 25% 像素，
        让对位由板面（走线、丝印、焊盘）决定。

        shrink_frac > 0：重叠区先向中心缩小一圈（占较短边的比例）再参与对位。
        target_mask：target 上可参与对位的像素（板面）；可用像素太少时忽略。
        '''

        if target is None:
            target = cv2.imdecode(np.frombuffer(keyframe.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if target is None:
            return
        th, tw = target.shape[:2]
        m = as_homography(h3)
        warped = cv2.warpAffine(current, m[:2, :], (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        valid = cv2.warpAffine(np.full(current.shape[:2], 255, dtype=np.uint8), m[:2, :], (tw, th), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        x, y, rw, rh = cv2.boundingRect(valid)
        if rw < 48 or rh < 48:
            return
        s = min(1.0, 720.0 / float(max(rw, rh)))
        size = max(32, int(round(rw * s))), max(32, int(round(rh * s)))
        sx, sy = size[0] / float(rw), size[1] / float(rh)
        tg = _to_gray(target[y:y + rh, x:x + rw])
        mg = _to_gray(warped[y:y + rh, x:x + rw])
        tg = cv2.GaussianBlur(cv2.resize(tg, size, interpolation=cv2.INTER_AREA), (3, 3), 0)
        mg = cv2.GaussianBlur(cv2.resize(mg, size, interpolation=cv2.INTER_AREA), (3, 3), 0)
        vm = cv2.resize(valid[y:y + rh, x:x + rw], size, interpolation=cv2.INTER_NEAREST) > 0
        vm = cv2.erode(vm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if shrink_frac > 0:
            dist = cv2.distanceTransform(vm.astype(np.uint8), cv2.DIST_L2, 3)
            vm = dist > max(3.0, shrink_frac * float(dist.max()) * 2.0)
        if target_mask is not None and target_mask.shape[:2] == (th, tw):
            board = cv2.resize(target_mask[y:y + rh, x:x + rw].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
            if int(np.count_nonzero(vm & board)) >= max(1500, int(0.3 * np.count_nonzero(vm))):
                vm = vm & board
        if int(np.count_nonzero(vm)) < 1500:
            return
        diff = cv2.GaussianBlur(cv2.absdiff(tg, mg), (0, 0), 2.0)
        limit = float(np.percentile(diff[vm], 75))
        ecc_mask = (vm & (diff <= limit)).astype(np.uint8) * 255
        if int(np.count_nonzero(ecc_mask)) < 1200:
            return
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            cc, warp = cv2.findTransformECC(tg.astype(np.float32), mg.astype(np.float32), warp, cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-5), ecc_mask, 5)
        except cv2.error:
            return
        if not np.isfinite(cc) or cc < 0.3:
            return
        aligned = cv2.warpAffine(mg, warp, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        sel = ecc_mask > 0
        err_before = float(np.mean(cv2.absdiff(tg, mg)[sel]))
        err_after = float(np.mean(cv2.absdiff(tg, aligned)[sel]))
        if err_after > 0.97 * err_before:
            return
        w3 = np.vstack([warp, [0.0, 0.0, 1.0]]).astype(np.float64)
        to_small = np.array([[sx, 0.0, -x * sx], [0.0, sy, -y * sy], [0.0, 0.0, 1.0]])
        w_full = np.linalg.inv(to_small) @ w3 @ to_small
        shift = float(np.linalg.norm(_apply_h(w_full, [[x + rw / 2.0, y + rh / 2.0]])[0] - [x + rw / 2.0, y + rh / 2.0]))
        angle = abs(math.degrees(math.atan2(float(w_full[(1, 0)]), float(w_full[(0, 0)]))))
        limit_shift = self.config.dense_max_shift_px if max_shift_px is None else max_shift_px
        if shift > limit_shift or angle > self.config.dense_max_rotation_deg:
            return
        refined = np.linalg.inv(w_full) @ m
        if not is_valid_similarity(refined):
            return
        return refined

    def _kf_board_mask(self, keyframe: 'CapturedKeyframe') -> 'tuple[np.ndarray | None, np.ndarray | None]':
        '''(彩色关键帧图, 板面掩膜)，板面掩膜按关键帧缓存。'''

        image = cv2.imdecode(np.frombuffer(keyframe.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return (None, None)
        if not self.config.pair_board_mask:
            return image, None
        key = keyframe.index, len(keyframe.jpeg)
        if key not in self._board_masks:
            self._board_masks[key] = _board_plane_mask(image)
        return image, self._board_masks[key]

    def _refine_anchor_dense(self, current: 'np.ndarray', current_board: 'np.ndarray | None', keyframe: 'CapturedKeyframe', h3: 'np.ndarray') -> 'np.ndarray | None':
        '''拍摄时新照片 -> 一张旧关键帧的稠密对位（板面优先）。

        先在共同区内缩后的板面像素上做带掩膜相关（只在当前位置附近搜索，不做跨周期跳变），
        再用板面像素做 ECC 精修。板面不够（非绿色板/整幅是大元件）时退回原来的整块 ECC。
        '''

        target, board_t = self._kf_board_mask(keyframe)
        if target is None:
            return
        cfg = self.config
        start = as_homography(h3)
        if current_board is not None and board_t is not None:
            gi = _to_gray(current)
            gj = _to_gray(target)
            got = self._core_pair_shift_board(self._core_prep(gi), self._core_prep(gj), start, current_board, board_t, float(min(keyframe.shape)), wide=False)
            if got is not None and got[2] >= float(cfg.pair_min_score):
                dx, dy = got[0], got[1]
                if math.hypot(dx, dy) <= float(cfg.dense_max_shift_px):
                    shifted = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]]) @ start
                    refined = self._refine_pair_dense(current, keyframe, shifted, target=target, shrink_frac=float(cfg.pair_shrink_frac), max_shift_px=4.0, target_mask=board_t)
                    if refined is not None:
                        return refined
                    if not got[3]:
                        return shifted
        return self._refine_pair_dense(current, keyframe, start, target=target)

    @staticmethod
    def _overlap_grid(h_new_to_old: 'np.ndarray', new_size: 'tuple[int, int]', old_shape: 'tuple[int, int]', inset: 'float'=0.06) -> 'tuple[np.ndarray, np.ndarray] | None':
        '''在两图重叠区里铺一张规则点阵，把稠密对位结果变成对应点约束。

        inset：点阵离重叠区边缘的距离（占重叠区宽/高的比例）。
        '''

        nw, nh = new_size
        oh, ow = old_shape
        inv = np.linalg.inv(as_homography(h_new_to_old))
        old_in_new = _apply_h(inv, np.float64([[0, 0], [ow, 0], [ow, oh], [0, oh]]))
        x0 = max(0.0, float(old_in_new[:, 0].min()))
        y0 = max(0.0, float(old_in_new[:, 1].min()))
        x1 = min(float(nw), float(old_in_new[:, 0].max()))
        y1 = min(float(nh), float(old_in_new[:, 1].max()))
        if x1 - x0 < 30 or y1 - y0 < 30:
            return
        mx, my = inset * (x1 - x0), inset * (y1 - y0)
        gx, gy = np.meshgrid(np.linspace(x0 + mx, x1 - mx, 7), np.linspace(y0 + my, y1 - my, 6))
        pts_new = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=1)
        pts_old = _apply_h(as_homography(h_new_to_old), pts_new)
        inside = (pts_old[:, 0] >= 2) & (pts_old[:, 0] <= ow - 2) & (pts_old[:, 1] >= 2) & (pts_old[:, 1] <= oh - 2)
        if int(np.count_nonzero(inside)) < 6:
            return
        return pts_new[inside], pts_old[inside]

    @staticmethod
    def _core_prep(gray: 'np.ndarray') -> 'tuple[np.ndarray, float]':
        '''核心区相关用的预处理：缩小到 ≤900px 并高通（去掉照明的大范围明暗变化，
        让相关由走线/丝印/焊盘的边缘决定）。每张照片只算一次。'''

        h, w = gray.shape[:2]
        s = min(1.0, 900.0 / float(max(w, h)))
        size = max(16, int(round(w * s))), max(16, int(round(h * s)))
        small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        return small - cv2.GaussianBlur(small, (0, 0), 6.0), s

    def _core_pair_shift(self, prep_i: 'tuple[np.ndarray, float]', prep_j: 'tuple[np.ndarray, float]', h_ij: 'np.ndarray') -> 'tuple[float, float, float, bool] | None':
        '''在“向中心缩小一圈”的共同区里做整块相关。

        返回 (dx, dy, 相关分数, 是否有重复图案)；dx, dy 为 j 图像素，
        平移(dx,dy)·h_ij 之后核心区对得最齐。共同区四边各内缩 pair_shrink_frac，
        边缘（镜头畸变最大、红区边界误差最大的部分）不参与。
        搜索只在当前位姿附近 ±pair_search_px：位姿已由拍摄时的连续跟踪确定了
        “是哪一针”，这里只做亚像素级的精确对位；窗口内若仍有几乎一样高的峰
        （细间距排针），取离当前位姿最近的那个。
        '''

        cfg = self.config
        small_i, s_i = prep_i
        small_j, s = prep_j
        m = np.diag([s, s, 1.0]) @ as_homography(h_ij) @ np.diag([1.0 / s_i, 1.0 / s_i, 1.0])
        size_i = small_i.shape[1], small_i.shape[0]
        size_j = small_j.shape[1], small_j.shape[0]
        corners = _apply_h(m, np.float64([[0, 0], [size_i[0], 0], [size_i[0], size_i[1]], [0, size_i[1]]]))
        xs = np.sort(corners[:, 0])
        ys = np.sort(corners[:, 1])
        x0, x1 = max(0.0, float(xs[1])), min(float(size_j[0]), float(xs[2]))
        y0, y1 = max(0.0, float(ys[1])), min(float(size_j[1]), float(ys[2]))
        if x1 - x0 < 24 or y1 - y0 < 24:
            return
        inset = float(cfg.pair_shrink_frac) * min(x1 - x0, y1 - y0)
        cx0, cx1 = int(math.ceil(x0 + inset)), int(math.floor(x1 - inset))
        cy0, cy1 = int(math.ceil(y0 + inset)), int(math.floor(y1 - inset))
        if cx1 - cx0 < 20 or cy1 - cy0 < 20:
            return
        warped = cv2.warpAffine(small_i, m[:2, :], size_j, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        template = warped[cy0:cy1, cx0:cx1]
        if float(template.std()) < 1.5:
            return
        r = max(4, int(round(float(cfg.pair_search_px) * s)))
        padded = cv2.copyMakeBorder(small_j, r, r, r, r, cv2.BORDER_REFLECT_101)
        search = padded[cy0:cy1 + 2 * r, cx0:cx1 + 2 * r]
        res = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        py, px = np.unravel_index(int(np.argmax(res)), res.shape)
        peak = float(res[py, px])
        if peak <= 0:
            return
        local_max = (res >= cv2.dilate(res, np.ones((5, 5), np.uint8)) - 1e-6) & (res >= float(cfg.dense_ambiguous_ratio) * peak)
        cand = np.argwhere(local_max)
        ambiguous = any((abs(int(c[0]) - py) > 2 or abs(int(c[1]) - px) > 2 for c in cand))
        if ambiguous:
            best_d = None
            for c in cand:
                if float(res[int(c[0]), int(c[1])]) < 0.96 * peak:
                    continue
                d = math.hypot(float(c[1]) - r, float(c[0]) - r)
                if best_d is None or d < best_d:
                    best_d, py, px = d, int(c[0]), int(c[1])
            peak = float(res[py, px])
        fx, fy = float(px), float(py)
        if 0 < px < res.shape[1] - 1:
            c2, b, a = float(res[py, px + 1]), float(res[py, px]), float(res[py, px - 1])
            den = a - 2 * b + c2
            if den < -1e-6:
                fx += float(np.clip(0.5 * (a - c2) / den, -0.5, 0.5))
        if 0 < py < res.shape[0] - 1:
            c2, b, a = float(res[py + 1, px]), float(res[py, px]), float(res[py - 1, px])
            den = a - 2 * b + c2
            if den < -1e-6:
                fy += float(np.clip(0.5 * (a - c2) / den, -0.5, 0.5))
        return (fx - r) / s, (fy - r) / s, peak, bool(ambiguous)

    def _core_pair_shift_board(self, prep_i: 'tuple[np.ndarray, float]', prep_j: 'tuple[np.ndarray, float]', h_ij: 'np.ndarray', board_i: 'np.ndarray', board_j: 'np.ndarray', full_min_side: 'float', wide: 'bool'=True) -> 'tuple[float, float, float, bool, bool] | None':
        '''板面优先的核心区对位。返回 (dx, dy, 分数, 是否有重复图案, 是否纠正了周期错位)。

        与 _core_pair_shift 相同的约定（dx, dy 为 j 图像素），区别：
        * 只用两张照片都是板面的像素（_board_plane_mask），针阵/端子/电容/芯片本体不参与；
        * 带掩膜归一化互相关，每个平移只在真实重叠的像素上归一化；
        * 先在 1/2 左右的分辨率上宽搜索 ±pair_wide_search_frac×短边：若最高峰在
          常规窗口（±pair_search_px）之外，且唯一、比窗口内最好的峰高出 pair_jump_margin，
          说明拍摄时位置锁错了一个周期，采用远处的峰；否则仍取窗口内的峰。
        * 再在原分辨率上 ±几像素精修到亚像素。
        板面像素不够时返回 None，由调用方退回原来的整块相关。
        '''

        cfg = self.config
        small_i, s_i = prep_i
        small_j, s = prep_j
        hj, wj = small_j.shape[:2]
        base = np.diag([s, s, 1.0]) @ as_homography(h_ij) @ np.diag([1.0 / s_i, 1.0 / s_i, 1.0])
        bi = cv2.resize(board_i.astype(np.uint8), (small_i.shape[1], small_i.shape[0]), interpolation=cv2.INTER_NEAREST)
        bj = cv2.resize(board_j.astype(np.uint8), (wj, hj), interpolation=cv2.INTER_NEAREST) > 0
        ones_i = np.full(small_i.shape[:2], 255, dtype=np.uint8)
        def _moving(m: 'np.ndarray') -> 'tuple[np.ndarray, np.ndarray] | None':
            warped = cv2.warpAffine(small_i, m[:2, :], (wj, hj), flags=cv2.INTER_LINEAR, borderValue=0)
            valid = cv2.warpAffine(ones_i, m[:2, :], (wj, hj), flags=cv2.INTER_NEAREST, borderValue=0)
            valid = cv2.erode(valid, np.ones((3, 3), np.uint8)) > 0
            ys, xs = np.where(valid)
            if xs.size == 0:
                return
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            if x1 - x0 < 24 or y1 - y0 < 24:
                return
            inset = float(cfg.pair_shrink_frac) * min(x1 - x0, y1 - y0)
            core = np.zeros_like(valid)
            core[int(math.ceil(y0 + inset)):int(math.floor(y1 - inset)) + 1, int(math.ceil(x0 + inset)):int(math.floor(x1 - inset)) + 1] = True
            core &= valid
            board = cv2.warpAffine(bi, m[:2, :], (wj, hj), flags=cv2.INTER_NEAREST, borderValue=0) > 0
            if int(np.count_nonzero(core)) < 600:
                return
            mm = core & board
            if int(np.count_nonzero(mm)) < max(400, int(0.15 * np.count_nonzero(core))):
                return
            return warped, mm

        def _search(m: 'np.ndarray', scale: 'float', radius: 'int'):
            got = _moving(m)
            if got is None:
                return
            warped, mm = got
            if scale < 1.0:
                size = max(16, int(round(wj * scale))), max(16, int(round(hj * scale)))
                fixed = cv2.resize(small_j, size, interpolation=cv2.INTER_AREA)
                moving = cv2.resize(warped, size, interpolation=cv2.INTER_AREA)
                mf = cv2.resize(bj.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
                mm = cv2.resize(mm.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
            else:
                fixed, moving, mf = small_j, warped, bj
            ys, xs = np.where(mm)
            if xs.size < 200:
                return
            y0, y1 = max(0, int(ys.min()) - radius), min(fixed.shape[0], int(ys.max()) + radius + 1)
            x0, x1 = max(0, int(xs.min()) - radius), min(fixed.shape[1], int(xs.max()) + radius + 1)
            ncc, valid = _masked_ncc(fixed[y0:y1, x0:x1], mf[y0:y1, x0:x1], moving[y0:y1, x0:x1], mm[y0:y1, x0:x1], radius)
            return ncc, valid

        coarse = min(1.0, 360.0 / float(max(wj, hj)))
        k = s * coarse
        r_near = max(2.0, float(cfg.pair_search_px) * k)
        if wide:
            r_wide = max(4, int(round(float(cfg.pair_wide_search_frac) * full_min_side * k)))
        else:
            r_wide = int(math.ceil(r_near)) + 2
        got = _search(base, coarse, r_wide)
        if got is None:
            return
        res, valid = got
        if not np.any(valid):
            return
        oy, ox = np.mgrid[-r_wide:r_wide + 1, -r_wide:r_wide + 1]
        dist = np.hypot(ox, oy)
        py, px = np.unravel_index(int(np.argmax(res)), res.shape)
        peak = float(res[py, px])
        if peak < float(cfg.pair_min_score):
            return
        near = (dist <= r_near) & valid
        if not np.any(near):
            return
        near_res = np.where(near, res, -1.0)
        ny, nx = np.unravel_index(int(np.argmax(near_res)), res.shape)
        local_max = (res >= cv2.dilate(res.astype(np.float32), np.ones((5, 5), np.uint8)) - 1e-6) & valid
        ambiguous = False
        jump = False
        if near[py, px]:
            cand = np.argwhere(local_max & (res >= 0.96 * peak))
            far = [c for c in cand if abs(int(c[0]) - py) > 2 if abs(int(c[1]) - px) > 2]
            if far:
                ambiguous = True
                best = min((c for c in cand if near[int(c[0]), int(c[1])]), key=(lambda c: dist[int(c[0]), int(c[1])]))
                py, px = int(best[0]), int(best[1])
        else:
            rivals = np.argwhere(local_max & (res >= float(cfg.dense_ambiguous_ratio) * peak))
            rivals = [c for c in rivals if abs(int(c[0]) - py) > 3 if abs(int(c[1]) - px) > 3]
            if wide and not rivals and peak >= float(res[ny, nx]) + float(cfg.pair_jump_margin):
                jump = True
            else:
                py, px = ny, nx
                ambiguous = True
        d_coarse = np.array([px - r_wide, py - r_wide], dtype=np.float64)
        d_small = d_coarse / coarse
        t = np.array([[1.0, 0.0, d_small[0]], [0.0, 1.0, d_small[1]], [0.0, 0.0, 1.0]])
        r_fine = int(math.ceil(1.0 / coarse)) + 2
        got = _search(t @ base, 1.0, r_fine)
        if got is None:
            return
        res_f, valid_f = got
        fy, fx = np.unravel_index(int(np.argmax(res_f)), res_f.shape)
        score = float(res_f[fy, fx])
        sub = [float(fx), float(fy)]
        for axis, (a, b, c2) in ((res_f[fy, fx - 1], res_f[fy, fx], res_f[fy, fx + 1]) if 0 < fx < res_f.shape[1] - 1 else (0, 0, 0))((fy, (res_f[fy - 1, fx], res_f[fy, fx], res_f[fy + 1, fx]) if 0 < fy < res_f.shape[0] - 1 else (0, 0, 0))):
            den = float(a) - 2.0 * float(b) + float(c2)
            if den < -1e-6:
                sub[axis] += float(np.clip(0.5 * (float(a) - float(c2)) / den, -0.5, 0.5))
        d_total = d_small + np.array([sub[0] - r_fine, sub[1] - r_fine])
        return float(d_total[0] / s), float(d_total[1] / s), score, ambiguous, jump

    def _add_core_pair_edges(self) -> 'int':
        '''完成建图前：所有相交照片对在缩小一圈的共同区里重新稠密对位。

        拍摄时每张新照片只和最多两张旧照片做过稠密对位；换行后的上下邻居、
        斜对角邻居往往只有特征点约束甚至没有约束——这正是多行拼接接缝错位的来源。
        这里把每一对都补上一条“核心区”约束（相关定平移 + ECC 精修旋转），
        取代同一对在拍摄时用整个重叠区（含边缘）得到的稠密约束。
        '''

        cfg = self.config
        n = len(self.keyframes)
        self.core_jumps = 0
        if not cfg.pair_dense_finish or n < 2:
            return 0
        areas = [abs(float(cv2.contourArea(np.asarray(kf.coverage, dtype=np.float32).reshape(-1, 1, 2)))) for kf in self.keyframes]
        scored = []
        for i in range(n):
            for j in range(i + 1, n):
                area = _intersection_area(self.keyframes[i].coverage, self.keyframes[j].coverage)
                if area > float(cfg.pair_min_overlap_frac) * max(1.0, min(areas[i], areas[j])):
                    scored.append((area, i, j))
        scored.sort(key=(lambda item: -item[0]))
        pairs = sorted(((i, j) for _a, i, j in scored[:max(1, int(cfg.pair_max_pairs))]))
        grays = {}
        preps = {}
        boards = {}
        def _gray(k: 'int') -> 'np.ndarray | None':
            if k not in grays:
                image = cv2.imdecode(np.frombuffer(self.keyframes[k].jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    return
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                grays[k] = gray
                preps[k] = self._core_prep(gray)
                boards[k] = _board_plane_mask(image) if cfg.pair_board_mask else None
            return grays[k]

        last_use = {}
        for idx, (i, j) in enumerate(pairs):
            last_use[i] = idx
            last_use[j] = idx
        new_edges = []
        for idx, (i, j) in enumerate(pairs):
            for k in [k for k in grays if last_use.get(k, -1) < idx]:
                grays.pop(k, None)
                preps.pop(k, None)
                boards.pop(k, None)
            kf_i, kf_j = self.keyframes[i], self.keyframes[j]
            gi, gj = _gray(i), _gray(j)
            if gi is None or gj is None:
                continue
            h_ij = np.linalg.inv(as_homography(kf_j.pose)) @ as_homography(kf_i.pose)
            chk = None
            jump = False
            board_i, board_j = boards.get(i), boards.get(j)
            if board_i is not None and board_j is not None:
                try:
                    got = self._core_pair_shift_board(preps[i], preps[j], h_ij, board_i, board_j, float(min(kf_j.shape)))
                except (cv2.error, np.linalg.LinAlgError, ValueError):
                    got = None
                if got is not None:
                    chk = got[:4]
                    jump = got[4]
            if chk is None:
                board_i = board_j = None
                try:
                    chk = self._core_pair_shift(preps[i], preps[j], h_ij)
                except (cv2.error, np.linalg.LinAlgError):
                    chk = None
            if chk is None:
                continue
            dx, dy, score, ambiguous = chk
            if score < cfg.pair_min_score:
                continue
            if ambiguous and math.hypot(dx, dy) > 0.35 * float(cfg.pair_search_px):
                continue
            shifted = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]]) @ h_ij
            try:
                refined = self._refine_pair_dense(gi, kf_j, shifted, target=gj, shrink_frac=cfg.pair_shrink_frac, max_shift_px=4.0, target_mask=board_j)
            except (cv2.error, np.linalg.LinAlgError):
                refined = None
            final = refined if refined is not None else shifted
            wi, hi = gi.shape[1], gi.shape[0]
            limit = math.hypot(dx, dy) + 6.0 if jump else 1.25 * float(cfg.pair_search_px)
            if self._pose_center_shift(final, h_ij, wi, hi) > limit:
                continue
            grid = self._overlap_grid(final, (wi, hi), kf_j.shape, inset=cfg.pair_shrink_frac)
            if grid is None:
                continue
            sure = score >= cfg.dense_strong_score and not ambiguous
            if jump:
                self.core_jumps += 1
            new_edges.append(_PoseEdge(i, j, grid[0], grid[1], 2.0 if sure else 1.0, True, 'core'))
            continue
        if new_edges:
            covered = {(e.i, e.j) for e in new_edges}
            if not (e.kind == 'capture' and (min(e.i, e.j), max(e.i, e.j)) in covered):
                pass
            self._edges = [e for e in self._edges] + new_edges
        return len(new_edges)

    def _add_anchor_pair_edges(self, progress: 'ProgressCb | None'=None) -> 'tuple[int, int]':
        '''稠密对位没成功的相交照片对：用元件四边形 + 丝印文字补一条低权重约束。

        返回 (加入的约束数, 读过文字的照片数)。四边形/文字被画面边缘切断的不用；
        芯片上的字（在本体四边形里）比板面高、有视差，不当锚点，只记到四边形的 text 上
        帮助区分同尺寸的芯片。
        '''

        cfg = self.config
        n = len(self.keyframes)
        if not cfg.anchor_edges or n < 2:
            return (0, 0)
        areas = [abs(float(cv2.contourArea(np.asarray(kf.coverage, dtype=np.float32).reshape(-1, 1, 2)))) for kf in self.keyframes]
        dense_pairs = {(min(e.i, e.j), max(e.i, e.j)) for e in self._edges if e.kind in ('core', 'capture')}
        todo = []
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in dense_pairs:
                    continue
                area = _intersection_area(self.keyframes[i].coverage, self.keyframes[j].coverage)
                if area > float(cfg.pair_min_overlap_frac) * max(1.0, min(areas[i], areas[j])):
                    todo.append((i, j))
        if not todo:
            return (0, 0)
        needed = sorted({k for pair in todo for k in pair})
        images = {}
        quads = {}
        for k in needed:
            image = cv2.imdecode(np.frombuffer(self.keyframes[k].jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                images[k] = image
                try:
                    quads[k] = detect_quads(image)
                except (cv2.error, ValueError):
                    quads[k] = []
                    continue
        texts = {}
        if cfg.ocr_edges:
            texts = self._anchor_texts(images, quads, progress)
        added = 0
        for i, j in todo:
            if i not in images or j not in images:
                continue
            h_ij = np.linalg.inv(as_homography(self.keyframes[j].pose)) @ as_homography(self.keyframes[i].pose)
            src = []
            dst = []
            anchors = 0
            refined, qpairs = refine_with_quads(quads.get(i, []), quads.get(j, []), h_ij, prior_tol=float(cfg.anchor_prior_px), max_shift=float(cfg.anchor_prior_px), max_rot_deg=3.0, max_scale=0.05)
            if refined is not None:
                if qpairs:
                    ps, pd = quad_points([(quads[i][a], quads[j][b]) for a, b in qpairs], refined)
                    src.extend(ps)
                    dst.extend(pd)
                    anchors += len(qpairs)
            ts, td = _text_anchor_points(texts.get(i, []), texts.get(j, []), h_ij, images[i].shape, images[j].shape, float(cfg.anchor_prior_px))
            if ts.shape[0]:
                src.extend(ts)
                dst.extend(td)
                anchors += ts.shape[0] // 5
            if anchors == 0:
                continue
            pts_i = np.float32(src).reshape(-1, 2)
            pts_j = np.float32(dst).reshape(-1, 2)
            fit, _mask = cv2.estimateAffinePartial2D(pts_i, pts_j, method=cv2.LMEDS)
            if fit is None:
                continue
            res = np.linalg.norm(pts_i @ fit[:, :2].T + fit[:, 2] - pts_j, axis=1)
            if float(np.sqrt(np.mean(res ** 2))) > 3.0:
                continue
            prior_err = np.linalg.norm(pts_i @ h_ij[:2, :2].T + h_ij[:2, 2] - pts_j, axis=1)
            if float(np.median(prior_err)) > float(cfg.anchor_prior_px):
                continue
            self._edges.append(_PoseEdge(i, j, pts_i.astype(np.float64), pts_j.astype(np.float64), float(cfg.anchor_weight), False, 'anchor'))
            added += 1
            continue
        return added, len(texts)

    def _anchor_texts(self, images: 'dict[int, np.ndarray]', quads: 'dict[int, list[Quad]]', progress: 'ProgressCb | None') -> 'dict[int, list]':
        '''丝印文字（文字识别模型可用时）。超出时间预算就停，已读到的照片照常用。'''

        try:
            from pcb_ar.core.recognition import SilkscreenOcr
            ocr = SilkscreenOcr(vertical=False, tile=max((max(im.shape[:2]) for im in images.values())), overlap=0)
        except Exception:
            return {}
        out = {}
        started = time.perf_counter()
        keys = sorted(images)
        for n, k in enumerate(keys):
            if time.perf_counter() - started > float(self.config.ocr_budget_s):
                return out
            if progress:
                progress(0, 5, f'丝印文字锚点 {n + 1}/{len(keys)}…')
            try:
                found = ocr.read(images[k])
            except Exception:
                continue
            if ocr.mirror is None:
                if sum((len(_norm_text(t.text)) for t in found)) >= 12:
                    ocr.mirror = ocr.mirrored
            board_text = []
            for t in found:
                cx, cy = t.bbox.center
                body = next((q for q in quads.get(k, []) if cv2.pointPolygonTest(q.corners.astype(np.float32).reshape(-1, 1, 2), (float(cx), float(cy)), False) >= 0), None)
                if body is not None:
                    if not body.text:
                        body.text = _norm_text(t.text)
                    continue
                board_text.append(t)
            out[k] = board_text
            continue
        return out

    def _blend_keyframe_legacy(self, keyframe: 'CapturedKeyframe', image: 'np.ndarray') -> 'None':
        if self._canvas is None or self._coverage_mask is None:
            raise AssertionError
        transform = self._world_to_overview() @ as_homography(keyframe.pose)
        h, w = image.shape[:2]
        warped = cv2.warpAffine(image, transform[:2, :], (self._canvas.shape[1], self._canvas.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        valid_src = np.full(image.shape[:2], 255, dtype=np.uint8)
        valid_src[:2, :] = 0
        valid_src[-2:, :] = 0
        valid_src[:, :2] = 0
        valid_src[:, -2:] = 0
        mask = cv2.warpAffine(valid_src, transform[:2, :], (self._canvas.shape[1], self._canvas.shape[0]), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if not np.any(mask):
            return
        existing = self._coverage_mask > 0
        new_area = (mask > 0) & ~existing
        overlap = (mask > 0) & existing
        if self.config.exposure_compensate and int(np.count_nonzero(overlap)) > 300:
            old_pixels = self._canvas[overlap].astype(np.float32)
            new_pixels = warped[overlap].astype(np.float32)
            old_mean = old_pixels.mean(axis=0)
            new_mean = new_pixels.mean(axis=0)
            gain = np.clip(old_mean / np.maximum(new_mean, 1.0), 0.75, 1.35)
            warped = np.clip(warped.astype(np.float32) * gain.reshape(1, 1, 3), 0, 255).astype(np.uint8)
        write = new_area.copy()
        if np.any(overlap):
            ys, xs = np.where(overlap)
            span_x = int(xs.max() - xs.min()) + 1
            span_y = int(ys.max() - ys.min()) + 1
            old_mask = existing
            oy, ox = np.where(old_mask)
            old_cx = float(ox.mean()) if len(ox) else 0.0
            old_cy = float(oy.mean()) if len(oy) else 0.0
            new_cx = float(np.where(mask)[1].mean())
            new_cy = float(np.where(mask)[0].mean())
            if span_x >= span_y:
                seam = (float(xs.min()) + float(xs.max())) / 2.0
                if new_cx >= old_cx:
                    write |= overlap & (np.arange(self._canvas.shape[1])[None, :] >= seam + 2)
                else:
                    write |= overlap & (np.arange(self._canvas.shape[1])[None, :] <= seam - 2)
            else:
                seam = (float(ys.min()) + float(ys.max())) / 2.0
                if new_cy >= old_cy:
                    write |= overlap & (np.arange(self._canvas.shape[0])[:, None] >= seam + 2)
                else:
                    write |= overlap & (np.arange(self._canvas.shape[0])[:, None] <= seam - 2)
        if np.any(write):
            blended = self._canvas.copy()
            blended[write] = warped[write]
            self._canvas = blended
        self._coverage_distance = None
        self._coverage_mask = cv2.bitwise_or(self._coverage_mask, mask)
        self._overview_version += 1

    def _refine_keyframe_to_canvas(self, keyframe: 'CapturedKeyframe', image: 'np.ndarray') -> 'None':
        '''用重叠区的板边/走线边缘做 ECC 局部校正，减小接缝错位。

        ECC 只作用在已有总览和新关键帧的重叠区；背景（黑边）不进入掩膜。
        '''

        if not self.config.seam_refine or self._canvas is None or self._coverage_mask is None:
            return
        S = self._world_to_overview()
        B = S @ as_homography(keyframe.pose)
        warped = cv2.warpAffine(image, B[:2, :], (self._canvas.shape[1], self._canvas.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        h, w = image.shape[:2]
        valid_src = np.full((h, w), 255, dtype=np.uint8)
        valid_src[:2, :] = 0
        valid_src[-2:, :] = 0
        valid_src[:, :2] = 0
        valid_src[:, -2:] = 0
        if valid_src.shape != (h, w):
            valid_src = foreground_mask(image)
        mask = cv2.warpAffine(valid_src, B[:2, :], (self._canvas.shape[1], self._canvas.shape[0]), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        overlap = ((mask > 0) & (self._coverage_mask > 0)).astype(np.uint8)
        if int(np.count_nonzero(overlap)) < self.config.seam_min_overlap_px:
            return
        x, y, rw, rh = cv2.boundingRect(overlap)
        pad = 8
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(self._canvas.shape[1], x + rw + pad)
        y1 = min(self._canvas.shape[0], y + rh + pad)
        if x1 - x0 < 24 or y1 - y0 < 24:
            return
        template = self._canvas[y0:y1, x0:x1]
        moving = warped[y0:y1, x0:x1]
        mask_roi = overlap[y0:y1, x0:x1]
        tg = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        mg = cv2.cvtColor(moving, cv2.COLOR_BGR2GRAY)
        te = cv2.Canny(tg, 35, 110)
        me = cv2.Canny(mg, 35, 110)
        te = cv2.dilate(te, np.ones((3, 3), np.uint8), iterations=1)
        me = cv2.dilate(me, np.ones((3, 3), np.uint8), iterations=1)
        warp = np.eye(2, 3, dtype=np.float32)
        criteria = cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 0.0001
        try:
            cc, warp = cv2.findTransformECC(te.astype(np.float32), me.astype(np.float32), warp, cv2.MOTION_EUCLIDEAN, criteria, mask_roi, 5)
        except cv2.error:
            pass
        else:
            if not np.isfinite(cc) or cc < self.config.seam_min_cc:
                return
            dx, dy = float(warp[(0, 2)]), float(warp[(1, 2)])
            shift = math.hypot(dx, dy)
            angle = abs(math.degrees(math.atan2(float(warp[(1, 0)]), float(warp[(0, 0)]))))
            if shift > self.config.seam_max_shift_px or angle > self.config.seam_max_rotation_deg:
                return
            if shift < 0.05 and angle < 0.02:
                keyframe.seam_cc = float(cc)
                return
            o = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], dtype=np.float64)
            o_inv = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], dtype=np.float64)
            correction = o @ as_homography(warp) @ o_inv
            S_inv = np.linalg.inv(S)
            pose_new = S_inv @ correction @ S @ as_homography(keyframe.pose)
            if not is_valid_similarity(pose_new):
                return
            keyframe.pose = pose_new
            kh, kw = keyframe.shape
            corners = np.float32([[0, 0], [kw, 0], [kw, kh], [0, kh]]).reshape(-1, 1, 2)
            keyframe.coverage = cv2.transform(corners, pose_new[:2, :]).reshape(-1, 2)
            keyframe.seam_applied = True
            keyframe.seam_cc = float(cc)
            keyframe.seam_shift_px = shift
            keyframe.seam_rotation_deg = angle

    def _rebuild_overview(self, scale: 'float') -> 'None':
        bounds = self._bounds_with_margin(scale)
        if bounds is None:
            raise SparseCaptureError('没有可用的关键帧覆盖范围')
        size = self._canvas_size(bounds, scale)
        self._allocate_canvas((bounds[0], bounds[1]), scale, size)
        for keyframe in self.keyframes:
            image = cv2.imdecode(np.frombuffer(keyframe.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise SparseCaptureError('增量总览解码关键帧失败')
            if not self.config.freeze_poses:
                self._refine_keyframe_to_canvas(keyframe, image)
            self._blend_keyframe(keyframe, image)
        self._deferred_pending = False
        self._canvas_rendered = True
        self._overview_version += 1

    def _merge_coverage_only(self, keyframe: 'CapturedKeyframe') -> 'None':
        '''延迟渲染模式：只更新板级 coverage mask，不合并图像像素。

        拍照阶段不做 warp/混合/曝光/距离变换，因此耗时不随已拍张数增长。
        完成建图时再统一渲染所有照片。
        '''

        bounds0 = self._world_bounds()
        if bounds0 is None:
            return
        span_x = bounds0[2] - bounds0[0]
        span_y = bounds0[3] - bounds0[1]
        scale = self._fit_overview_scale(span_x, span_y)
        if self._coverage_mask is None or self._canvas is None:
            bounds = self._bounds_with_margin(scale)
            if bounds is None:
                return
            self._allocate_canvas((bounds[0], bounds[1]), scale, self._canvas_size(bounds, scale), with_image=False)
        else:
            mask_h, mask_w = self._coverage_mask.shape[:2]
            old_origin = self._canvas_origin.copy()
            old_max_x = old_origin[0] + mask_w / self._canvas_scale
            old_max_y = old_origin[1] + mask_h / self._canvas_scale
            if scale < self._canvas_scale * 0.999:
                self._rescale_coverage(scale)
            else:
                margin = self.config.overview_margin_px / max(self._canvas_scale, 1e-6)
                new_origin = min(old_origin[0], bounds0[0] - margin), min(old_origin[1], bounds0[1] - margin)
                new_max = max(old_max_x, bounds0[2] + margin), max(old_max_y, bounds0[3] + margin)
                new_size = self._canvas_size((new_origin[0], new_origin[1], new_max[0], new_max[1]), self._canvas_scale)
                if new_size[0] != mask_w or new_size[1] != mask_h or new_origin[0] < self._canvas_origin[0] - 1e-6 or new_origin[1] < self._canvas_origin[1] - 1e-6:
                    self._expand_canvas(new_origin, new_size)
        self._stamp_coverage(keyframe)
        self._deferred_pending = True
        self._canvas_rendered = False
        self._overview_version += 1

    def _stamp_coverage(self, keyframe: 'CapturedKeyframe') -> 'None':
        '''把一张关键帧的覆盖四边形（四周内缩 2px）填进板级 mask。

        直接填充凸四边形，不再对整张总览做 warpAffine；缩放重建时即使
        要把所有关键帧重新盖一遍也几乎不耗时。
        '''

        if self._coverage_mask is None:
            return
        transform = self._world_to_overview() @ as_homography(keyframe.pose)
        h, w = keyframe.shape
        corners = np.float64([[2, 2], [w - 2, 2], [w - 2, h - 2], [2, h - 2]])
        pts = np.round(_apply_h(transform, corners)).astype(np.int32)
        cv2.fillConvexPoly(self._coverage_mask, pts, 255)

    def _rescale_coverage(self, scale: 'float') -> 'None':
        bounds = self._bounds_with_margin(scale)
        if bounds is None:
            return
        self._allocate_canvas((bounds[0], bounds[1]), scale, self._canvas_size(bounds, scale), with_image=False)
        for kf in self.keyframes:
            self._stamp_coverage(kf)

    def _merge_keyframe(self, keyframe: 'CapturedKeyframe', image: 'np.ndarray') -> 'None':
        '''把新关键帧立即并入已有低分辨率总览，并扩展覆盖并集。'''

        if self.config.defer_image_render:
            self._merge_coverage_only(keyframe)
            return
        if self._canvas is None:
            bounds0 = self._world_bounds()
            if bounds0 is None:
                return
            span_x = bounds0[2] - bounds0[0]
            span_y = bounds0[3] - bounds0[1]
            scale = self._fit_overview_scale(span_x, span_y)
            bounds = self._bounds_with_margin(scale)
            if bounds is None:
                return
            size = self._canvas_size(bounds, scale)
            self._allocate_canvas((bounds[0], bounds[1]), scale, size)
            self._refine_keyframe_to_canvas(keyframe, image)
            self._blend_keyframe(keyframe, image)
            return
        old_origin = self._canvas_origin.copy()
        old_world_max_x = old_origin[0] + self._canvas.shape[1] / self._canvas_scale
        old_world_max_y = old_origin[1] + self._canvas.shape[0] / self._canvas_scale
        bounds = self._world_bounds()
        if bounds is None:
            return
        span_x = max(old_world_max_x, bounds[2]) - min(old_origin[0], bounds[0])
        span_y = max(old_world_max_y, bounds[3]) - min(old_origin[1], bounds[1])
        new_scale = self._fit_overview_scale(span_x, span_y)
        if new_scale < self._canvas_scale * 0.999:
            self._rebuild_overview(new_scale)
            return
        margin = self.config.overview_margin_px / max(self._canvas_scale, 1e-6)
        new_origin = min(old_origin[0], bounds[0] - margin), min(old_origin[1], bounds[1] - margin)
        new_max = max(old_world_max_x, bounds[2] + margin), max(old_world_max_y, bounds[3] + margin)
        new_size = self._canvas_size((new_origin[0], new_origin[1], new_max[0], new_max[1]), self._canvas_scale)
        if new_size[0] != self._canvas.shape[1] or new_size[1] != self._canvas.shape[0] or new_origin[0] < old_origin[0] - 1e-6 or new_origin[1] < old_origin[1] - 1e-6:
            self._expand_canvas(new_origin, new_size)
        self._refine_keyframe_to_canvas(keyframe, image)
        self._blend_keyframe(keyframe, image)

    def _overlap_content_score(self, current_image: 'np.ndarray', keyframe: 'CapturedKeyframe', matrix: 'np.ndarray') -> 'tuple[float, int]':
        '''在重叠区用边缘命中 + 灰度相关核对内容，而不是只看 ORB 内点。

        返回 (0~1 content score, overlap pixels)。文本/焊盘/孔/引脚/走线
        都会贡献边缘；色块由灰度相关补充。
        '''

        target = cv2.imdecode(np.frombuffer(keyframe.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if target is None:
            return (0.0, 0)
        th, tw = target.shape[:2]
        if current_image.shape[:2] != (th, tw):
            current = cv2.resize(current_image, (tw, th), interpolation=cv2.INTER_AREA)
            current_mask = cv2.resize(self._capture_board_mask, (tw, th), interpolation=cv2.INTER_NEAREST) if self._capture_board_mask is not None else foreground_mask(current)
        else:
            current = current_image
            current_mask = self._capture_board_mask if self._capture_board_mask is not None else foreground_mask(current)
        warped = cv2.warpAffine(current, as_homography(matrix)[:2, :], (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        moving_valid = cv2.warpAffine(current_mask, as_homography(matrix)[:2, :], (tw, th), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        target_valid = (keyframe.board_mask if keyframe.board_mask is not None else (np.max(target, axis=2) > 7).astype(np.uint8) * 255) > 0
        overlap = moving_valid & target_valid
        overlap_px = int(np.count_nonzero(overlap))
        if overlap_px < max(400, int(0.02 * tw * th)):
            return 0.0, overlap_px
        mg = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        tg = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
        me = cv2.Canny(mg, 35, 110)
        te = cv2.Canny(tg, 35, 110)
        te = cv2.dilate(te, np.ones((3, 3), np.uint8), iterations=1)
        moving_edges = int(np.count_nonzero(me & overlap.astype(np.uint8) * 255))
        if moving_edges > 50:
            hit = int(np.count_nonzero((me > 0) & (te > 0) & overlap))
            edge_score = min(1.0, hit / float(moving_edges))
        else:
            edge_score = 0.0
        try:
            corr = float(np.corrcoef(mg[overlap].astype(np.float32), tg[overlap].astype(np.float32))[(0, 1)])
        except (ValueError, np.linalg.LinAlgError):
            corr = 0.0
        if not np.isfinite(corr):
            corr = 0.0
        content = 0.7 * edge_score + 0.3 * max(0.0, corr)
        return float(max(0.0, min(1.0, content))), overlap_px

    @staticmethod
    def _transform_delta(a: 'np.ndarray', b: 'np.ndarray') -> 'tuple[float, float, float]':
        ma = np.asarray(a, dtype=np.float64)
        mb = np.asarray(b, dtype=np.float64)
        if ma.shape == (2, 3):
            ma = np.vstack([ma, [0, 0, 1]])
        if mb.shape == (2, 3):
            mb = np.vstack([mb, [0, 0, 1]])
        dt = float(np.linalg.norm(ma[:2, 2] - mb[:2, 2]))
        da = abs(math.degrees(math.atan2(float(ma[(1, 0)]), float(ma[(0, 0)])) - math.atan2(float(mb[(1, 0)]), float(mb[(0, 0)]))))
        da = min(da, 360.0 - da)
        sa = math.sqrt(max(1e-9, abs(float(np.linalg.det(ma[:2, :2])))))
        sb = math.sqrt(max(1e-9, abs(float(np.linalg.det(mb[:2, :2])))))
        ds = abs(sa / max(sb, 1e-9) - 1.0)
        return dt, da, ds

    @staticmethod
    def _pose_center_shift(a: 'np.ndarray', b: 'np.ndarray', width: 'int', height: 'int') -> 'float':
        '''两个“视野像素->世界”位姿在视野中心处的差异，换算回视野像素。'''

        pa = as_homography(a)
        pb = as_homography(b)
        center = np.array([[width / 2.0, height / 2.0]], dtype=np.float64)
        wa = _apply_h(pa, center)[0]
        wb = _apply_h(pb, center)[0]
        return float(np.linalg.norm(wa - wb) / max(_matrix_scale(pa), 1e-9))

    def _fit_pose_to_world(self, src: 'np.ndarray', world: 'np.ndarray', expected_scale: 'float') -> 'np.ndarray | None':
        '''用多张旧关键帧提供的 (新关键帧像素 -> 世界坐标) 对应点联合求位姿。'''

        if len(src) < self.config.min_inliers:
            return
        threshold = float(self.config.ransac_px) * 1.5
        matrix, mask = cv2.estimateAffinePartial2D(np.asarray(src, dtype=np.float32).reshape(-1, 2), np.asarray(world, dtype=np.float32).reshape(-1, 2), method=cv2.RANSAC, ransacReprojThreshold=threshold, maxIters=2000, confidence=0.995, refineIters=10)
        if matrix is None or mask is None:
            return
        inlier_mask = mask.reshape(-1) > 0
        if int(np.count_nonzero(inlier_mask)) < self.config.min_inliers:
            return
        pose = np.eye(3, dtype=np.float64)
        pose[:2, :] = matrix
        if self.config.lock_scale:
            pose = _lock_scale_refit(pose, np.asarray(src, dtype=np.float64).reshape(-1, 2)[inlier_mask], np.asarray(world, dtype=np.float64).reshape(-1, 2)[inlier_mask], expected_scale, self.config.lock_scale_tolerance, threshold)
        if not is_valid_similarity(pose):
            return
        return pose

    def _estimate_keyframe_pose(self, features: 'FeatureSet', preview: 'CapturePreview', frame_width: 'int', frame_height: 'int', elements: 'ElementSet | None'=None, codes: 'CodeSet | None'=None) -> 'tuple[np.ndarray | None, int, int, int, float, int]':
        '''用所有与当前视野重叠的旧关键帧“联合”估计新关键帧位姿。

        旧逻辑只选一张得分最高的关键帧把新位姿接上去，误差逐张累加；
        现在把每张重叠关键帧的 RANSAC 内点都换算到世界坐标，一次性求解
        新关键帧 -> 世界 的变换。换行/回扫时新图同时被左邻和上邻约束，
        相当于拍摄时就做了局部闭环，漂移不再只沿着一条链累加。

        返回 (pose_new->scan_world, matches, inliers, source_keyframe_index,
        content_score, element_inliers)。没有可靠候选时 pose 为 None，由调用方
        回退到预览位姿。
        '''

        none = (None, 0, 0, -1, 0.0, 0)
        if preview.pose is None or features.descriptors.size == 0 or not self.keyframes:
            return none
        corners = np.float64([[0, 0], [frame_width, 0], [frame_width, frame_height], [0, frame_height]])
        view_world = _apply_h(as_homography(preview.pose), corners)
        scored = []
        for kf in self.keyframes[:-1]:
            area = _intersection_area(view_world, kf.coverage)
            if area > 1.0:
                scored.append((area, kf))
        scored.sort(key=(lambda item: -item[0]))
        candidates = [self.keyframes[-1]] + [kf for _area, kf in scored[:4]]
        kf_h, kf_w = features.image.shape[:2]
        scale = max(features.scale, 1e-6)
        preview_kf = as_homography(preview.pose) @ np.diag([1.0 / scale, 1.0 / scale, 1.0])
        tolerance = max(12.0, self.config.capture_pose_tolerance * kf_w)
        cur_small = self._make_small(features)
        anchors = []
        for kf in candidates:
            km = self._match_to_keyframe(features, kf, codes, cur_small=cur_small, prior=np.linalg.inv(as_homography(kf.pose)) @ preview_kf)
            h3, inliers, good_count, src_in, dst_in = km.matrix, km.inliers, km.good, km.src, km.dst
            if h3 is None or src_in is None or dst_in is None:
                continue
            pose = as_homography(kf.pose) @ h3
            if not is_valid_similarity(pose):
                continue
            if self._pose_center_shift(pose, preview_kf, kf_w, kf_h) > tolerance:
                continue
            world = _apply_h(as_homography(kf.pose), dst_in)
            anchors.append((inliers, good_count, kf, h3, pose, src_in, world))
            continue
        if not anchors:
            return none
        anchors.sort(key=(lambda item: -item[0]))
        p_inliers, p_good, p_kf, p_h3, p_pose, _p_src, _p_world = anchors[0]
        best_pose = p_pose
        total_inliers = p_inliers
        src_parts = []
        world_parts = []
        pending = []
        dense_count = 0
        cfg = self.config
        dense_limit = len(anchors) if cfg.capture_dense_all else int(cfg.dense_refine_anchors)
        new_board = _board_plane_mask(features.image) if cfg.pair_board_mask else None
        feature_src = []
        feature_world = []
        for rank, (_a_inl, _a_good, a_kf, a_h3, _a_pose, a_src, a_world) in enumerate(anchors):
            a_pose_h = as_homography(a_kf.pose)
            pts_new = np.asarray(a_src, dtype=np.float64).reshape(-1, 2)
            pts_old = _apply_h(np.linalg.inv(a_pose_h), a_world)
            feature_weight = 1.0
            has_dense = False
            if cfg.dense_refine and rank < dense_limit:
                try:
                    refined = self._refine_anchor_dense(features.image, new_board, a_kf, a_h3)
                    grid = self._overlap_grid(refined, (kf_w, kf_h), a_kf.shape) if refined is not None else None
                except (cv2.error, np.linalg.LinAlgError, ValueError):
                    grid = None
                if grid is not None:
                    g_new, g_old = grid
                    pending.append(_PoseEdge(-1, a_kf.index, g_new, g_old, 2.0, True, 'capture'))
                    g_world = _apply_h(a_pose_h, g_old)
                    for _ in range(2):
                        src_parts.append(g_new)
                        world_parts.append(g_world)
                    dense_count += 1
                    has_dense = True
                    feature_weight = 0.25 if cfg.capture_dense_all else 0.5
            if len(pts_new) > 80:
                pick = np.linspace(0, len(pts_new) - 1, 80).astype(np.int64)
                pending.append(_PoseEdge(-1, a_kf.index, pts_new[pick], pts_old[pick], feature_weight))
            else:
                pending.append(_PoseEdge(-1, a_kf.index, pts_new, pts_old, feature_weight))
            world_feat = np.asarray(a_world, dtype=np.float64).reshape(-1, 2)
            feature_src.append(pts_new)
            feature_world.append(world_feat)
            if has_dense and cfg.capture_dense_all:
                continue
            src_parts.append(pts_new)
            world_parts.append(world_feat)
            continue
        if not src_parts:
            src_parts, world_parts = feature_src, feature_world
        self._pending_edges = pending
        if len(anchors) >= 2 or dense_count > 0:
            src_all = np.vstack(src_parts)
            world_all = np.vstack(world_parts)
            expected = _matrix_scale(p_kf.pose) * float(p_kf.shape[1]) / float(max(1, kf_w))
            joint = self._fit_pose_to_world(src_all, world_all, expected)
            if joint is not None and self._pose_center_shift(joint, p_pose, kf_w, kf_h) <= tolerance:
                best_pose = joint
                total_inliers = int(sum((item[0] for item in anchors)))
        content = 0.0
        try:
            content, _overlap_px = self._overlap_content_score(features.image, p_kf, p_h3)
        except Exception:
            content = 0.0
        element_inliers = 0
        if elements is not None and p_kf.elements is not None:
            try:
                element_match = match_elements(p_kf.elements, elements, p_h3[:2, :])
                if element_match.ok and element_match.matrix is not None and element_match.kinds >= 2 and element_match.inliers >= 8:
                    dt, da, ds = self._transform_delta(p_h3, element_match.matrix)
                    if dt <= 2.0 and da <= 0.3 and ds <= 0.005:
                        element_inliers = int(element_match.inliers)
            except Exception:
                element_inliers = 0
        return best_pose, p_good, total_inliers, p_kf.index, float(content), element_inliers

    def _frame_motion(self, previous: 'np.ndarray', current: 'np.ndarray') -> 'np.ndarray | None':
        '''用 ECC 估计相邻两帧的小运动；仅在关键帧匹配丢失时用于短时预测。

        返回值与 previous 帧位姿右乘后得到 current 帧位姿。
        '''

        if previous is None or current is None or previous.shape != current.shape:
            return
        h, w = previous.shape[:2]
        scale = min(1.0, 640.0 / float(max(h, w)))
        if scale < 0.999:
            size = max(64, int(w * scale)), max(64, int(h * scale))
            prev_small = cv2.resize(previous, size, interpolation=cv2.INTER_AREA)
            cur_small = cv2.resize(current, size, interpolation=cv2.INTER_AREA)
        else:
            prev_small, cur_small = previous, current
        pg = cv2.cvtColor(prev_small, cv2.COLOR_BGR2GRAY)
        cg = cv2.cvtColor(cur_small, cv2.COLOR_BGR2GRAY)
        pe = cv2.dilate(cv2.Canny(pg, 35, 110), np.ones((3, 3), np.uint8))
        ce = cv2.dilate(cv2.Canny(cg, 35, 110), np.ones((3, 3), np.uint8))
        try:
            cc, warp = cv2.findTransformECC(pe.astype(np.float32), ce.astype(np.float32), np.eye(2, 3, dtype=np.float32), cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.0001), None, 5)
        except cv2.error:
            return
        if not np.isfinite(cc) or cc < 0.05:
            return
        h_w = np.vstack([warp, [0.0, 0.0, 1.0]]).astype(np.float64)
        try:
            motion_small = np.linalg.inv(h_w)
        except np.linalg.LinAlgError:
            return
        s = np.diag([scale, scale, 1.0])
        motion = np.linalg.inv(s) @ motion_small @ s
        return motion.astype(np.float64)

    @staticmethod
    def _blend_pose(previous: 'np.ndarray', current: 'np.ndarray', current_weight: 'float'=0.45) -> 'np.ndarray':
        '''在相似变换空间做短时平滑，抑制红区边缘高频抖动。'''

        pa = as_homography(previous)
        pb = as_homography(current)
        ta = pa[:2, 2]
        tb = pb[:2, 2]
        aa = math.atan2(float(pa[(1, 0)]), float(pa[(0, 0)]))
        ab = math.atan2(float(pb[(1, 0)]), float(pb[(0, 0)]))
        da = (ab - aa + math.pi) % (2 * math.pi) - math.pi
        sa = math.sqrt(max(1e-9, abs(float(np.linalg.det(pa[:2, :2])))))
        sb = math.sqrt(max(1e-9, abs(float(np.linalg.det(pb[:2, :2])))))
        w = float(np.clip(current_weight, 0.0, 1.0))
        t = ta * (1.0 - w) + tb * w
        a = aa + da * w
        s = math.exp(math.log(sa) * (1.0 - w) + math.log(sb) * w)
        c, sn = math.cos(a), math.sin(a)
        return np.array([[s * c, -s * sn, t[0]], [s * sn, s * c, t[1]], [0, 0, 1]], dtype=np.float64)

    def _stabilize_pose(self, pose: 'np.ndarray', frame: 'np.ndarray') -> 'np.ndarray':
        '''保留给旧调用方：基于 ECC 的位姿稳定（预览主流程已不再逐帧调用）。'''

        if self._prev_preview_pose is None or self._prev_preview_frame is None:
            return pose
        motion = self._frame_motion(self._prev_preview_frame, frame)
        if motion is None:
            return pose
        predicted = as_homography(self._prev_preview_pose) @ motion
        dt, da, ds = self._transform_delta(pose, predicted)
        if dt <= 15.0 and da <= 2.5 and ds <= 0.03:
            return self._blend_pose(predicted, pose, 0.55)
        return pose

    def capture(self) -> 'CaptureAcceptance':
        if self._last_frame is None or self._last_preview is None:
            return CaptureAcceptance(False, '还没有稳定预览，请稍候')
        if self._preview_frame is not self._last_frame:
            return CaptureAcceptance(False, '画面已更新，请重新等待稳定后拍摄')
        preview = self._last_preview
        if not preview.stable:
            return CaptureAcceptance(False, '画面未稳定，请停稳后再拍')
        if self.keyframes and not preview.can_capture:
            return CaptureAcceptance(False, preview.message)
        if not self.keyframes and not preview.can_capture:
            return CaptureAcceptance(False, preview.message or '画面未稳定，请停稳后再拍')
        frame = self._last_frame
        try:
            features = extract_features(frame, max_width=self.config.keyframe_width, nfeatures=self.config.features)
        except Exception as exc:
            return CaptureAcceptance(False, f'关键帧特征提取失败：{exc}')
        if features.descriptors.size < self.config.min_inliers:
            return CaptureAcceptance(False, '关键帧特征不足，请对准纹理更丰富的区域')
        try:
            elements = extract_elements(features.image)
        except Exception:
            elements = None
        board_mask = foreground_mask(features.image)
        self._capture_board_mask = board_mask
        codes = self._extract_codes(features.image)
        self._pending_edges = []
        pose_source = -1
        pose_matches = 0
        pose_inliers = 0
        pose_content = 0.0
        pose_element_inliers = 0
        if self.keyframes:
            if preview.pose is None:
                return CaptureAcceptance(False, '没有可用的位置关系，请回退后重试')
            (pose_kf,
            pose_matches,
            pose_inliers,
            pose_source,
            pose_content,
            pose_element_inliers) = self._estimate_keyframe_pose(features, preview, frame.shape[1], frame.shape[0], elements, codes)
            if pose_kf is None:
                scale = max(features.scale, 1e-6)
                pose_kf = as_homography(preview.pose) @ np.diag([1.0 / scale, 1.0 / scale, 1.0])
                pose_matches = preview.matches
                pose_inliers = preview.inliers
        else:
            pose_kf = np.eye(3, dtype=np.float64)
        h, w = features.image.shape[:2]
        hint = None
        board_world = self._board_world_angle()
        if self.keyframes and board_world is not None:
            pose_h0 = as_homography(pose_kf)
            hint = board_world - math.degrees(math.atan2(float(pose_h0[(1, 0)]), float(pose_h0[(0, 0)])))
        align_angle, align_conf = self._measure_angle(features.image, hint)
        if self.keyframes and self.config.align_rotation_prior:
            target = self._rotation_target(align_angle, align_conf)
            if target is not None:
                pose_h = as_homography(pose_kf)
                current = math.degrees(math.atan2(float(pose_h[(1, 0)]), float(pose_h[(0, 0)])))
                fix = _fold(target - current)
                if abs(fix) <= self.config.align_max_correction_deg:
                    if self._pending_edges:
                        pivot = np.vstack([e.pts_i for e in self._pending_edges]).mean(axis=0)
                    else:
                        pivot = np.array([w / 2.0, h / 2.0])
                    px, py = _apply_h(pose_h, [pivot])[0]
                    c, sn = math.cos(math.radians(fix)), math.sin(math.radians(fix))
                    turn = np.array([[c, -sn, px - c * px + sn * py], [sn, c, py - sn * px - c * py], [0.0, 0.0, 1.0]])
                    pose_kf = turn @ pose_h
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        coverage = cv2.transform(corners, as_homography(pose_kf)[:2, :]).reshape(-1, 2)
        if self.keyframes and self._coverage_mask is not None:
            check_scale = self._mask_scale(w)
            seen = self._warp_coverage_to_view(pose_kf, w, h, check_scale) > 0
            ys, xs = np.where(seen)
            if len(xs) == 0:
                return CaptureAcceptance(False, '共同区域不足：请移动并保留更多重叠')
            min_side = max(4.0, 20.0 * check_scale)
            iw = int(xs.max() - xs.min()) + 1
            ih = int(ys.max() - ys.min()) + 1
            ratio = float(len(xs)) / float(max(1, seen.size))
            if iw < min_side or ih < min_side or ratio < self.config.min_capture_overlap:
                return CaptureAcceptance(False, '共同区域不足：重叠宽度/面积太小')
        ok, buffer = cv2.imencode('.jpg', features.image, [cv2.IMWRITE_JPEG_QUALITY, int(self.config.jpeg_quality)])
        if not ok:
            return CaptureAcceptance(False, '关键帧编码失败')
        jpeg_bytes = buffer.tobytes()
        if self.photo_dir is not None:
            try:
                (self.photo_dir / f'kf_{len(self.keyframes):03d}.jpg').write_bytes(jpeg_bytes)
            except OSError:
                pass
        record = CapturedKeyframe(index=len(self.keyframes), shape=(h, w), pose=np.asarray(pose_kf, dtype=np.float64), coverage=coverage, keypoints=features.keypoints, descriptors=features.descriptors, global_descriptor=features.global_descriptor, jpeg=jpeg_bytes, timestamp=time.time(), red_metrics=preview.red_metrics, matches=pose_matches, inliers=pose_inliers, pose_source=pose_source, content_score=pose_content, elements=elements, element_inliers=pose_element_inliers, board_mask=board_mask, codes=codes, thumb=self._make_small(features), align_angle=align_angle, align_confidence=align_conf)
        prev_kf = self.keyframes[-1] if self.keyframes else None
        self.keyframes.append(record)
        pair_added = False
        if prev_kf is not None:
            c = overlap_from_poses(prev_kf.pose, record.pose, (w, h), margin=12.0)
            if c is not None:
                pair = OverlapPair(a_index=prev_kf.index, b_index=record.index, c_a=c[0], c_b=c[1], score=float(preview.red_metrics.area_fraction) if preview.red_metrics is not None else 1.0, note='frozen-overlap')
                self._overlap_pairs.append(pair)
                pair_added = True
        try:
            self._merge_keyframe(record, features.image)
        except Exception as exc:
            self.keyframes.pop()
            if pair_added:
                self._overlap_pairs.pop()
            return CaptureAcceptance(False, f'并入总览失败，已取消本次拍摄：{exc}')
        if pair_added and self.photo_dir is not None:
            try:
                save_overlap_pairs(self.photo_dir / 'overlap_pairs.json', self._overlap_pairs)
            except OSError:
                pass
        for edge in self._pending_edges:
            edge.i = record.index
            self._edges.append(edge)
        self._pending_edges = []
        if self.config.struct_capture_check and self.config.defer_image_render and len(self.keyframes) >= 3:
            try:
                self._structure_relocate(only=record.index)
            except Exception:
                pass
        if self.config.local_adjust and self.config.defer_image_render:
            try:
                self._local_adjust(record.index)
            except Exception:
                pass
        self._last_preview = None
        self._preview_frame = None
        self._stable_run = 0
        self._pending_pose = None
        self._red_memory.append(preview.red_metrics)
        if preview.pose is not None and preview.red_metrics.area_px > 0 and preview.coverage_mask is not None:
            self._capture_red_mask = preview.coverage_mask.copy()
            self._capture_red_pose = np.asarray(preview.pose, dtype=np.float64).reshape(3, 3).copy()
            self._capture_red_metrics = preview.red_metrics
        self._red_anomaly_run = 0
        suffix = ''
        if record.seam_applied:
            suffix = f'；板边对齐 {record.seam_shift_px:.1f}px'
        if record.content_score > 0:
            suffix += f'；重叠内容核对 {record.content_score:.0%}'
        if record.element_inliers > 0:
            suffix += f'；元素对齐 {record.element_inliers} 个'
        message = '已拍摄第一张并立即并入总览，请移动到相邻区域并保留一部分红色覆盖' if len(self.keyframes) == 1 else f'已拍摄第 {len(self.keyframes)} 张并立即并入总览{suffix}'
        return CaptureAcceptance(True, message, record.index)

    @staticmethod
    def _set_pose(keyframe: 'CapturedKeyframe', pose: 'np.ndarray') -> 'None':
        keyframe.pose = np.asarray(pose, dtype=np.float64).reshape(3, 3)
        kh, kw = keyframe.shape
        kc = np.float32([[0, 0], [kw, 0], [kw, kh], [0, kh]]).reshape(-1, 1, 2)
        keyframe.coverage = cv2.transform(kc, keyframe.pose[:2, :]).reshape(-1, 2)

    def _struct_features(self, keyframe: 'CapturedKeyframe'):
        '''(板面结构点, 整幅结构点)，各为 (坐标, 描述子) 或 None。

        板面结构点只在板面掩膜（内缩几像素）里提 SIFT，排除针阵/芯片本体等周期图案；
        整幅结构点不加掩膜，给“几乎整幅都是元件/插座”的照片（板面点太少）兜底，
        匹配时只在板面点没有结果时才用，并同样要过唯一性检查。
        '''

        image, board = self._kf_board_mask(keyframe)
        if image is None:
            return (None, None)
        if board is None:
            board = _board_plane_mask(image)
        gray = _to_gray(image)
        sift = cv2.SIFT_create(int(self.config.struct_max_features))
        need = int(self.config.struct_min_inliers)
        masked = None
        if board is not None:
            mask = cv2.erode(board.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
            if int(np.count_nonzero(mask)) >= 0.05 * mask.size:
                kps, desc = sift.detectAndCompute(gray, mask)
                if desc is not None:
                    if len(kps) >= need:
                        masked = np.float32([k.pt for k in kps]), desc
        full = None
        if self.config.struct_full_fallback:
            kps, desc = sift.detectAndCompute(gray, None)
            if desc is not None:
                if len(kps) >= need:
                    full = np.float32([k.pt for k in kps]), desc
        return masked, full

    def _struct_match(self, fa: 'tuple[np.ndarray, np.ndarray]', fb: 'tuple[np.ndarray, np.ndarray]', h_now: 'np.ndarray') -> 'tuple[np.ndarray, np.ndarray, np.ndarray] | None':
        '''两张照片板面结构点的全局匹配（不限搜索范围）。

        返回 (a->b 的 3x3 相似变换, a 内点, b 内点)；内点太少、尺度/旋转与当前位姿
        不符、内点太集中，或去掉这组内点后还有一组几乎同样强的不同对法（周期结构）
        时返回 None。
        '''

        cfg = self.config
        pa_all, da = fa
        pb_all, db = fb
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
        good = [m[0] for m in pairs if len(m) == 2 if m[0].distance < 0.8 * m[1].distance]
        need = int(cfg.struct_min_inliers)
        if len(good) < need:
            return
        pa = pa_all[[g.queryIdx for g in good]]
        pb = pb_all[[g.trainIdx for g in good]]
        def _fit(a: 'np.ndarray', b: 'np.ndarray'):
            if len(a) < need:
                return (None, None)
            m, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=4000, confidence=0.999)
            if m is None or inl is None:
                return (None, None)
            inl = inl.reshape(-1).astype(bool)
            if int(inl.sum()) >= need:
                return m, inl
            return (None, None)

        m, inl = _fit(pa, pb)
        if m is None:
            return
        scale = math.hypot(float(m[(0, 0)]), float(m[(1, 0)]))
        h_now = as_homography(h_now)
        rot_now = math.degrees(math.atan2(float(h_now[(1, 0)]), float(h_now[(0, 0)])))
        rot = math.degrees(math.atan2(float(m[(1, 0)]), float(m[(0, 0)])))
        if abs(scale - 1.0) > 0.06 or abs((rot - rot_now + 180.0) % 360.0 - 180.0) > float(cfg.struct_max_rot_deg):
            return
        ia, ib = pa[inl], pb[inl]
        if float(np.ptp(ia[:, 0])) < 40.0 or float(np.ptp(ia[:, 1])) < 40.0:
            return
        m2, inl2 = _fit(pa[~inl], pb[~inl])
        if m2 is not None and int(inl2.sum()) >= 0.5 * int(inl.sum()):
            c = np.float64([[ia[:, 0].mean(), ia[:, 1].mean()]])
            if float(np.linalg.norm(_apply_h(as_homography(m2), c) - _apply_h(as_homography(m), c))) > 4.0:
                return
        return as_homography(m), ia.astype(np.float64), ib.astype(np.float64)

    def _structure_relocate(self, only: 'int | None'=None) -> 'int':
        '''板面结构复核：被邻居一致指向别处的照片整张搬过去（见 struct_relocate 配置说明）。

        only=None：完成建图前复核全部照片；之后的核心区对位/全局平差都以搬正后的位姿为起点。
        only=k：拍摄时只复核刚拍的第 k 张（与已拍的邻居比），锁错周期的照片当场搬正，
        后面的照片不会再接着错位置往下拼。
        返回搬动的照片数。
        '''

        cfg = self.config
        n = len(self.keyframes)
        poses = [as_homography(kf.pose) for kf in self.keyframes]
        centers = [_apply_h(poses[k], [[kf.shape[1] / 2.0, kf.shape[0] / 2.0]])[0] for k, kf in enumerate(self.keyframes)]
        diag = float(np.median([math.hypot(*kf.shape) for kf in self.keyframes]))
        def _feat(k: 'int'):
            kf = self.keyframes[k]
            key = kf.index, len(kf.jpeg)
            if key not in self._struct_feats:
                self._struct_feats[key] = self._struct_features(kf)
            return self._struct_feats[key]

        def _prim(k: 'int') -> 'PrimitiveSet | None':
            kf = self.keyframes[k]
            key = kf.index, len(kf.jpeg)
            if key not in self._prim_feats:
                self._prim_feats[key] = self._prim_features(kf)
            return self._prim_feats[key]

        def _center(k: 'int', pose: 'np.ndarray') -> 'np.ndarray':
            h, w = self.keyframes[k].shape
            return _apply_h(pose, [[w / 2.0, h / 2.0]])[0]

        def _gap(k: 'int', p: 'np.ndarray', q: 'np.ndarray') -> 'float':
            '''同一张照片两个位姿之间四角的最大位移（平移 + 旋转都算）。'''

            h, w = self.keyframes[k].shape
            corners = [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]
            return float(np.max(np.linalg.norm(_apply_h(p, corners) - _apply_h(q, corners), axis=1)))

        def _mean_pose(ps: 'list[np.ndarray]') -> 'np.ndarray':
            '''几个相近相似变换的平均：角度、尺度、平移分别取均值。'''

            if len(ps) != 1:
                if any((float(np.abs(p[2, :2]).max()) > 1e-9 for p in ps)):
                    return ps[0]
            ang = float(np.mean([math.atan2(p[(1, 0)], p[(0, 0)]) for p in ps]))
            sc = float(np.mean([math.hypot(p[(0, 0)], p[(1, 0)]) for p in ps]))
            t = np.mean([p[:2, 2] for p in ps], axis=0)
            c, s = sc * math.cos(ang), sc * math.sin(ang)
            return np.array([[c, -s, t[0]], [s, c, t[1]], [0.0, 0.0, 1.0]])

        agree_px = float(cfg.struct_agree_px)
        if only is None:
            if 0 <= key[0] < n:
                pass
            self._struct_feats = self._struct_feats.items()
            if 0 <= key[0] < n:
                pass
            self._prim_feats = self._prim_feats.items()
            self._edges = [e for e in self._edges if e.kind != 'struct']
            self.cut_log = []
        matches = {}
        prims = {}
        vote_only = set()
        for i in range(n):
            for j in range(i + 1, n):
                if only is not None:
                    if only not in (i, j):
                        pass
            continue
            if float(np.linalg.norm(centers[i] - centers[j])) > float(cfg.struct_pair_radius) * diag:
                pass
            continue
            h_now = np.linalg.inv(poses[j]) @ poses[i]
            fi, fj = _feat(i), _feat(j)
            got = None
            if fi[0] is not None and fj[0] is not None:
                got = self._struct_match(fi[0], fj[0], h_now)
            if got is None and fi[1] is not None and fj[1] is not None:
                got = self._struct_match(fi[1], fj[1], h_now)
                if got is not None:
                    vote_only.add((i, j))
            if cfg.struct_primitives:
                pi, pj = _prim(i), _prim(j)
                pm = None
                if pi is not None and pj is not None:
                    prims[i, j] = pi, pj
                    pm = match_primitives(pi, pj, h_now, min_inliers=int(cfg.struct_prim_min_inliers), min_explained=float(cfg.struct_prim_min_explained))
                if pm is not None:
                    if got is None:
                        got = pm.homography, pm.a, pm.b
                        self.prim_pairs += 1
                    else:
                        c = np.float64([[self.keyframes[i].shape[1] / 2.0, self.keyframes[i].shape[0] / 2.0]])
                        if float(np.linalg.norm(_apply_h(got[0], c) - _apply_h(pm.homography, c))) > agree_px:
                            got = None
                        else:
                            got = got[0], np.vstack([got[1], pm.a]), np.vstack([got[2], pm.b])
            if got is None:
                continue
            matches[i, j] = got
            continue
            continue
        if not matches:
            return 0
        dense = [e for e in self._edges if e.kind in ('capture', 'core')]
        moved = set()
        for _round in range(n):
            best = None
            dense_res = _edge_residuals(poses, dense)
            for k in range(n):
                if k not in moved:
                    if only is not None:
                        if k != only:
                            pass
            continue
            agree_set = {e.j if e.i == k else e.i for e, r in zip(dense, dense_res)
                 if k in (e.i, e.j)
                 if r <= agree_px}
            props = []
            for (i, j), (m, _a, _b) in matches.items():
                if k not in (i, j):
                    continue
                other = j if i == k else i
                prop = poses[other] @ (m if i == k else np.linalg.inv(m))
                if _gap(k, prop, poses[k]) <= agree_px:
                    agree_set.add(other)
                else:
                    props.append(prop)
            agree = len(agree_set)
            if len(props) < int(cfg.struct_min_votes):
                continue
            groups = []
            for p in range(len(props)):
                tol = min(4.0 * agree_px, max(2.0 * agree_px, 0.2 * _gap(k, props[p], poses[k])))
                groups.append([q for q in range(len(props)) if _gap(k, props[q], props[p]) <= tol])
            group = max(groups, key=len)
            score = len(group) - agree
            target = _mean_pose([props[q] for q in group])
            if _gap(k, target, poses[k]) < float(cfg.struct_min_jump_px):
                continue
            if not len(group) >= int(cfg.struct_min_votes):
                continue
            if not score >= int(cfg.struct_min_margin):
                continue
            if best is not None and not score > best[1]:
                continue
            best = k, score, target, len(group), agree
            continue
            if best is None:
                break
            k, _score, pose, votes, agree = best
            self.struct_log.append((k, _gap(k, pose, poses[k]), votes, agree))
            poses[k] = pose
            moved.add(k)
            self._set_pose(self.keyframes[k], pose)
            continue
        if moved:
            self.struct_moves += len(moved)
            gate = float(cfg.refine_gate_px)
            res = _edge_residuals(poses, self._edges)
            self._edges = [e for e, r in zip(self._edges, res) if not {e.i, e.j} & moved if r <= gate]
            if only is not None:
                if self._coverage_mask is not None:
                    self._rescale_coverage(self._canvas_scale)
            elif not self._deferred_pending or self._canvas_rendered:
                bounds = self._world_bounds()
                if bounds is not None:
                    self._rebuild_overview(self._fit_overview_scale(bounds[2] - bounds[0], bounds[3] - bounds[1]))
        for (i, j), (m, a, b) in matches.items() if cfg.struct_add_edges else ():
            if (i, j) in vote_only:
                continue
            edge = _PoseEdge(i, j, a, b, 1.0, False, 'struct')
            if not _edge_residuals(poses, [edge])[0] <= 1.5 * agree_px:
                continue
            step = max(1, len(a) // 40)
            a, b = a[::step], b[::step]
            if cfg.struct_cut_check and (i, j) in prims:
                ca, cb, resid = cut_component_pairs(*prims[i, j], np.linalg.inv(poses[j]) @ poses[i], float(cfg.struct_cut_max_px))
                if len(ca):
                    self.cut_log.extend(((i, j, r) for r in resid))
                    a, b = np.vstack([a, ca]), np.vstack([b, cb])
            self._edges.append(_PoseEdge(i, j, a, b, 1.0, False, 'struct'))
            continue
        return len(moved)

    def _prim_features(self, keyframe: 'CapturedKeyframe') -> 'PrimitiveSet | None':
        '''显式结构基元（孔/焊盘/矩形/切角/直角/文字/色块/线段），线段与文字只取板面上的。'''

        image, board = self._kf_board_mask(keyframe)
        if image is None:
            return
        try:
            ps = extract_primitives(image, board)
        except cv2.error:
            pass
        else:
            if len(ps) >= int(self.config.struct_prim_min_inliers):
                return ps

    def _prefer_dense(self, edges: 'list[_PoseEdge]') -> 'list[_PoseEdge]':
        '''同一对照片已有稠密约束（core/capture）时，去掉这对的特征点/桥接约束。

        稠密约束来自共同区内的板面像素；特征点多落在高元件、重复引脚上，
        两者差几个像素时会互相拉扯，平差就在两条接缝上“各让一半”。
        '''

        if not self.config.refine_prefer_dense:
            return list(edges)
        dense_pairs = {(min(e.i, e.j), max(e.i, e.j)) for e in edges if e.kind in ('core', 'capture')}
        if e.kind in ('core', 'capture') or (min(e.i, e.j), max(e.i, e.j)) not in dense_pairs:
            pass
        return [e for e in edges]

    def _local_adjust(self, new_index: 'int') -> 'bool':
        '''新照片并入后的局部平差：新照片 + 与它相交的旧照片一起调整，其余固定。

        第二行起，新照片同时与上方和左/右方的照片相交。只解新照片一张时，
        如果上方与侧方两张旧照片之间本身差几个像素，新照片只能两边各让一半，
        两条接缝都错。这里让相交的旧照片也参与（由它们与其他照片的约束拉住），
        矛盾在拍摄当下就分解掉。只有整体更齐、且没有一条稠密接缝变差时才采用。
        '''

        cfg = self.config
        n = len(self.keyframes)
        if not n < 3:
            if 0 <= new_index:
                if not new_index < n:
                    return False
                    return False
        new_kf = self.keyframes[new_index]
        area_new = max(1.0, abs(float(cv2.contourArea(new_kf.coverage.astype(np.float32)))))
        free = {new_index}
        for kf in self.keyframes:
            if kf.index == new_index:
                continue
            if _intersection_area(kf.coverage, new_kf.coverage) > 0.04 * area_new:
                free.add(kf.index)
        if len(free) < 3:
            return False
        if 0 <= e.i < n:
            if 0 <= e.j < n:
                if e.i in free or e.j in free:
                    pass
        local = e.i
        local = self._prefer_dense(local)
        poses_now = [kf.pose for kf in self.keyframes]
        res_now = _edge_residuals(poses_now, local)
        local = [e for e, r in zip(local, res_now) if e.kind in ('core', 'capture') if r <= float(cfg.refine_gate_px)]
        if not local:
            return False
        if not any(((e.i in free) != (e.j in free) for e in local)):
            free.discard(min(free))
        rot_targets = None
        if cfg.align_rotation_prior:
            rot_targets = [None] * n
            for k in free:
                kf = self.keyframes[k]
                target = self._rotation_target(kf.align_angle, kf.align_confidence)
                if target is not None:
                    now_deg = math.degrees(math.atan2(float(kf.pose[(1, 0)]), float(kf.pose[(0, 0)])))
                    if abs(_fold(target - now_deg)) <= cfg.align_max_correction_deg:
                        rot_targets[k] = math.radians(target)
            if all((t is None for t in rot_targets)):
                rot_targets = None
        use = local
        refined = None
        rb = ra = 0.0
        for round_idx in range(3):
            refined, rb, ra = _refine_poses_global(poses_now, use, iterations=10, rot_targets=rot_targets, rot_weight=float(cfg.align_rotation_weight), free=free)
            if refined is None or round_idx == 2:
                break
            res = _edge_residuals(refined, use)
            thr = max(0.75 * float(cfg.refine_outlier_px), 3.0 * float(np.median(res)))
            keep = [e for e, r in zip(use, res) if r <= thr]
            if len(keep) == len(use) or len(keep) < 0.6 * len(use):
                break
            use = keep
        if refined is not None:
            if not all((is_valid_similarity(p) for p in refined)):
                return False
        if not ra < rb - 0.05 or ra > 0.6 * float(cfg.refine_outlier_px):
            return False
        check = [e for e in use if e.kind in ('core', 'capture')] or use
        before = _edge_residuals(poses_now, check)
        after = _edge_residuals(refined, check)
        worsen = float(cfg.refine_edge_worsen_px)
        if not all((a <= 1.2 * b + worsen or a <= 1.5 for a, b in zip(after, before))):
            return False
        for k in free:
            if k == new_index:
                continue
            kh, kw = self.keyframes[k].shape
            if self._pose_center_shift(refined[k], poses_now[k], kw, kh) > float(cfg.local_adjust_max_move_px):
                return False
        self._local_undo[new_index] = [(k, np.array(poses_now[k], dtype=np.float64)) for k in free]
        for k in free:
            self._set_pose(self.keyframes[k], refined[k])
        if self._coverage_mask is not None:
            self._rescale_coverage(self._canvas_scale)
        self.local_adjusts += 1
        return True

    def _board_world_angle(self) -> 'float | None':
        '''电路板的横平竖直方向在世界（地图）坐标里的角度（度）。

        每张照片：世界旋转 + 照片里实测的板子方向 = 这个常数。不再只信第一张，
        而是取所有测得准的照片的加权中位数——个别照片拍摄时位姿转错了几度、
        或者某张测量受干扰，都不会带偏基准。
        '''

        low = self.config.align_min_confidence
        vals = []
        wts = []
        for kf in self.keyframes:
            if kf.align_confidence < low:
                continue
            rot = math.degrees(math.atan2(float(kf.pose[(1, 0)]), float(kf.pose[(0, 0)])))
            vals.append(_fold(rot + kf.align_angle))
            wts.append(float(kf.align_confidence))
        if not vals:
            return
        v = np.asarray(vals)
        v = v[0] + ((v - v[0] + 45.0) % 90.0 - 45.0)
        order = np.argsort(v)
        cum = np.cumsum(np.asarray(wts)[order])
        return _fold(float(v[order][int(np.searchsorted(cum, 0.5 * cum[-1]))]))

    def _absolute_orientation(self) -> 'tuple[list[float | None], list[float]] | None':
        '''完成建图：先按绝对方向定每张照片的角度，再交给平差定位置。

        电路板的走线、丝印、元件边绝大多数横平竖直，每张照片都能独立量出板子
        在画面里的方向 a_k（不依赖第一张、也不依赖邻居）。正确的地图里
        “世界旋转 + a_k”对所有照片都是同一个常数（板子在地图里的方向），
        这个常数取全部照片的加权中位数。于是每张照片都有一个绝对的目标角度：
        拍摄时跟踪转错了几度的照片（最后一行不好摆正、只拍到电容/端子、
        高元件视差把重叠区约束带偏）在这里被直接转回去——绕它与邻居的重叠点
        的重心转，重叠处的位置基本不动——随后的稠密对位与平差只需要解平移。

        返回 (每张照片的目标旋转（弧度，测不准为 None）, 每张的先验权重倍数)。
        '''

        cfg = self.config
        n = len(self.keyframes)
        if n < 2:
            return
        for kf in self.keyframes:
            image = cv2.imdecode(np.frombuffer(kf.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            hint = kf.align_angle if kf.align_confidence >= cfg.align_min_confidence else None
            angle, conf = measure_orientation(image, hint)
            kf.align_angle, kf.align_confidence = float(angle), float(conf)
        board = self._board_world_angle()
        if board is None:
            return
        targets = [None] * n
        weights = [1.0] * n
        pivots = {}
        for e in self._edges:
            if 0 <= e.i < n and len(e.pts_i):
                pivots.setdefault(e.i, []).append(_apply_h(as_homography(self.keyframes[e.i].pose), e.pts_i))
            if 0 <= e.j:
                if not e.j < n:
                    continue
            else:
                e.i
                continue
            if not len(e.pts_j):
                continue
            pivots.setdefault(e.j, []).append(_apply_h(as_homography(self.keyframes[e.j].pose), e.pts_j))
            continue
        for k, kf in enumerate(self.keyframes):
            if kf.align_confidence < cfg.align_min_confidence:
                continue
            strong = kf.align_confidence >= cfg.align_strong_confidence
            target = _fold(board - kf.align_angle)
            pose = as_homography(kf.pose)
            now = math.degrees(math.atan2(float(pose[(1, 0)]), float(pose[(0, 0)])))
            fix = _fold(target - now)
            limit = cfg.align_finish_max_correction_deg if strong else cfg.align_max_correction_deg
            if abs(fix) > limit:
                continue
            targets[k] = math.radians(target)
            if not strong:
                continue
            weights[k] = float(cfg.align_strong_weight_factor)
            if k != 0:
                if abs(fix) < cfg.align_snap_min_deg:
                    continue
            if k in pivots:
                px, py = np.vstack(pivots[k]).mean(axis=0)
            else:
                kh, kw = kf.shape
                px, py = _apply_h(pose, [[kw / 2.0, kh / 2.0]])[0]
            c, s = math.cos(math.radians(fix)), math.sin(math.radians(fix))
            turn = np.array([[c, -s, px - c * px + s * py], [s, c, py - s * px - c * py], [0.0, 0.0, 1.0]])
            self._set_pose(kf, turn @ pose)
            self.orient_log.append((k, round(fix, 2), round(kf.align_confidence, 2)))
            continue
        if self.orient_log and (not self._deferred_pending or self._canvas_rendered):
            bounds = self._world_bounds()
            if bounds is not None:
                self._rebuild_overview(self._fit_overview_scale(bounds[2] - bounds[0], bounds[3] - bounds[1]))
        return targets, weights

    def _rotation_target(self, angle: 'float', confidence: 'float') -> 'float | None':
        '''实测方向给出的这张照片在世界坐标里应有的旋转（度）；测不准时返回 None。'''

        if not self.keyframes or confidence < self.config.align_min_confidence:
            return
        board = self._board_world_angle()
        if board is None:
            return
        return _fold(board - angle)

    def undo_last(self) -> 'CaptureAcceptance':
        '''后退一步：只取消最后一张照片，之前拍的全部保留。可连续撤销。'''

        if not self.keyframes:
            return CaptureAcceptance(False, '还没有可撤销的照片')
        if self._lens_applied:
            return CaptureAcceptance(False, '地图已生成，不能再撤销；请重新开始')
        record = self.keyframes.pop()
        idx = record.index
        for k, old_pose in self._local_undo.pop(idx, []):
            if 0 <= k < len(self.keyframes):
                self._set_pose(self.keyframes[k], old_pose)
        self._board_masks = {key: v for key, v in self._board_masks.items() if key[0] != idx}
        self._struct_feats = {key: v for key, v in self._struct_feats.items() if key[0] != idx}
        self._prim_feats = {key: v for key, v in self._prim_feats.items() if key[0] != idx}
        self._edges = [e for e in self._edges if e.i != idx if e.j != idx]
        self._bridge_log = {k: v for k, v in self._bridge_log.items() if idx not in k}
        self._pending_edges = []
        self._overlap_pairs = [p for p in self._overlap_pairs if p.a_index != idx if p.b_index != idx]
        if self._red_memory:
            self._red_memory.pop()
        if self.photo_dir is not None:
            try:
                (self.photo_dir / f'kf_{idx:03d}.jpg').unlink(missing_ok=True)
                save_overlap_pairs(self.photo_dir / 'overlap_pairs.json', self._overlap_pairs)
            except OSError:
                pass
        if not self.keyframes:
            self._canvas = None
            self._coverage_mask = None
            self._coverage_distance = None
            self._deferred_pending = False
            self._canvas_rendered = False
            self._canvas_origin = np.zeros(2, dtype=np.float64)
            self._canvas_scale = 1.0
        else:
            bounds = self._world_bounds()
            assert bounds is not None
            scale = self._fit_overview_scale(bounds[2] - bounds[0], bounds[3] - bounds[1])
            if self.config.defer_image_render:
                self._rescale_coverage(scale)
                self._deferred_pending = True
                self._canvas_rendered = False
            else:
                self._rebuild_overview(scale)
        self._clear_red_guard()
        self._clear_tracking()
        self._last_preview = None
        self._preview_frame = None
        self._stable_run = 0
        self._lost_ticks = 0
        self._prev_pose_tick = -10
        self._prev_strong = False
        self._overview_version += 1
        if not self.keyframes:
            return CaptureAcceptance(True, '已撤销第 1 张，请重新拍摄第一张', idx)
        return CaptureAcceptance(True, f'已撤销第 {idx + 1} 张，保留前 {len(self.keyframes)} 张；请对准红色重叠区重拍', idx)

    def _rematch_pairs(self, pairs: 'list[tuple[int, int]]', k1: 'float', width: 'int', height: 'int', tilt: 'tuple[float, float] | None'=None) -> 'list[_PoseEdge]':
        '''按当前 k1 去畸变后重新匹配关键帧对；返回的点仍是原始（带畸变）像素坐标。'''

        out = []
        for i, j in pairs:
            a, b = self.keyframes[i], self.keyframes[j]
            if a.descriptors.size == 0 or b.descriptors.size == 0:
                continue
            try:
                knn = self._matcher.knnMatch(a.descriptors, b.descriptors, k=2)
            except cv2.error:
                continue
            good = [p[0] for p in knn
                 if len(p) == 2
                 if p[0].distance < self.config.ratio * p[1].distance]
            if len(good) < self.config.min_matches:
                continue
            src = np.float64([a.keypoints[m.queryIdx] for m in good]).reshape(-1, 2)
            dst = np.float64([b.keypoints[m.trainIdx] for m in good]).reshape(-1, 2)
            rel = np.linalg.inv(as_homography(b.pose)) @ as_homography(a.pose)
            close = np.linalg.norm(_apply_h(rel, src) - dst, axis=1) <= 0.03 * width
            if int(np.count_nonzero(close)) < self.config.min_matches:
                continue
            src, dst = src[close], dst[close]
            matrix, mask = cv2.estimateAffinePartial2D(_undistort_points(src, k1, width, height, 1.0, tilt).astype(np.float32), _undistort_points(dst, k1, width, height, 1.0, tilt).astype(np.float32), method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=2000, confidence=0.995)
            if matrix is not None:
                if mask is None:
                    continue
            inl = mask.reshape(-1) > 0
            if int(np.count_nonzero(inl)) < self.config.min_inliers:
                continue
            scale = _matrix_scale(matrix)
            if abs(scale - 1.0) > 0.1:
                continue
            src, dst = src[inl], dst[inl]
            if len(src) > 150:
                pick = np.linspace(0, len(src) - 1, 150).astype(np.int64)
                src, dst = src[pick], dst[pick]
            out.append(_PoseEdge(i, j, src, dst, 1.0))
            continue
        return out

    def _chain_poses(self, edges: 'list[_PoseEdge]') -> 'list[np.ndarray] | None':
        '''从第 0 张出发，每次接上与已定位关键帧对应点最多的那一张。'''

        n = len(self.keyframes)
        poses = [None] * n
        poses[0] = np.eye(3, dtype=np.float64)
        remaining = list(edges)
        while True:
            best = None
            for e in remaining:
                known_i, known_j = poses[e.i] is not None, poses[e.j] is not None
                if known_i != known_j and (best is None or len(e.pts_i) > len(best.pts_i)):
                    best = e
            if best is None:
                break
            if poses[best.i] is not None:
                known, new, src, dst = best.i, best.j, best.pts_j, best.pts_i
            else:
                known, new, src, dst = best.j, best.i, best.pts_i, best.pts_j
            fit = _rigid_fit(src, dst) if self.config.lock_scale else None
            if fit is None:
                m, _mask = cv2.estimateAffinePartial2D(np.float32(src), np.float32(dst), method=cv2.LMEDS)
                if m is None:
                    remaining.remove(best)
                    continue
                fit = np.vstack([m, [0.0, 0.0, 1.0]]).astype(np.float64)
            poses[new] = poses[known] @ fit
            remaining.remove(best)
        if any((p is None for p in poses)):
            return
        return [np.asarray(p, dtype=np.float64) for p in poses]

    def _apply_lens_calibration(self) -> 'None':
        cfg = self.config
        if self._lens_applied or not cfg.lens_self_calibrate or len(self.keyframes) < 3:
            return
        shapes = {tuple(kf.shape) for kf in self.keyframes}
        if len(shapes) != 1:
            return
        height, width = next(iter(shapes))
        feature_edges = [e for e in self._edges if not e.dense]
        tilt = None
        tilt_deg = self._tilt
        if cfg.tilt_self_calibrate and tilt_deg is not None and min(len(self._tilt_hist[0]), len(self._tilt_hist[1])) >= 12 and max(abs(tilt_deg[0]), abs(tilt_deg[1])) >= cfg.tilt_min_deg:
            tilt = math.radians(tilt_deg[0]) / (width / 2.0), -math.radians(tilt_deg[1]) / (width / 2.0)
        k1, base, best = _estimate_k1(feature_edges, width, height, None)
        lens_ok = not (base <= 0 or abs(k1) < cfg.lens_min_abs_k1 or best > (1.0 - cfg.lens_min_gain) * base)
        self.lens_message = f'镜头畸变不明显，未校正（k1≈{k1:+.3f}）'
        if lens_ok:
            tilt = None
            tilt_deg = None
            if cfg.tilt_self_calibrate:
                mx, my = _undistort_maps(k1, width, height, 1.0)
                flats = []
                for kf in self.keyframes:
                    image = cv2.imdecode(np.frombuffer(kf.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if image is not None:
                        flats.append(cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
                for _ in range(3):
                    samples = [], []
                    for flat in flats:
                        _a, confidence, measured = measure_alignment(flat, fixed_tilt=tilt_deg)
                        if confidence < cfg.tilt_min_confidence:
                            continue
                        for k in (0, 1):
                            if measured[k] is not None:
                                samples[k].append(float(measured[k]))
                    if min(len(samples[0]), len(samples[1])) < 5:
                        tilt_deg = None
                        break
                    tilt_deg = float(np.median(samples[0])), float(np.median(samples[1]))
                if tilt_deg is not None and max(abs(tilt_deg[0]), abs(tilt_deg[1])) >= cfg.tilt_min_deg:
                    tilt = math.radians(tilt_deg[0]) / (width / 2.0), -math.radians(tilt_deg[1]) / (width / 2.0)
        else:
            k1 = 0.0
            if tilt is None:
                return
        scored = []
        n = len(self.keyframes)
        for i in range(n):
            for j in range(i + 1, n):
                area = _intersection_area(self.keyframes[i].coverage, self.keyframes[j].coverage)
                if area > 0.03 * width * height:
                    scored.append((area, i, j))
        scored.sort(key=(lambda item: -item[0]))
        pairs = [(i, j) for _area, i, j in scored[:int(cfg.lens_max_pairs)]]
        edges = feature_edges
        for _ in range(2):
            rematched = self._rematch_pairs(pairs, k1, width, height, tilt)
            if len(rematched) < max(2, len(self.keyframes) - 1):
                break
            edges = rematched
            if not lens_ok:
                break
            k_new, base_new, best_new = _estimate_k1(edges, width, height, tilt)
            if base_new <= 0 or abs(k_new) < cfg.lens_min_abs_k1:
                break
            k1, base, best = k_new, base_new, best_new
        linked = {e.i for e in edges} | {e.j for e in edges}
        if len(linked) < len(self.keyframes):
            self.lens_message = '部分照片缺少可靠重叠，未做镜头校正'
            return
        zoom = _undistort_zoom(k1, width, height, tilt)
        map_x, map_y = _undistort_maps(k1, width, height, zoom, tilt)
        corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]]).reshape(-1, 1, 2)
        undistorted = [_PoseEdge(e.i, e.j, _undistort_points(e.pts_i, k1, width, height, zoom, tilt), _undistort_points(e.pts_j, k1, width, height, zoom, tilt), 1.0) for e in edges]
        new_poses = self._chain_poses(undistorted)
        if new_poses is None:
            self.lens_message = '镜头校正后无法重建位置关系，未采用'
            return
        undistorted = [e for e in undistorted
             if float(np.median(np.linalg.norm(_apply_h(new_poses[e.i], e.pts_i) - _apply_h(new_poses[e.j], e.pts_j), axis=1))) <= 15.0]
        for kf, pose in zip(self.keyframes, new_poses):
            image = cv2.imdecode(np.frombuffer(kf.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise SparseCaptureError('镜头校正时解码关键帧失败')
            fixed = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            ok, buffer = cv2.imencode('.jpg', fixed, [cv2.IMWRITE_JPEG_QUALITY, int(cfg.jpeg_quality)])
            if not ok:
                raise SparseCaptureError('镜头校正时编码关键帧失败')
            kf.jpeg = buffer.tobytes()
            kf.keypoints = _undistort_points(kf.keypoints, k1, width, height, zoom, tilt).astype(np.float32)
            kf.pose = pose
            kf.coverage = cv2.transform(corners, kf.pose[:2, :]).reshape(-1, 2)
            kf.codes = None
            kf.board_mask = None
            kf.thumb = None
            continue
        self._edges = undistorted
        self.lens_k1 = float(k1)
        self.lens_zoom = float(zoom)
        self._lens_applied = True
        self._deferred_pending = True
        self._canvas_rendered = False
        notes = []
        if lens_ok:
            notes.append(f'镜头畸变已校正 k1={k1:+.3f}（对位残差 {math.sqrt(base):.1f}→{math.sqrt(best):.1f}px）')
        if tilt is not None and tilt_deg is not None:
            notes.append(f'相机倾斜已校正（梯形量 {tilt_deg[0]:+.2f}°/{tilt_deg[1]:+.2f}°）')
        if tilt is not None or lens_ok:
            self._tilt = (0.0, 0.0)
        self.lens_message = ' · '.join(notes)

    def finish(self, progress: 'ProgressCb | None'=None) -> 'SparseCaptureResult':
        if len(self.keyframes) < self.config.min_keyframes:
            raise SparseCaptureError(f'至少需要 {self.config.min_keyframes} 张关键帧，当前 {len(self.keyframes)} 张')
        if self._canvas is None:
            raise SparseCaptureError('增量总览尚未生成')
        started = time.perf_counter()
        pose_graph_optimized = False
        pose_graph_edges = 0
        loop_closures = 0
        pose_rms_before = 0.0
        pose_rms_after = 0.0
        element_sets = [kf.elements for kf in self.keyframes if kf.elements is not None]
        if progress:
            progress(0, 5, '位姿图/回环检查…')
        if self.config.pose_graph_optimize:
            if not self.config.freeze_poses:
                if len(self.keyframes) >= 3:
                    try:
                        edges = build_pose_edges(self.keyframes, max_loops=self.config.pose_graph_max_loops)
                        pose_graph_edges = len(edges)
                        loop_closures = sum((1 for e in edges if e.loop))
                        enough_local_edges = pose_graph_edges >= len(self.keyframes)
                        if loop_closures >= self.config.pose_graph_min_loops or enough_local_edges:
                            graph = optimize_poses([kf.pose for kf in self.keyframes], edges)
                            pose_rms_before = graph.rms_before
                            pose_rms_after = graph.rms_after
                            if graph.optimized and graph.rms_after <= graph.rms_before * 1.05:
                                for kf, pose in zip(self.keyframes, graph.poses):
                                    kf.pose = np.asarray(pose, dtype=np.float64).reshape(3, 3)
                                    h, w = kf.shape
                                    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
                                    kf.coverage = cv2.transform(corners, kf.pose[:2, :]).reshape(-1, 2)
                                bounds = self._world_bounds()
                                if bounds is not None:
                                    span_x = bounds[2] - bounds[0]
                                    span_y = bounds[3] - bounds[1]
                                    self._rebuild_overview(self._fit_overview_scale(span_x, span_y))
                                pose_graph_optimized = True
                    except Exception:
                        pose_graph_optimized = False
        if not pose_graph_optimized:
            if progress:
                progress(0, 5, '镜头畸变自标定…')
            self._apply_lens_calibration()
        if self.config.struct_relocate and not pose_graph_optimized and len(self.keyframes) >= 3:
            if progress:
                progress(0, 5, '板面结构复核（纠正周期图案锁错的照片）…')
            try:
                self._structure_relocate()
            except Exception:
                pass
        abs_targets = None
        if self.config.align_rotation_prior and self.config.align_absolute and not pose_graph_optimized and len(self.keyframes) >= 3:
            if progress:
                progress(0, 5, '按板子横平竖直的绝对方向定角度…')
            try:
                abs_targets = self._absolute_orientation()
            except Exception:
                abs_targets = None
        core_edges = 0
        if self.config.pair_dense_finish and not pose_graph_optimized:
            if progress:
                progress(0, 5, '共同区内缩一圈后逐对稠密对位…')
            try:
                core_edges = self._add_core_pair_edges()
            except Exception:
                core_edges = 0
        anchor_edges = 0
        if self.config.anchor_edges and not pose_graph_optimized:
            if progress:
                progress(0, 5, '元件四边形 / 丝印文字锚点…')
            try:
                anchor_edges, _ocr_frames = self._add_anchor_pair_edges(progress)
            except Exception:
                anchor_edges = 0
        if self.config.finish_global_refine:
            if not pose_graph_optimized:
                if len(self.keyframes) >= 3 and self._edges:
                    if progress:
                        progress(0, 5, '全局对位平差…')
                    try:
                        rot_targets = None
                        rot_weights = None
                        if abs_targets is not None:
                            rot_targets, rot_weights = abs_targets
                            if all((t is None for t in rot_targets[1:])):
                                rot_targets = rot_weights = None
                        elif self.config.align_rotation_prior:
                            rot_targets = []
                            if self._tilt is not None:
                                for kf in self.keyframes:
                                    image = cv2.imdecode(np.frombuffer(kf.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                                    if image is not None:
                                        angle, confidence, _m = measure_alignment(image, kf.align_angle, fixed_tilt=self._tilt)
                                        if confidence >= self.config.align_min_confidence:
                                            kf.align_angle, kf.align_confidence = angle, confidence
                            for kf in self.keyframes:
                                target = self._rotation_target(kf.align_angle, kf.align_confidence)
                                if target is not None:
                                    now_deg = math.degrees(math.atan2(float(kf.pose[(1, 0)]), float(kf.pose[(0, 0)])))
                                    if abs(_fold(target - now_deg)) > self.config.align_max_correction_deg:
                                        target = None
                                rot_targets.append(None if target is None else math.radians(target))
                            if all((t is None for t in rot_targets[1:])):
                                rot_targets = None
                    except Exception:
                        pass
                    try:
                        poses_now = [kf.pose for kf in self.keyframes]
                        iterations = 20 if self._lens_applied or core_edges else 4
                        cfg_r = self.config
                        base_edges = self._prefer_dense(self._edges)
                        res_now = _edge_residuals(poses_now, base_edges)
                    except Exception:
                        pass
                    if e.kind == 'core' or r <= float(cfg_r.refine_gate_px):
                        pass
                    try:
                        gated = [e for e, r in zip(base_edges, res_now)]
                        def _solve(with_rot: 'bool') -> 'tuple[list[np.ndarray] | None, list[_PoseEdge], float, float]':
                            use = list(gated)
                            refined_s = None
                            rb_s = ra_s = 0.0
                            for round_idx in range(4):
                                refined_s, rb_s, ra_s = _refine_poses_global(poses_now, use, iterations=iterations, rot_targets=rot_targets if with_rot else None, rot_weight=float(cfg_r.align_rotation_weight), rot_weights=rot_weights if with_rot else None)
                                if refined_s is None or round_idx == 3:
                                    break
                                res = _edge_residuals(refined_s, use)
                                thr = max(float(cfg_r.refine_outlier_px), 3.0 * float(np.median(res)))
                                keep = [e for e, r in zip(use, res) if r <= thr]
                                if len(keep) == len(use) or len(keep) < 0.6 * len(use):
                                    break
                                use = keep
                            return refined_s, use, rb_s, ra_s

                        def _acceptable(result: 'list[np.ndarray] | None', rb: 'float', ra: 'float', with_rot: 'bool', use: 'list[_PoseEdge]') -> 'bool':
                            if result is not None:
                                if not all((is_valid_similarity(p) for p in result)):
                                    return False
                            if not ra < 0.97 * rb and (not with_rot or not ra <= 1.1 * rb + 0.2):
                                return False
                            check_edges = [e for e in use if e.kind in ('core', 'capture')] or use
                            before_edges = _edge_residuals(poses_now, check_edges)
                            after_edges = _edge_residuals(result, check_edges)
                            worsen = float(cfg_r.refine_edge_worsen_px)
                            worse = [a for a, b in zip(after_edges, before_edges) if not a <= 1.2 * b + worsen if not a <= 1.5]
                            if not worse:
                                return True
                            gain = 1.0 if with_rot and rot_weights is not None else float(cfg_r.refine_strong_gain)
                            return ra <= gain * rb and max(worse) <= float(cfg_r.refine_strong_edge_px) and len(worse) <= max(2, int(0.05 * len(check_edges)))

                        refined, used, rms_b, rms_a = _solve(rot_targets is not None)
                        ok = _acceptable(refined, rms_b, rms_a, rot_targets is not None, used)
                        if rot_targets is not None:
                            alt, alt_used, alt_b, alt_a = _solve(False)
                            alt_ok = _acceptable(alt, alt_b, alt_a, False, alt_used)
                            margin = 0.25 if rot_weights is None else 1000000000.0
                            if alt_ok and (not ok or rms_a > alt_a + margin):
                                refined, used, rms_b, rms_a, ok = alt, alt_used, alt_b, alt_a, True
                        if ok:
                            if refined is not None:
                                self.refine_dropped = len(base_edges) - len(used)
                                self._edges = used
                                for kf, pose in zip(self.keyframes, refined):
                                    kf.pose = np.asarray(pose, dtype=np.float64).reshape(3, 3)
                                    kh, kw = kf.shape
                                    kc = np.float32([[0, 0], [kw, 0], [kw, kh], [0, kh]]).reshape(-1, 1, 2)
                                    kf.coverage = cv2.transform(kc, kf.pose[:2, :]).reshape(-1, 2)
                                pose_graph_optimized = True
                                pose_graph_edges = len(self._edges)
                                pose_rms_before = rms_b
                                pose_rms_after = rms_a
                                if not self._deferred_pending or self._canvas_rendered:
                                    bounds = self._world_bounds()
                                    if bounds is not None:
                                        self._rebuild_overview(self._fit_overview_scale(bounds[2] - bounds[0], bounds[3] - bounds[1]))
                    except Exception:
                        pass
        seam_residuals = self._seam_residual_report()
        if self._deferred_pending and not self._canvas_rendered:
            if progress:
                progress(1, 5, '按位姿统一渲染全部照片…')
            bounds = self._world_bounds()
            if bounds is None:
                raise SparseCaptureError('没有可用的关键帧覆盖范围')
            span_x = bounds[2] - bounds[0]
            span_y = bounds[3] - bounds[1]
            self._rebuild_overview(self._fit_overview_scale(span_x, span_y))
        if self.config.protect_bodies and self._canvas is not None:
            if progress:
                progress(1, 5, '保护芯片本体与字符（整块取自同一张照片）…')
            try:
                self.body_patches = self._protect_package_bodies()
            except cv2.error:
                self.body_patches = 0
        if progress:
            progress(1, 5, '使用已保存位姿与总览…')
        overview = self._canvas.copy()
        world_to_board = self._world_to_overview()
        rectified = False
        rectify_message = ''
        if self.config.rectify_board:
            if progress:
                progress(2, 5, '检测板边并拉正外轮廓…')
            rr = rectify_board(overview, max_side=self.config.rectify_max_side, max_pixels=self.config.rectify_max_pixels)
            rectify_message = rr.message
            if rr.applied and rr.homography is not None:
                overview = rr.image
                world_to_board = as_homography(rr.homography) @ world_to_board
                rectified = True
        sparse_keyframes = []
        coverage_polys = []
        for idx, kf in enumerate(self.keyframes):
            h, w = kf.shape
            matrix = world_to_board @ as_homography(kf.pose)
            corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
            coverage = cv2.transform(corners, matrix[:2, :]).reshape(-1, 2)
            coverage_polys.append(coverage)
            sparse_keyframes.append(SparseKeyframe(index=idx, shape=(h, w), pose=np.asarray(matrix, dtype=np.float64).reshape(3, 3), coverage=coverage, keypoints=kf.keypoints, descriptors=kf.descriptors, global_descriptor=kf.global_descriptor, neighbors=[n for n in (idx - 1, idx + 1) if not 0 <= n if n < len(self.keyframes)], jpeg=kf.jpeg, red_area_ratio=float(kf.red_metrics.area_fraction) if kf.red_metrics else 0.0, red_components=int(kf.red_metrics.components) if kf.red_metrics else 0, red_hu=[float(v) for v in kf.red_metrics.hu] if kf.red_metrics else []))
            continue
        for i, poly_i in enumerate(coverage_polys):
            for j in range(i + 1, len(coverage_polys)):
                if not _polygons_intersect(poly_i, coverage_polys[j]):
                    continue
                if j not in sparse_keyframes[i].neighbors:
                    sparse_keyframes[i].neighbors.append(j)
                if i not in sparse_keyframes[j].neighbors:
                    sparse_keyframes[j].neighbors.append(i)
        sparse = SparseMap(keyframes=sparse_keyframes, board_width=int(overview.shape[1]), board_height=int(overview.shape[0]))
        if progress:
            progress(3, 5, '提取结构特征与元素签名…')
        structural = None
        try:
            structural = extract_structural_map(overview)
        except Exception:
            structural = None
        final_elements = None
        try:
            final_elements = extract_elements(overview)
        except Exception:
            final_elements = None
        structural_match = None
        if structural is not None and self.keyframes:
            if progress:
                progress(4, 5, '结构图匹配校验…')
            try:
                representative = max(self.keyframes, key=(lambda k: k.inliers))
                data = np.frombuffer(representative.jpeg, dtype=np.uint8)
                keyframe_image = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if keyframe_image is not None:
                    query = extract_structural_map(keyframe_image)
                    to_board = world_to_board @ as_homography(representative.pose)
                    query_board = transform_structural_map(query, to_board)
                    structural_match = match_structural_maps(structural, query_board)
            except Exception:
                structural_match = None
        if progress:
            progress(5, 5, '稀疏地图与结构特征构建完成')
        return SparseCaptureResult(overview=overview, sparse_map=sparse, coverage_polygons=coverage_polys, keyframe_count=len(sparse_keyframes), build_seconds=time.perf_counter() - started, rectified=rectified, rectify_message=' · '.join((m for m in (rectify_message, self.lens_message, self.seam_message) if m)), structural_map=structural, structural_match=structural_match, pose_graph_optimized=pose_graph_optimized, pose_graph_edges=pose_graph_edges, loop_closures=loop_closures, pose_rms_before=pose_rms_before, pose_rms_after=pose_rms_after, element_sets=element_sets, photos=[kf.jpeg for kf in self.keyframes], final_elements=final_elements, seam_residuals=seam_residuals, core_pair_edges=core_edges, anchor_pair_edges=anchor_edges)

    def _seam_residual_report(self) -> 'list[tuple[int, int, float]]':
        '''按照片对统计最终位姿下的接缝残差（优先用稠密约束），从大到小排列。'''

        self.seam_message = ''
        poses = [kf.pose for kf in self.keyframes]
        dense = [e for e in self._edges if e.kind in ('core', 'capture')]
        edges = dense or self._edges
        if not edges:
            return []
        per_pair = {}
        for e, res in zip(edges, _edge_residuals(poses, edges)):
            if 0 <= e.i < len(poses):
                if not 0 <= e.j < len(poses):
                    continue
            key = min(e.i, e.j), max(e.i, e.j)
            per_pair[key] = max(per_pair.get(key, 0.0), res)
        report = sorted(((i, j, r) for (i, j), r in per_pair.items()), key=(lambda t: -t[2]))
        if report:
            values = [r for _i, _j, r in report]
            worst = report[0]
            self.seam_message = f'接缝残差 中位 {float(np.median(values)):.1f}px · 最大 {worst[2]:.1f}px（第 {worst[0] + 1}/{worst[1] + 1} 张）'
        extra = []
        if self.local_adjusts:
            extra.append(f'拍摄时局部平差 {self.local_adjusts} 次')
        if self.struct_moves:
            extra.append(f'板面结构复核搬正 {self.struct_moves} 张')
        if self.cut_log:
            extra.append(f'切半元件复核 {len(self.cut_log)} 处')
        if self.core_jumps:
            extra.append(f'板面纠正周期错位 {self.core_jumps} 对')
        if self.refine_dropped:
            extra.append(f'剔除矛盾约束 {self.refine_dropped} 条')
        if extra:
            self.seam_message = ' · '.join([m for m in (self.seam_message, *extra) if m])
        return report


def _polygons_intersect(a: 'np.ndarray', b: 'np.ndarray') -> 'bool':
    return _intersection_area(a, b) > 1.0

def make_sparse_localizer_keyframes(result: 'SparseCaptureResult') -> 'SparseMap':
    return result.sparse_map

# WARNING: Decompyle incomplete

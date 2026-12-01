'''红色检测区域：精准取样 + 灰度对比打分（原图分辨率）。

取样（每次记参考画面时做一次）：
1. 红框存在电路板地图（板坐标）上，用参考画面那一刻的位姿换算到画面上，得到真实四边形（不取外接矩形）；
2. 位姿本身有几到十几像素误差：把地图上这个元件（黄框 + 两个红框 + 周围一圈）的图案按位姿变换到画面尺度，
   在参考画面里附近 ±search 像素内做归一化互相关匹配，求出亚像素偏移，把红框校正到焊盘的真实位置；
3. 两个红框的掩码互不重叠，各自只统计自己框里的像素；参考画面在这里保存一份原图分辨率的灰度小块。

对比（每帧）：
1. 当前画面已按整体位移对齐到参考画面，按取样位置直接截取原图分辨率灰度小块；
2. 亮度增益 = 红框以外的周围像素 当前 / 参考 的中位数之比（整体变亮变暗、自动曝光不影响）；
3. 每个像素和参考比，只允许 ±1 原图像素错位（参考 3×3 邻域亮暗范围），超出阈值 = 变化；
   “按比例变暗、纹理不变”的像素当阴影去掉；孤立小点当噪声去掉；
4. 分数 = 红框里变化像素占红框面积的百分比（0~100）；另算一个零均值归一化互相关（NCC，光照无关）。
只有表笔尖落在红框里时才对这个元件做这一步（确认），平时不算，省资源。
'''

from __future__ import annotations
import math
from dataclasses import dataclass, field
import cv2
import numpy as np
from pcb_ar.core.geo import BBox
_K3 = np.ones((3, 3), np.uint8)

@dataclass
class RegionConfig:
    search_frac: 'float' = 0.02
    search_min_px: 'int' = 16
    template_margin_frac: 'float' = 0.3
    template_margin_min_px: 'int' = 10
    match_min: 'float' = 0.45
    template_std_min: 'float' = 4.0
    gray_floor: 'float' = 28.0
    noise_k: 'float' = 5.0
    speck_px: 'int' = 4
    ring_frac: 'float' = 0.35
    ring_min_px: 'int' = 3
    shadow_ratio_min: 'float' = 0.4
    shadow_ratio_max: 'float' = 1.05
    shadow_ncc_min: 'float' = 0.6
    shadow_texture_std: 'float' = 6.0
    smooth_frames: 'int' = 3

@dataclass
class RegionSample:
    '''一个元件的取样（参考画面坐标，原图分辨率）。'''

    cid: 'str'
    lr: 'bool'
    roi: 'tuple[int, int, int, int]'
    ref: 'np.ndarray'
    masks: 'list[np.ndarray]'
    rings: 'list[np.ndarray]'
    mid: 'np.ndarray'
    body: 'np.ndarray'
    context: 'np.ndarray'
    quads: 'list[np.ndarray]'
    offset: 'tuple[float, float]' = (0.0, 0.0)
    match: 'float' = 0.0
    refined: 'bool' = False
    history: 'list[list[float]]' = field(default_factory=(lambda: [[], []]))

def _quad(m: 'np.ndarray', b: 'BBox') -> 'np.ndarray':
    pts = np.float64([[b.x, b.y], [b.x + b.w, b.y], [b.x + b.w, b.y + b.h], [b.x, b.y + b.h]])
    den = m[(2, 0)] * pts[:, 0] + m[(2, 1)] * pts[:, 1] + m[(2, 2)]
    x = (m[(0, 0)] * pts[:, 0] + m[(0, 1)] * pts[:, 1] + m[(0, 2)]) / den
    y = (m[(1, 0)] * pts[:, 0] + m[(1, 1)] * pts[:, 1] + m[(1, 2)]) / den
    return np.stack([x, y], axis=1)

def _fill(shape: 'tuple[int, int]', quad: 'np.ndarray', origin: 'tuple[int, int]') -> 'np.ndarray':
    mask = np.zeros(shape, np.uint8)
    pts = np.round((quad - np.float64(origin)) * 16.0).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts], 1, lineType=cv2.LINE_8, shift=4)
    return mask > 0

def _subpixel(res: 'np.ndarray', x: 'int', y: 'int') -> 'tuple[float, float]':
    '''相关峰附近抛物线拟合，求亚像素位置。'''

    def fit(a, b, c):
        den = a - 2 * b + c
        if abs(den) < 1e-9:
            return 0.0
        return 0.5 * (a - c) / den

    h, w = res.shape
    sx = fit(res[y, x - 1], res[y, x], res[y, x + 1]) if 0 < x < w - 1 else 0.0
    sy = fit(res[y - 1, x], res[y, x], res[y + 1, x]) if 0 < y < h - 1 else 0.0
    return x + max(-0.5, min(0.5, sx)), y + max(-0.5, min(0.5, sy))

def refine_offset(ref_gray: 'np.ndarray', board_gray: 'np.ndarray', pose: 'np.ndarray', region: 'tuple[float, float, float, float]', search: 'int', cfg: 'RegionConfig') -> 'tuple[float, float, float]':
    '''把地图上 region（画面坐标外接框）对应的图案按位姿变到画面尺度，在参考画面里 ±search 内找最相似的位置。
    返回 (dx, dy, 相关系数)；不可靠时 (0, 0, 相关系数)。'''

    h, w = ref_gray.shape
    x0, y0, x1, y1 = int(math.floor(region[0])), int(math.floor(region[1])), int(math.ceil(region[2])), int(math.ceil(region[3]))
    tw, th = x1 - x0, y1 - y0
    if tw < 8 or th < 8:
        return (0.0, 0.0, 0.0)
    t = np.float64([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ pose
    tmpl = cv2.warpPerspective(board_gray, t, (tw, th), flags=cv2.INTER_AREA, borderValue=0)
    sx0, sy0 = max(0, x0 - search), max(0, y0 - search)
    sx1, sy1 = min(w, x1 + search), min(h, y1 + search)
    area = ref_gray[sy0:sy1, sx0:sx1]
    if area.shape[0] < th or area.shape[1] < tw:
        return (0.0, 0.0, 0.0)
    tmpl = cv2.GaussianBlur(tmpl.astype(np.float32), (3, 3), 0)
    if float(tmpl.std()) < cfg.template_std_min:
        return (0.0, 0.0, 0.0)
    area = cv2.GaussianBlur(area.astype(np.float32), (3, 3), 0)
    res = cv2.matchTemplate(area, tmpl, cv2.TM_CCOEFF_NORMED)
    _mn, best, _lmn, (bx, by) = cv2.minMaxLoc(res)
    rh, rw = res.shape
    if best < cfg.match_min or bx <= 0 or by <= 0 or bx >= rw - 1 or by >= rh - 1:
        return 0.0, 0.0, float(best)
    fx, fy = _subpixel(res, bx, by)
    return fx - (x0 - sx0), fy - (y0 - sy0), float(best)

def build_sample(cid: 'str', yellow: 'BBox', reds: 'list[BBox]', pose: 'np.ndarray', ref_gray: 'np.ndarray', board_gray: 'np.ndarray | None', cfg: 'RegionConfig') -> 'RegionSample | None':
    '''pose：板 → 原图画面（3×3，参考画面那几帧的平均位姿）；ref_gray：原图分辨率参考灰度。'''

    h, w = ref_gray.shape
    qy, qa, qb = _quad(pose, yellow), _quad(pose, reds[0]), _quad(pose, reds[1])
    ca, cb = qa.mean(axis=0), qb.mean(axis=0)
    lr = abs(ca[0] - cb[0]) >= abs(ca[1] - cb[1])
    if not lr or not ca[0] > cb[0]:
        if not lr:
            if ca[1] > cb[1]:
                qa, qb = qb, qa
    allq = np.concatenate([qy, qa, qb])
    ux0, uy0 = allq.min(axis=0)
    ux1, uy1 = allq.max(axis=0)
    if ux0 < 0 or uy0 < 0 or ux1 > w or uy1 > h:
        return
    offset, match, refined = (0.0, 0.0), 0.0, False
    if board_gray is not None:
        span = max(ux1 - ux0, uy1 - uy0)
        mg = max(cfg.template_margin_min_px, cfg.template_margin_frac * span)
        search = int(max(cfg.search_min_px, cfg.search_frac * w))
        dx, dy, match = refine_offset(ref_gray, board_gray, pose, (ux0 - mg, uy0 - mg, ux1 + mg, uy1 + mg), search, cfg)
        if dx or dy:
            offset, refined = (dx, dy), True
            qy, qa, qb = qy + offset, qa + offset, qb + offset
            allq = allq + offset
            ux0, uy0 = allq.min(axis=0)
            ux1, uy1 = allq.max(axis=0)
    short = min(float(np.ptp(qa[:, 0])), float(np.ptp(qa[:, 1])), float(np.ptp(qb[:, 0])), float(np.ptp(qb[:, 1])))
    if short < 2.0:
        return
    ring = int(max(cfg.ring_min_px, math.ceil(cfg.ring_frac * short)))
    pad = ring + 2
    x0, y0 = int(max(0, math.floor(ux0) - pad)), int(max(0, math.floor(uy0) - pad))
    x1, y1 = int(min(w, math.ceil(ux1) + pad)), int(min(h, math.ceil(uy1) + pad))
    shape = y1 - y0, x1 - x0
    origin = x0, y0
    ma, mb = _fill(shape, qa, origin), _fill(shape, qb, origin)
    both = ma & mb
    ma &= ~both
    mb &= ~both
    if not (ma.any() and mb.any()):
        return
    body = _fill(shape, qy, origin)
    k = np.ones((2 * ring + 1, 2 * ring + 1), np.uint8)
    reds_u8 = (ma | mb).astype(np.uint8)
    rings = [(cv2.dilate(m.astype(np.uint8), k) > 0) & ~(ma | mb) for m in (ma, mb)]
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    if lr:
        between = (xx > qa[:, 0].max() - x0) & (xx < qb[:, 0].min() - x0)
    else:
        between = (yy > qa[:, 1].max() - y0) & (yy < qb[:, 1].min() - y0)
    mid = body & between & ~(ma | mb)
    context = cv2.dilate(reds_u8, _K3) == 0
    ref = ref_gray[y0:y1, x0:x1].astype(np.float32)
    return RegionSample(cid, bool(lr), (x0, y0, x1, y1), ref, [ma, mb], rings, mid, body, context, [qa, qb], offset, match, refined)

def _shadow_like(cur: 'np.ndarray', ref: 'np.ndarray', cfg: 'RegionConfig') -> 'np.ndarray':
    '''灰度阴影：亮度按比例变暗 / 略变亮，且局部纹理和参考一致；纯平区域不当阴影。'''

    level = (cur + 4.0) / (ref + 4.0)
    k = (5, 5)
    mc, mr = cv2.blur(cur, k), cv2.blur(ref, k)
    vc = np.maximum(cv2.blur(cur * cur, k) - mc * mc, 0.0)
    vr = np.maximum(cv2.blur(ref * ref, k) - mr * mr, 0.0)
    ncc = (cv2.blur(cur * ref, k) - mc * mr) / np.sqrt(vc * vr + 1e-6)
    t2 = cfg.shadow_texture_std ** 2
    return (level >= cfg.shadow_ratio_min) & (level <= cfg.shadow_ratio_max) & (vc >= t2) & (vr >= t2) & (ncc >= cfg.shadow_ncc_min)

@dataclass
class RegionScore:
    raw: 'list[float]'
    smooth: 'list[float]'
    ring: 'list[float]'
    mid: 'float'
    body: 'float'
    gain: 'float'
    changed: 'np.ndarray | None' = None
    ncc: 'list[float]' = field(default_factory=(lambda: [1.0, 1.0]))

fill_quad = _fill

def _ncc(a: 'np.ndarray', b: 'np.ndarray') -> 'float':
    '''零均值归一化互相关：整体变亮变暗不影响；表笔压上去纹理变了就明显下降。'''

    if a.size < 4:
        return 1.0
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    if den < 1e-6:
        return 1.0
    return float((a * b).sum()) / den

def score_sample(s: 'RegionSample', cur_img: 'np.ndarray', d: 'tuple[float, float]', noise: 'float', cfg: 'RegionConfig'):
    '''cur_img：当前原图（BGR 或灰度，只截取这个元件的小块转灰度）；d：当前画面相对参考画面的整体位移（原图像素）。
    画面外返回 None。'''

    h, w = cur_img.shape[:2]
    ox, oy = int(round(d[0])), int(round(d[1]))
    x0, y0, x1, y1 = s.roi
    if x0 + ox < 0 or y0 + oy < 0 or x1 + ox > w or y1 + oy > h:
        return
    cur = cur_img[y0 + oy:y1 + oy, x0 + ox:x1 + ox]
    if cur.ndim == 3:
        cur = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
    cur = cur.astype(np.float32)
    ref = s.ref
    ctx = s.context
    if ctx.any():
        gain = (float(np.median(cur[ctx])) + 1.0) / (float(np.median(ref[ctx])) + 1.0)
    else:
        gain = 1.0
    gain = min(1.4, max(0.7, gain))
    refg = ref * gain
    hi = cv2.dilate(refg, _K3)
    lo = cv2.erode(refg, _K3)
    diff = np.maximum(np.maximum(cur - hi, lo - cur), 0.0)
    thr = max(cfg.gray_floor, cfg.noise_k * noise)
    changed = diff > thr
    if changed.any():
        changed &= ~_shadow_like(cur, refg, cfg)
    if changed.any() and cfg.speck_px > 1:
        u8 = changed.astype(np.uint8)
        n, labels, stats, _c = cv2.connectedComponentsWithStats(u8, connectivity=8)
        tiny = stats[:, cv2.CC_STAT_AREA] < cfg.speck_px
        tiny[0] = False
        if tiny.any():
            changed &= ~tiny[labels]
    def pct(mask):
        n = int(np.count_nonzero(mask))
        if n == 0:
            return 0.0
        return 100.0 * float(np.count_nonzero(changed & mask)) / n

    raw = [pct(m) for m in s.masks]
    smooth = []
    for i, v in enumerate(raw):
        hist = s.history[i]
        hist.append(v)
        del hist[:-cfg.smooth_frames]
        smooth.append(min(v, float(np.median(hist))))
    ncc = [_ncc(cur[m], refg[m]) for m in s.masks]
    return RegionScore(raw, smooth, [pct(r) for r in s.rings], pct(s.mid), pct(s.body), gain, changed, ncc)


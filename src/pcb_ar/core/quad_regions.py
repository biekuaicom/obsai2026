'''元件四边形：黑色本体 + 四周白色引脚，统一用于拍照锁定、最终拼接和工作模式 AR。

检测（单张 640x480 约 50ms）
--------------------------
1. 本体层：彩色阻焊板上“黑色”本体常常和板面一样亮，区别在色度——本体是中性灰。
   取中性色里偏暗的一档，再按亮度直方图的几个峰各取一档（不同型号灰度不同，
   引脚阴影、金属散热片不连进来）；板面本身接近中性时退回按亮度取暗色。
   本体上的白色字符、图案在外轮廓里面，只取外轮廓，所以文字不影响形状。
2. 多半径开运算削掉伸出的引脚阴影；外轮廓的最小外接旋转矩形，矩形填充率、
   凸包实心度都要高，排除圆形（孔、圆焊盘）。
3. 周围一圈颜色均匀、且不是本体色：本体是从板面上“凸出来”的独立块。
4. 引脚：本体每条边外侧一条带子里数亮色（银白焊锡）块的个数，
   得到 (长边引脚, 长边引脚, 短边引脚, 短边引脚)。
5. 碰到画面边缘的块标为 cut：只拍到一半的元件绝不当作完整元件用，
   不参与匹配、不当锚点。

四边形本身就是板面上的“二维码”：尺寸、长宽比、四边引脚数、本体上的字符
组合起来，相邻几块之间的相对位置也是确定的，所以几块四边形就能定位。

匹配（match_quads）：每对相容的四边形（长宽比、引脚数、尺寸比相近）给出一个
相似变换假设（长轴方向有 180° 歧义，近似正方形再加 90°），用全部四边形的中心
给假设打分；最高分必须明显高于“另一处”的最高分（周期排列的同型号芯片），
再用匹配上的中心 + 四角做最小二乘精修。
'''

from __future__ import annotations
import difflib
import math
from dataclasses import dataclass, field
import cv2
import numpy as np

@dataclass
class QuadConfig:
    max_width: 'int' = 720
    board_chroma_min: 'float' = 12.0
    neutral_ratio: 'float' = 0.35
    neutral_min: 'float' = 5.0
    neutral_max: 'float' = 14.0
    body_band: 'float' = 28.0
    max_bands: 'int' = 3
    dark_ratio: 'float' = 0.55
    dark_max: 'int' = 95
    min_area_frac: 'float' = 0.0014
    max_area_frac: 'float' = 0.25
    min_short_px: 'float' = 12.0
    max_aspect: 'float' = 6.0
    min_rectangularity: 'float' = 0.7
    min_solidity: 'float' = 0.8
    max_circle_fill: 'float' = 0.72
    min_dark_fill: 'float' = 0.55
    max_ring_dark: 'float' = 0.35
    max_ring_spread: 'float' = 38.0
    border_margin: 'int' = 4
    open_radii: 'tuple[int, ...]' = (2, 5)
    pin_depth: 'float' = 0.3
    bright_min: 'int' = 150
    bright_delta: 'int' = 45
    pin_max_sat: 'int' = 110
    pin_fill: 'float' = 0.5

@dataclass
class Quad:
    center: 'np.ndarray'
    size: 'tuple[float, float]'
    angle: 'float'
    corners: 'np.ndarray'
    pins: 'tuple[int, int, int, int]' = (0, 0, 0, 0)
    dark_fill: 'float' = 0.0
    rectangularity: 'float' = 0.0
    cut: 'bool' = False
    text: 'str' = ''
    @property
    def long(self) -> 'float':
        return float(self.size[0])

    @property
    def short(self) -> 'float':
        return float(self.size[1])

    @property
    def aspect(self) -> 'float':
        return float(self.size[0] / max(self.size[1], 1e-6))

    @property
    def pin_total(self) -> 'int':
        return int(sum(self.pins))

    @property
    def is_component(self) -> 'bool':
        '''有引脚的黑块几乎一定是元件；没引脚但形状很规整的也算（钽电容、底部焊盘器件）。'''

        return not self.cut and (self.pin_total >= 2 or self.rectangularity >= 0.9 and self.dark_fill >= 0.7)

    def signature(self) -> 'tuple[int, int, int]':
        '''(长边引脚对, 短边引脚对, 长宽比档)：与方向无关。'''

        lp = tuple(sorted(self.pins[:2]))
        sp = tuple(sorted(self.pins[2:]))
        return lp[0] * 64 + lp[1], sp[0] * 64 + sp[1], int(round(math.log(self.aspect) / 0.18))

    def bbox(self) -> 'tuple[float, float, float, float]':
        x0, y0 = self.corners.min(axis=0)
        x1, y1 = self.corners.max(axis=0)
        return float(x0), float(y0), float(x1 - x0), float(y1 - y0)


@dataclass
class QuadMatch:
    matrix: 'np.ndarray'
    pairs: 'list[tuple[int, int]]' = field(default_factory=list)
    inliers: 'int' = 0
    rms: 'float' = 0.0
    second: 'int' = 0

def _ordered_box(rect) -> 'tuple[np.ndarray, float, float, float]':
    (cx, cy), (w, h), ang = rect
    pts = cv2.boxPoints(rect).astype(np.float64)
    if w >= h:
        long_, short = float(w), float(h)
        theta = math.radians(ang)
    else:
        long_, short = float(h), float(w)
        theta = math.radians(ang + 90.0)
    theta = theta % math.pi
    return pts, long_, short, theta

def _pin_profile(strip: 'np.ndarray', fill: 'float') -> 'int':
    '''strip：引脚带的亮色掩码（行 = 离开本体的深度，列 = 沿边方向）。返回亮块个数。'''

    if strip.size == 0 or strip.shape[1] < 3:
        return 0
    raw = strip.mean(axis=0)
    prof = np.convolve(raw, np.ones(3) / 3.0, mode='same')
    peak = float(np.percentile(prof, 95))
    if peak < 0.15:
        return 0
    on = prof >= max(0.12, fill * peak)
    if on.mean() > 0.85:
        return 0
    runs = []
    length = 0
    for v in on:
        if v:
            length += 1
        else:
            if not length:
                continue
            runs.append(length)
            length = 0
    if length:
        runs.append(length)
    min_run = max(2, int(0.02 * strip.shape[1]))
    runs = [r for r in runs if r >= min_run]
    if not runs:
        return 0
    typical = float(np.max(runs)) if len(runs) <= 2 else float(np.median(runs))
    return int(sum((1 for r in runs if r >= 0.5 * typical)))

def _layers(bgr: 'np.ndarray', cfg: "'QuadConfig'") -> 'tuple[np.ndarray, np.ndarray, np.ndarray]':
    '''(本体层, 亮色引脚层, 亮度)。

    彩色阻焊板（绿/蓝/红）上，“黑色”元件本体在显微镜光照下常常和板面一样亮，
    区别在颜色：本体是中性灰（色度≈0），板面有明显色度。所以先看板面色度：
    够鲜艳时本体 = 中性色里偏暗的一档（与白色丝印/引脚用 Otsu 分开）；
    板面本身接近中性时（灰/黑底板）退回按亮度取暗色。
    '''

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[(..., 0)]
    a = lab[(..., 1)].astype(np.int16) - 128
    b = lab[(..., 2)].astype(np.int16) - 128
    chroma = np.sqrt((a * a + b * b).astype(np.float32))
    board_c = float(np.percentile(chroma, 70))
    if board_c >= cfg.board_chroma_min:
        c_t = float(np.clip(cfg.neutral_ratio * board_c, cfg.neutral_min, cfg.neutral_max))
        neutral = chroma < c_t
        vals = L[neutral]
        split = 255.0
        if vals.size >= 64:
            otsu, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            split = float(otsu)
            if split < float(np.median(vals)) + 12:
                split = max(split, float(np.percentile(vals, 90)) + 1)
        base = neutral & (L < split)
        bodies = [base.astype(np.uint8)]
        lv = L[base]
        if lv.size >= 64:
            hist = np.bincount((lv // 4).astype(np.int64), minlength=64).astype(np.float64)
            hist = np.convolve(hist, np.ones(3), mode='same')
            peaks = []
            for i in np.argsort(-hist):
                if hist[i] < 0.15 * hist.max() or len(peaks) >= cfg.max_bands:
                    break
                if all((abs(int(i) - p) >= 5 for p in peaks)):
                    peaks.append(int(i))
            Lf = L.astype(np.float32)
            for p in peaks:
                bodies.append((base & (np.abs(Lf - (4.0 * p + 2.0)) <= cfg.body_band)).astype(np.uint8))
        bright = ((L >= max(split, float(np.median(L)) + 20)) & (chroma < 2.5 * c_t)).astype(np.uint8)
        return bodies, bright, L
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    val, sat = hsv[(..., 2)], hsv[(..., 1)]
    board_v = float(np.median(val))
    dark_t = min(float(cfg.dark_max), cfg.dark_ratio * board_v)
    body = (val < dark_t).astype(np.uint8)
    bright_t = max(float(cfg.bright_min), board_v + cfg.bright_delta)
    bright = ((val >= bright_t) & (sat <= cfg.pin_max_sat)).astype(np.uint8)
    return [body], bright, val

def detect_quads(image: 'np.ndarray', config: 'QuadConfig | None'=None) -> 'list[Quad]':
    cfg = config or QuadConfig()
    if image is None or image.size == 0:
        return []
    bgr = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if cfg.max_width and bgr.shape[1] > cfg.max_width:
        f = cfg.max_width / float(bgr.shape[1])
        small = cv2.resize(bgr, (cfg.max_width, max(1, int(round(bgr.shape[0] * f)))), interpolation=cv2.INTER_AREA)
        sub = QuadConfig(**{**cfg.__dict__, 'max_width': 0})
        qs = detect_quads(small, sub)
        k = 1.0 / f
        for q in qs:
            q.center = q.center * k
            q.corners = q.corners * k
            q.size = q.size[0] * k, q.size[1] * k
        return qs
    H, W = bgr.shape[:2]
    bodies, bright, val = _layers(bgr, cfg)
    k3 = np.ones((3, 3), np.uint8)
    out = []
    unit = max(1.0, min(H, W) / 480.0)
    for raw in bodies:
        for radius in cfg.open_radii:
            r = max(1, int(round(radius * unit)))
            disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
            dark = cv2.morphologyEx(raw, cv2.MORPH_OPEN, disc)
            dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, k3)
            out.extend(_quads_from_mask(dark, bright, val, cfg))
    out.sort(key=(lambda q: -(q.rectangularity * q.dark_fill + 0.02 * min(q.pin_total, 10))))
    kept = []
    for q in out:
        if any((np.linalg.norm(q.center - k.center) < 0.5 * min(q.short, k.short) or _inside(q.center, k) or _inside(k.center, q) for k in kept)):
            continue
        kept.append(q)
    return kept

def _inside(point: 'np.ndarray', quad: 'Quad') -> 'bool':
    return cv2.pointPolygonTest(quad.corners.astype(np.float32).reshape(-1, 1, 2), (float(point[0]), float(point[1])), False) >= 0

def _quads_from_mask(dark: 'np.ndarray', bright: 'np.ndarray', val: 'np.ndarray', cfg: "'QuadConfig'") -> 'list[Quad]':
    H, W = dark.shape[:2]
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_img = float(H * W)
    out = []
    m = int(cfg.border_margin)
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < cfg.min_area_frac * area_img or area > cfg.max_area_frac * area_img:
            continue
        rect = cv2.minAreaRect(c)
        pts, long_, short, theta = _ordered_box(rect)
        if short < cfg.min_short_px or long_ / max(short, 1e-6) > cfg.max_aspect:
            continue
        rectangularity = area / max(long_ * short, 1e-6)
        if rectangularity < cfg.min_rectangularity:
            continue
        _cc, radius = cv2.minEnclosingCircle(c)
        if area / max(math.pi * radius * radius, 1e-6) > cfg.max_circle_fill:
            continue
        hull = cv2.convexHull(c)
        solidity = area / max(float(cv2.contourArea(hull)), 1e-6)
        if solidity < cfg.min_solidity:
            continue
        x, y, w, h = cv2.boundingRect(c)
        cut = x <= m or y <= m or x + w >= W - m or y + h >= H - m
        depth = max(3.0, cfg.pin_depth * short)
        cx, cy = rect[0]
        out_w = int(math.ceil(long_ + 2 * depth + 4))
        out_h = int(math.ceil(short + 2 * depth + 4))
        rot = cv2.getRotationMatrix2D((cx, cy), math.degrees(theta), 1.0)
        rot[(0, 2)] += out_w / 2.0 - cx
        rot[(1, 2)] += out_h / 2.0 - cy
        half = 0.5 * math.hypot(out_w, out_h) + 2
        x0, y0 = max(0, int(cx - half)), max(0, int(cy - half))
        x1, y1 = min(W, int(cx + half) + 1), min(H, int(cy + half) + 1)
        rr = rot.copy()
        rr[:, 2] += rr[:, :2] @ np.float64([x0, y0])
        size = out_w, out_h
        d_loc = cv2.warpAffine(dark[y0:y1, x0:x1], rr, size, flags=cv2.INTER_NEAREST, borderValue=0)
        b_loc = cv2.warpAffine(bright[y0:y1, x0:x1], rr, size, flags=cv2.INTER_NEAREST, borderValue=0)
        v_loc = cv2.warpAffine(val[y0:y1, x0:x1], rr, size, flags=cv2.INTER_LINEAR, borderValue=0)
        valid = cv2.warpAffine(np.ones((y1 - y0, x1 - x0), np.uint8), rr, size, flags=cv2.INTER_NEAREST, borderValue=0)
        bx0 = int(round(out_w / 2.0 - long_ / 2.0))
        bx1 = int(round(out_w / 2.0 + long_ / 2.0))
        by0 = int(round(out_h / 2.0 - short / 2.0))
        by1 = int(round(out_h / 2.0 + short / 2.0))
        body = d_loc[by0:by1, bx0:bx1]
        if body.size == 0:
            continue
        dark_fill = float(body.mean())
        if dark_fill < cfg.min_dark_fill:
            continue
        g = max(2, int(round(0.12 * short)))
        ring = np.zeros_like(d_loc)
        ring[max(0, by0 - g):by1 + g, max(0, bx0 - g):bx1 + g] = 1
        ring[by0:by1, bx0:bx1] = 0
        ring &= valid
        if ring.sum() < 8:
            continue
        ring_dark = float(d_loc[ring > 0].mean())
        if ring_dark > cfg.max_ring_dark:
            continue
        di = int(round(depth))
        s = max(1, int(round(0.08 * short)))
        strips = b_loc[max(0, by0 - di):max(0, by0 - 1), bx0 + s:bx1 - s], b_loc[by1 + 1:by1 + di, bx0 + s:bx1 - s][::-1], b_loc[by0 + s:by1 - s, max(0, bx0 - di):max(0, bx0 - 1)].T, b_loc[by0 + s:by1 - s, bx1 + 1:bx1 + di].T[::-1]
        pins = tuple((_pin_profile(st, cfg.pin_fill) for st in strips))
        ring_vals = v_loc[ring > 0]
        if ring_vals.size >= 8:
            q1, q3 = np.percentile(ring_vals, [25, 75])
            if q3 - q1 > cfg.max_ring_spread and sum(pins) < 2:
                continue
        local = np.float64([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]])
        inv = cv2.invertAffineTransform(rot)
        corners = local @ inv[:, :2].T + inv[:, 2]
        mc = m + 2
        cut = cut or bool(corners[:, 0].min() < mc or corners[:, 1].min() < mc or corners[:, 0].max() > W - mc or corners[:, 1].max() > H - mc)
        out.append(Quad(center=np.float64([cx, cy]), size=(float(long_), float(short)), angle=float(theta), corners=corners, pins=(int(pins[0]), int(pins[1]), int(pins[2]), int(pins[3])), dark_fill=dark_fill, rectangularity=float(rectangularity), cut=bool(cut)))
        continue
    return out

def _compatible(a: 'Quad', b: 'Quad', scale: 'float', size_tol: 'float', pin_tol: 'int') -> 'bool':
    if abs(math.log(max(b.aspect, 1e-6) / max(a.aspect, 1e-6))) > 0.25:
        return False
    s_long = b.long / max(a.long, 1e-6)
    s_short = b.short / max(a.short, 1e-6)
    if abs(math.log(s_long / scale)) > size_tol or abs(math.log(s_short / scale)) > size_tol:
        return False
    la, lb = sorted(a.pins[:2]), sorted(b.pins[:2])
    sa, sb = sorted(a.pins[2:]), sorted(b.pins[2:])
    if any((abs(x - y) > pin_tol for x, y in zip(la + sa, lb + sb))):
        return False
    if a.text and b.text and difflib.SequenceMatcher(None, a.text, b.text).ratio() < 0.5:
        return False
    return True

def _similarity(theta: 'float', s: 'float', src: 'np.ndarray', dst: 'np.ndarray') -> 'np.ndarray':
    c, n = s * math.cos(theta), s * math.sin(theta)
    t = dst - np.array([c * src[0] - n * src[1], n * src[0] + c * src[1]])
    return np.array([[c, -n, t[0]], [n, c, t[1]]], dtype=np.float64)

def match_quads(query: 'list[Quad]', ref: 'list[Quad]', *, prior: 'np.ndarray | None'=None, scale_range: 'tuple[float, float]'=(0.75, 1.33), size_tol: 'float'=0.2, pin_tol: 'int'=1, min_quads: 'int'=3, center_tol: 'float | None'=None, prior_tol: 'float'=16.0) -> 'QuadMatch | None':
    '''query 中的四边形 → ref 中的四边形，返回相似变换（query → ref）。

    prior：已知的大致变换（2x3 或 3x3，query → ref），给定时只考虑与它相近的假设，
    两块四边形就够（拼接复核时用）。
    '''

    q = [x for x in query if not x.cut]
    r = [x for x in ref if not x.cut]
    if not q or not r:
        return
    if prior is not None:
        min_quads = min(min_quads, 2)
    if len(q) < min_quads or len(r) < min_quads:
        return
    qc = np.array([x.center for x in q])
    rc = np.array([x.center for x in r])
    r_short = np.array([x.short for x in r])
    hyps = []
    prior_m = None
    if prior is not None:
        pm = np.asarray(prior, dtype=np.float64)
        prior_m = pm[:2, :] if pm.shape == (3, 3) else pm
        p_scale = math.hypot(prior_m[(0, 0)], prior_m[(1, 0)])
        p_theta = math.atan2(prior_m[(1, 0)], prior_m[(0, 0)])
    for i, a in enumerate(q):
        for j, b in enumerate(r):
            s = math.sqrt(b.long * b.short / max(a.long * a.short, 1e-6))
            if prior_m is not None:
                if abs(math.log(s / max(p_scale, 1e-6))) > size_tol:
                    pass
        continue
        if not scale_range[0] <= s <= scale_range[1]:
            pass
        continue
        if not _compatible(a, b, s, size_tol, pin_tol):
            pass
        continue
        base = b.angle - a.angle
        thetas = [base, base + math.pi]
        if a.aspect < 1.2:
            thetas += [base + math.pi / 2, base - math.pi / 2]
        for th in thetas:
            if prior_m is not None:
                d = (th - p_theta + math.pi) % (2 * math.pi) - math.pi
                if abs(d) > math.radians(12):
                    continue
            m = _similarity(th, s, a.center, b.center)
            if prior_m is not None:
                pc = prior_m[:, :2] @ a.center + prior_m[:, 2]
                if np.linalg.norm(pc - b.center) > prior_tol:
                    continue
            hyps.append(m)
        continue
        continue
    if not hyps:
        return
    tol = np.maximum(center_tol if center_tol is not None else 6.0, 0.2 * r_short)
    best_count, best_m, best_pairs = 0, None, []
    scored = []
    for m in hyps:
        proj = qc @ m[:, :2].T + m[:, 2]
        d = np.linalg.norm(proj[:, None, :] - rc[None, :, :], axis=2)
        nn = d.argmin(axis=1)
        ok = d[np.arange(len(q)), nn] <= tol[nn]
        s = math.hypot(m[(0, 0)], m[(1, 0)])
        pairs = [(i, int(nn[i])) for i in np.nonzero(ok)[0]
             if _compatible(q[i], r[int(nn[i])], s, size_tol, pin_tol)]
        if len({p[1] for p in pairs}) != len(pairs):
            seen = {}
            for i, j in pairs:
                if j not in seen or d[i, j] < d[seen[j][0], j]:
                    seen[j] = i, j
            pairs = list(seen.values())
        scored.append((len(pairs), m))
        if not len(pairs) > best_count:
            continue
        best_count, best_m, best_pairs = len(pairs), m, pairs
        continue
    if best_m is None or best_count < min_quads:
        return
    center = qc.mean(axis=0)
    bc = best_m[:, :2] @ center + best_m[:, 2]
    second = 0
    gap = max(10.0, float(np.median(r_short)))
    for count, m in scored:
        if count <= second:
            continue
        if np.linalg.norm(m[:, :2] @ center + m[:, 2] - bc) > gap:
            second = count
    if second >= best_count:
        return
    src, dst = [], []
    for i, j in best_pairs:
        a, b = q[i], r[j]
        src.append(a.center)
        dst.append(b.center)
        proj = a.corners @ best_m[:, :2].T + best_m[:, 2]
        dd = np.linalg.norm(proj[:, None, :] - b.corners[None, :, :], axis=2)
        for k in range(4):
            src.append(a.corners[k])
            dst.append(b.corners[int(dd[k].argmin())])
        continue
    src_a = np.float32(src)
    dst_a = np.float32(dst)
    refined, mask = cv2.estimateAffinePartial2D(src_a, dst_a, method=cv2.RANSAC, ransacReprojThreshold=max(3.0, 0.1 * float(np.median(r_short))))
    matrix = refined.astype(np.float64) if refined is not None else best_m
    proj = src_a @ matrix[:, :2].T.astype(np.float32) + matrix[:, 2].astype(np.float32)
    res = np.linalg.norm(proj - dst_a, axis=1)
    inl = int(mask.sum()) if mask is not None else len(src)
    return QuadMatch(matrix=matrix, pairs=best_pairs, inliers=inl, rms=float(np.sqrt(np.mean(res ** 2))), second=int(second))

def correspondences(query: 'list[Quad]', ref: 'list[Quad]', match: 'QuadMatch') -> 'tuple[np.ndarray, np.ndarray]':
    '''匹配上的四边形中心 + 四角（已按变换配好角）。'''

    q = [x for x in query if not x.cut]
    r = [x for x in ref if not x.cut]
    return quad_points([(q[i], r[j]) for i, j in match.pairs], match.matrix)

def quad_points(pairs: 'list[tuple[Quad, Quad]]', matrix: 'np.ndarray') -> 'tuple[np.ndarray, np.ndarray]':
    '''配好的四边形对 → 对应点（中心 + 四角，角按 matrix 投过去最近的配）。'''

    m = np.asarray(matrix, dtype=np.float64)
    m = m[:2, :] if m.shape == (3, 3) else m
    src, dst = [], []
    for a, b in pairs:
        src.append(a.center)
        dst.append(b.center)
        proj = a.corners @ m[:, :2].T + m[:, 2]
        dd = np.linalg.norm(proj[:, None, :] - b.corners[None, :, :], axis=2)
        for k in range(4):
            src.append(a.corners[k])
            dst.append(b.corners[int(dd[k].argmin())])
        continue
    return np.float64(src).reshape(-1, 2), np.float64(dst).reshape(-1, 2)

def refine_with_quads(live: 'list[Quad]', ref: 'list[Quad]', live_to_ref: 'np.ndarray', *, prior_tol: 'float'=12.0, max_rms: 'float'=3.0, max_shift: 'float'=8.0, max_rot_deg: 'float'=2.0, max_scale: 'float'=0.03) -> 'tuple[np.ndarray | None, list[tuple[int, int]]]':
    '''实时四边形 ↔ 关键帧里同一批四边形（已知大致变换），返回精修后的 live → ref。

    四边形中心 + 四角都是“本体轮廓”上的点，一块就能定相似变换；修正量必须很小
    （只做亚像素到几个像素的贴合），否则认为对错了块、返回 None。
    配对序号是 (live 下标, ref 下标)，都指向含 cut 的完整列表。
    '''

    pm = np.asarray(live_to_ref, dtype=np.float64)
    pm = pm[:2, :] if pm.shape == (3, 3) else pm
    m = match_quads(live, ref, prior=pm, min_quads=1, prior_tol=prior_tol)
    if m is None:
        return None, []
    full_live = [k for k, q in enumerate(live) if not q.cut]
    full_ref = [k for k, q in enumerate(ref) if not q.cut]
    pairs = [(full_live[i], full_ref[j]) for i, j in m.pairs]
    if m.rms > max_rms:
        return None, pairs
    a = m.matrix
    s0, s1 = math.hypot(pm[(0, 0)], pm[(1, 0)]), math.hypot(a[(0, 0)], a[(1, 0)])
    d_rot = (math.atan2(a[(1, 0)], a[(0, 0)]) - math.atan2(pm[(1, 0)], pm[(0, 0)]) + math.pi) % (2 * math.pi) - math.pi
    if abs(s1 / max(s0, 1e-9) - 1.0) > max_scale or abs(math.degrees(d_rot)) > max_rot_deg:
        return None, pairs
    pts = np.array([live[k].center for k, _r in pairs])
    shift = float(np.linalg.norm(pts @ a[:, :2].T + a[:, 2] - (pts @ pm[:, :2].T + pm[:, 2]), axis=1).max())
    if shift > max_shift:
        return None, pairs
    return a, pairs

def boxes_on_quads(board_to_live: 'np.ndarray', boxes: 'np.ndarray', quads: 'list[Quad]') -> 'list[tuple[int, int]]':
    '''[(框序号, 四边形序号)]：框（板坐标 x, y, w, h）投到画面后中心落在完整元件本体上。

    本体上的字符框、整颗元件的框都算有“本体支撑”；被画面边缘切断的本体不算。
    '''

    m = np.asarray(board_to_live, dtype=np.float64)
    m = m[:2, :] if m.shape == (3, 3) else m
    if boxes is None or len(boxes) == 0:
        return []
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    centers = np.stack([b[:, 0] + b[:, 2] / 2.0, b[:, 1] + b[:, 3] / 2.0], axis=1)
    proj = centers @ m[:, :2].T + m[:, 2]
    s = math.hypot(m[(0, 0)], m[(1, 0)])
    longest = np.maximum(b[:, 2], b[:, 3]) * s
    out = []
    for k, q in enumerate(quads):
        if q.cut:
            continue
        for bi in np.nonzero(longest <= 1.6 * q.long)[0]:
            if _inside(proj[bi], q):
                out.append((int(bi), k))
    return out


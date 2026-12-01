'''板面结构基元：显式的几何元素提取与“同类对同类”的组合匹配。

基元类型（全部是经典 OpenCV 算法，单张 640x480 约 50~100ms）
---------------------------------------------------------------
* HOLE   暗色圆（通孔/过孔/安装孔）：自适应阈值连通域 + 圆度；尺寸=直径。
* PAD    亮色圆（圆焊盘/焊点）：同上，极性相反。
* RECT   完整矩形（芯片本体/贴片元件/方焊盘/方块丝印）：轮廓 minAreaRect + 矩形度。
* CUT    被画面边缘切断的矩形露出来的直角（芯片只拍到一半时仍可用的角点）。
* CORNER 直角：两条线段端点相接、夹角约 90°（走线拐角、元件框角、丝印框角）。
* TEXT   文字块：MSER 小区域按行合并后的外接框（OCR 可用时也可直接替换为 OCR 框）。
* COLOR  色块：高饱和颜色（黄/橙/红/蓝/白色元件、铜色）按色相分档后的连通域。
* LINE   线段（带线宽）：LSD。线段长度会被画面截断，所以只用于校验与生成直角，不投票。

描述子：(类型, 对数尺寸, 方向, 色相)。只有同类且尺寸/方向/颜色相容的基元才能配对：
线对线、圆对圆、直角对直角、文字对文字、矩形对矩形、色块对色块。

匹配：每个相容对给出一个平移量（旋转取当前位姿的旋转），按稀有度加权投票；
票数峰值 → 内点 → 相似变换。去掉峰值附近后若还有接近一样高的第二个峰（周期图案），
判为不唯一、放弃。用线段的“线对线”支持率做独立校验。

被切元件复核（cut_component_pairs）：一张照片里完整的矩形元件投到另一张照片，
若在那张照片里被画面边缘切断，就用那张照片露出来的元件边界点与完整矩形的边做点-边对应，
残差即“切半元件与完整元件是否对齐”，对应点可直接作为平差约束。
'''

from __future__ import annotations
import math
from dataclasses import dataclass, field
import cv2
import numpy as np
HOLE, PAD, RECT, CUT, CORNER, TEXT, COLOR, LINE = range(8)
KIND_NAMES = ('hole', 'pad', 'rect', 'cut', 'corner', 'text', 'color', 'line')
_ANGLE_PERIOD = {HOLE: 0.0, PAD: 0.0, RECT: 90.0, CUT: 360.0, CORNER: 360.0, TEXT: 180.0, COLOR: 180.0, LINE: 180.0}
_KIND_WEIGHT = {HOLE: 1.0, PAD: 0.8, RECT: 2.0, CUT: 1.5, CORNER: 1.0, TEXT: 1.5, COLOR: 1.5}

@dataclass
class PrimitiveSet:
    width: 'int'
    height: 'int'
    kind: 'np.ndarray' = field(default_factory=(lambda: np.zeros(0, np.int8)))
    xy: 'np.ndarray' = field(default_factory=(lambda: np.zeros((0, 2), np.float32)))
    size: 'np.ndarray' = field(default_factory=(lambda: np.zeros((0, 2), np.float32)))
    angle: 'np.ndarray' = field(default_factory=(lambda: np.zeros(0, np.float32)))
    hue: 'np.ndarray' = field(default_factory=(lambda: np.zeros(0, np.float32)))
    rect_boxes: 'list[np.ndarray]' = field(default_factory=list)
    cut_polys: 'list[np.ndarray]' = field(default_factory=list)
    lines: 'np.ndarray' = field(default_factory=(lambda: np.zeros((0, 5), np.float32)))
    def __len__(self) -> 'int':
        return int(len(self.kind))

    def counts(self) -> 'dict[str, int]':
        out = {name: int(np.count_nonzero(self.kind == k)) for k, name in enumerate(KIND_NAMES) if k != LINE}
        out['line'] = int(len(self.lines))
        return out


@dataclass
class PrimitiveMatch:
    homography: 'np.ndarray'
    a: 'np.ndarray'
    b: 'np.ndarray'
    kinds: 'np.ndarray'
    score: 'float'
    second: 'float'
    line_support: 'float'
    explained: 'float' = 1.0

def _touches_border(x: 'int', y: 'int', w: 'int', h: 'int', width: 'int', height: 'int', m: 'int'=2) -> 'bool':
    return x <= m or y <= m or x + w >= width - m or y + h >= height - m

def _hue_of(hsv: 'np.ndarray', mask: 'np.ndarray') -> 'float':
    s = hsv[(..., 1)][mask]
    if s.size == 0 or float(np.median(s)) < 70:
        return -1.0
    h = hsv[(..., 0)][mask].astype(np.float32) * (math.pi / 90.0)
    return float(math.degrees(math.atan2(np.sin(h).mean(), np.cos(h).mean())) / 2.0 % 180.0)

def _blob_primitives(gray: 'np.ndarray', hsv: 'np.ndarray', out: 'list', rect_boxes: 'list', cut_polys: 'list') -> 'None':
    height, width = gray.shape
    local = cv2.blur(gray, (31, 31)).astype(np.int16)
    g16 = gray.astype(np.int16)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    layers = (255 - otsu, HOLE, False), (otsu, PAD, False), (((g16 < local - 14) * 255).astype(np.uint8), HOLE, True), (((g16 > local + 14) * 255).astype(np.uint8), PAD, True)
    kernel = np.ones((3, 3), np.uint8)
    seen_rects = []
    for mask, circ_kind, is_local in layers:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST if is_local else cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < 12.0 or area > 0.35 * width * height:
                pass
        continue
        x, y, w, h = cv2.boundingRect(c)
        border = _touches_border(x, y, w, h, width, height)
        perim = float(cv2.arcLength(c, True))
        if is_local:
            if not border:
                if area <= 2500.0 and perim > 0:
                    circ = 4.0 * math.pi * area / (perim * perim)
                    (cx, cy), r = cv2.minEnclosingCircle(c)
                    if circ > 0.78 and area / (math.pi * r * r + 1e-6) > 0.7 and r >= 2.0:
                        out.append((circ_kind, cx, cy, 2 * r, 2 * r, 0.0, -1.0))
                        continue
        if area < 60.0:
            continue
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
        long_, short = max(rw, rh), min(rw, rh)
        if not short < 6.0:
            if long_ > 8.0 * short:
                continue
        if not border:
            if area / (rw * rh + 1e-6) < 0.86:
                continue
            if any((abs(cx - a) < 3 and abs(cy - b) < 3 and abs(long_ - s) < 0.1 * s for a, b, s in seen_rects)):
                continue
            seen_rects.append((cx, cy, long_))
            box = cv2.boxPoints(((cx, cy), (rw, rh), ang)).astype(np.float32)
            cmask = np.zeros(gray.shape, np.uint8)
            cv2.drawContours(cmask, [c], -1, 255, -1)
            hue = _hue_of(hsv, cmask > 0)
            rect_boxes.append(box)
            theta = ang if rw >= rh else ang + 90.0
            out.append((RECT, cx, cy, long_, short, theta % 180.0, hue))
            continue
        if is_local:
            continue
        if not area >= 400.0:
            continue
        poly = cv2.approxPolyDP(c, 0.02 * perim, True).reshape(-1, 2).astype(np.float32)
        if not len(poly) < 4:
            if len(poly) > 10:
                continue
        inner = (poly[:, 0] > 3) & (poly[:, 1] > 3) & (poly[:, 0] < width - 4) & (poly[:, 1] < height - 4)
        dense = _densify(c.reshape(-1, 2).astype(np.float32))
        dk = (dense[:, 0] > 3) & (dense[:, 1] > 3) & (dense[:, 0] < width - 4) & (dense[:, 1] < height - 4)
        if int(dk.sum()) < 6:
            continue
        cut_polys.append(dense[dk])
        n = len(poly)
        for q in range(n):
            if not inner[q]:
                pass
        continue
        p0, p1, p2 = poly[q - 1], poly[q], poly[(q + 1) % n]
        u, v = p0 - p1, p2 - p1
        lu, lv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
        if not lu < 8:
            pass
        if lv < 8:
            pass
        continue
        cosang = float(np.dot(u, v) / (lu * lv))
        if abs(cosang) > 0.17:
            pass
        continue
        bis = u / lu + v / lv
        out.append((CUT, float(p1[0]), float(p1[1]), min(lu, lv), min(lu, lv), math.degrees(math.atan2(bis[1], bis[0])) % 360.0, -1.0))
        continue
        continue
        continue

def _densify(pts: 'np.ndarray', step: 'float'=3.0) -> 'np.ndarray':
    out = []
    n = len(pts)
    for q in range(n):
        a, b = pts[q], pts[(q + 1) % n]
        d = float(np.linalg.norm(b - a))
        k = max(1, int(d / step))
        t = np.arange(k, dtype=np.float32)[:, None] / k
        out.append(a + (b - a) * t)
    if out:
        return np.concatenate(out, axis=0)
    return pts

def _line_primitives(gray: 'np.ndarray', mask: 'np.ndarray | None', out: 'list', max_lines: 'int'=600):
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines, widths, _prec, _nfa = lsd.detect(cv2.GaussianBlur(gray, (3, 3), 0))
    if lines is None:
        return np.zeros((0, 5), np.float32)
    seg = lines.reshape(-1, 4).astype(np.float32)
    wid = widths.reshape(-1).astype(np.float32) if widths is not None else np.ones(len(seg), np.float32)
    length = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    keep = length >= 12.0
    if mask is not None:
        mx = np.clip(((seg[:, 0] + seg[:, 2]) / 2).astype(int), 0, mask.shape[1] - 1)
        my = np.clip(((seg[:, 1] + seg[:, 3]) / 2).astype(int), 0, mask.shape[0] - 1)
        keep &= mask[my, mx] > 0
    seg, wid, length = seg[keep], wid[keep], length[keep]
    order = np.argsort(-length)[:max_lines]
    seg, wid, length = seg[order], wid[order], length[order]
    if len(seg) >= 2:
        d = np.stack([seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]], 1) / length[:, None]
        ends = np.concatenate([seg[:, :2], seg[:, 2:]], 0)
        owner = np.concatenate([np.arange(len(seg)), np.arange(len(seg))])
        side = np.concatenate([np.zeros(len(seg), int), np.ones(len(seg), int)])
        dist = np.linalg.norm(ends[:, None, :] - ends[None, :, :], axis=2)
        qa, qb = np.nonzero(np.triu(dist <= 6.0, 1))
        sa, sb = owner[qa], owner[qb]
        ok = sa != sb
        qa, qb, sa, sb = qa[ok], qb[ok], sa[ok], sb[ok]
        cosang = np.abs(np.sum(d[sa] * d[sb], 1))
        ok = cosang < 0.17
        used = []
        for a_, b_, la, lb in zip(qa[ok], qb[ok], sa[ok], sb[ok]):
            p = (ends[a_] + ends[b_]) / 2.0
            if any((abs(p[0] - u) < 3 and abs(p[1] - v) < 3 for u, v in used)):
                continue
            used.append((float(p[0]), float(p[1])))
            ua = d[la] * (1.0 if side[a_] == 0 else -1.0)
            ub = d[lb] * (1.0 if side[b_] == 0 else -1.0)
            bis = ua + ub
            arm = float(min(length[la], length[lb]))
            out.append((CORNER, float(p[0]), float(p[1]), arm, arm, math.degrees(math.atan2(bis[1], bis[0])) % 360.0, -1.0))
    return np.concatenate([seg, wid[:, None]], 1)

def _text_primitives(gray: 'np.ndarray', mask: 'np.ndarray | None', out: 'list') -> 'None':
    height, width = gray.shape
    mser = cv2.MSER_create(delta=5, min_area=8, max_area=400)
    regions, boxes = mser.detectRegions(gray)
    if len(boxes) == 0:
        return
    m = np.zeros(gray.shape, np.uint8)
    for (x, y, w, h), reg in zip(boxes, regions):
        if 3 <= h <= 28:
            if not w <= 28:
                continue
        if w * h >= 10:
            m[reg[:, 1], reg[:, 0]] = 255
    if mask is not None:
        m &= mask
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3)))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if _touches_border(x, y, w, h, width, height):
            continue
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
        long_, short = max(rw, rh), min(rw, rh)
        if not (short < 4 or short > 30):
            if long_ < 1.8 * short or long_ > 200:
                continue
            theta = ang if rw >= rh else ang + 90.0
            out.append((TEXT, cx, cy, long_, short, theta % 180.0, -1.0))

def _color_primitives(hsv: 'np.ndarray', out: 'list') -> 'None':
    height, width = hsv.shape[:2]
    sat = (hsv[(..., 1)] > 90) & (hsv[(..., 2)] > 60)
    hbin = hsv[(..., 0)].astype(np.int32) * 12 // 180
    kernel = np.ones((5, 5), np.uint8)
    for b in range(12):
        m = ((hbin == b) & sat).astype(np.uint8) * 255
        if int(np.count_nonzero(m)) < 150:
            continue
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
        for q in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[q])
            if not area < 150:
                if area > 0.25 * width * height or _touches_border(x, y, w, h, width, height):
                    pass
        continue
        if area > 0.5 * w * h * 1.0 and w * h > 0.15 * width * height:
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == q)
        pts = np.stack([xs + x, ys + y], 1).astype(np.float32)
        (_cx, _cy), (rw, rh), ang = cv2.minAreaRect(pts)
        theta = ang if rw >= rh else ang + 90.0
        hue = float(hsv[(..., 0)][lab == q].mean())
        out.append((COLOR, float(cent[q][0]), float(cent[q][1]), math.sqrt(area), max(rw, rh) / max(1.0, min(rw, rh)), theta % 180.0, hue))
        continue
        continue

def extract_primitives(image: 'np.ndarray', board_mask: 'np.ndarray | None'=None) -> 'PrimitiveSet':
    '''提取一张照片的结构基元。board_mask（可选）限定线段/文字只取板面上的。'''

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = None
    if board_mask is not None and np.count_nonzero(board_mask) > 0.05 * board_mask.size:
        mask = cv2.dilate(board_mask.astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
    rows = []
    rect_boxes = []
    cut_polys = []
    _blob_primitives(gray, hsv, rows, rect_boxes, cut_polys)
    lines = _line_primitives(gray, mask, rows)
    _text_primitives(gray, mask, rows)
    _color_primitives(hsv, rows)
    ps = PrimitiveSet(width, height, rect_boxes=rect_boxes, cut_polys=cut_polys, lines=lines)
    if rows:
        arr = np.array(rows, np.float32)
        ps.kind = arr[:, 0].astype(np.int8)
        ps.xy = arr[:, 1:3]
        ps.size = arr[:, 3:5]
        ps.angle = arr[:, 5]
        ps.hue = arr[:, 6]
    return ps

def _angle_diff(a: 'np.ndarray', b: 'np.ndarray', period: 'float') -> 'np.ndarray':
    if period <= 0:
        return np.zeros(np.broadcast(a, b).shape, np.float32)
    d = np.abs((a - b) % period)
    return np.minimum(d, period - d)

def _rot_of(h: 'np.ndarray') -> 'float':
    return math.degrees(math.atan2(float(h[(1, 0)]), float(h[(0, 0)])))

def _candidates(pa: 'PrimitiveSet', pb: 'PrimitiveSet', rot: 'float'):
    '''同类相容的候选对：返回 (ia, ib, weight, kind)。'''

    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    out_a, out_b, out_w, out_k = [], [], [], []
    for k, base in _KIND_WEIGHT.items():
        ia = np.nonzero(pa.kind == k)[0]
        ib = np.nonzero(pb.kind == k)[0]
        if len(ia) == 0 or len(ib) == 0:
            continue
        sa, sb = pa.size[ia], pb.size[ib]
        ok = np.abs(np.log((sa[:, None, 0] + 1) / (sb[None, :, 0] + 1))) < (0.35 if k in (CORNER, CUT) else 0.18)
        if k in (RECT, TEXT):
            ok &= np.abs(np.log((sa[:, None, 1] + 1) / (sb[None, :, 1] + 1))) < 0.22
        if k == COLOR:
            ok &= np.abs(np.log(sa[:, None, 1] / sb[None, :, 1])) < 0.3
            ok &= _angle_diff(pa.hue[ia][:, None], pb.hue[ib][None, :], 180.0) < 8.0
            elong = (sa[:, None, 1] > 1.4) | (sb[None, :, 1] > 1.4)
            ok &= ~elong | (_angle_diff(pa.angle[ia][:, None] + rot, pb.angle[ib][None, :], 180.0) < 12.0)
        elif k == RECT:
            square = (sa[:, None, 0] < 1.15 * sa[:, None, 1]) & (sb[None, :, 0] < 1.15 * sb[None, :, 1])
            ok &= (_angle_diff(pa.angle[ia][:, None] + rot, pb.angle[ib][None, :], 180.0) < 8.0) | square & (_angle_diff(pa.angle[ia][:, None] + rot, pb.angle[ib][None, :], 90.0) < 8.0)
            ha, hb = pa.hue[ia][:, None], pb.hue[ib][None, :]
            ok &= (ha < 0) & (hb < 0) | (ha >= 0) & (hb >= 0) & (_angle_diff(ha, hb, 180.0) < 12.0)
        elif _ANGLE_PERIOD[k] > 0:
            ok &= _angle_diff(pa.angle[ia][:, None] + rot, pb.angle[ib][None, :], _ANGLE_PERIOD[k]) < 12.0
        qa, qb = np.nonzero(ok)
        if len(qa) == 0:
            continue
        na = np.bincount(qa, minlength=len(ia)).astype(np.float32)
        nb = np.bincount(qb, minlength=len(ib)).astype(np.float32)
        w = base / np.sqrt(na[qa] * nb[qb])
        out_a.append(ia[qa])
        out_b.append(ib[qb])
        out_w.append(w)
        out_k.append(np.full(len(qa), k, np.int8))
        continue
    if not out_a:
        return
    ia = np.concatenate(out_a)
    ib = np.concatenate(out_b)
    a_rot = pa.xy[ia] @ np.float32([[c, s], [-s, c]])
    return ia, ib, np.concatenate(out_w), np.concatenate(out_k), a_rot

def _line_support(pa: 'PrimitiveSet', pb: 'PrimitiveSet', h: 'np.ndarray') -> 'float':
    '''a 的线段投到 b 后，有多少比例能在 b 里找到同方向、垂距 ≤2.5px、且有重叠的线段。'''

    if len(pa.lines) < 8 or len(pb.lines) < 8:
        return -1.0
    la = pa.lines[:, :4].reshape(-1, 2, 2).astype(np.float64)
    pts = cv2.perspectiveTransform(la.reshape(-1, 1, 2), h).reshape(-1, 2, 2)
    mid = pts.mean(1)
    inside = (mid[:, 0] > 5) & (mid[:, 1] > 5) & (mid[:, 0] < pb.width - 5) & (mid[:, 1] < pb.height - 5)
    if int(inside.sum()) < 6:
        return -1.0
    pts, mid = pts[inside], mid[inside]
    lb = pb.lines[:, :4].reshape(-1, 2, 2).astype(np.float64)
    db = lb[:, 1] - lb[:, 0]
    lenb = np.linalg.norm(db, axis=1) + 1e-9
    ub = db / lenb[:, None]
    nb = np.stack([-ub[:, 1], ub[:, 0]], 1)
    da = pts[:, 1] - pts[:, 0]
    ua = da / (np.linalg.norm(da, axis=1, keepdims=True) + 1e-9)
    par = np.abs(ua @ ub.T) > 0.985
    rel = mid[:, None, :] - lb[None, :, 0, :]
    perp = np.abs(np.sum(rel * nb[None], 2))
    along = np.sum(rel * ub[None], 2)
    hit = par & (perp <= 2.5) & (along > -6) & (along < lenb[None] + 6)
    return float(hit.any(1).mean())

def match_primitives(pa: 'PrimitiveSet', pb: 'PrimitiveSet', h_now: 'np.ndarray', *, min_inliers: 'int'=10, bin_px: 'float'=2.0, tol_px: 'float'=3.0, unique_ratio: 'float'=0.65, min_line_support: 'float'=0.2, min_explained: 'float'=0.3) -> 'PrimitiveMatch | None':
    '''a->b 的同类基元组合匹配（不限搜索范围）。h_now 只提供旋转，平移全局投票。'''

    if len(pa) < min_inliers or len(pb) < min_inliers:
        return
    h_now = np.asarray(h_now, np.float64)
    rot = _rot_of(h_now)
    got = _candidates(pa, pb, rot)
    if got is None:
        return
    ia, ib, w, kinds, a_rot = got
    t = pb.xy[ib] - a_rot
    wx, wy = pb.width, pb.height
    keep = (np.abs(t[:, 0]) < wx - 30) & (np.abs(t[:, 1]) < wy - 30)
    if int(keep.sum()) < min_inliers:
        return
    ia, ib, w, kinds, a_rot, t = ia[keep], ib[keep], w[keep], kinds[keep], a_rot[keep], t[keep]
    nx, ny = int(2 * wx / bin_px) + 1, int(2 * wy / bin_px) + 1
    bx = ((t[:, 0] + wx) / bin_px).astype(np.int32)
    by = ((t[:, 1] + wy) / bin_px).astype(np.int32)
    acc = np.zeros((ny, nx), np.float32)
    np.add.at(acc, (by, bx), w.astype(np.float32))
    acc = cv2.GaussianBlur(acc, (0, 0), 1.0)
    py, px = np.unravel_index(int(np.argmax(acc)), acc.shape)
    peak = float(acc[py, px])
    if peak <= 0:
        return
    sup = acc.copy()
    r = int(math.ceil(10.0 / bin_px))
    sup[max(0, py - r):py + r + 1, max(0, px - r):px + r + 1] = 0
    second = float(sup.max())
    if second >= unique_ratio * peak:
        return
    t0 = np.float32([px * bin_px - wx + bin_px / 2, py * bin_px - wy + bin_px / 2])
    res = np.linalg.norm(t - t0, axis=1)
    inl = res <= tol_px + bin_px
    if int(inl.sum()) < min_inliers:
        return
    idx = np.nonzero(inl)[0]
    idx = idx[np.argsort(res[idx])]
    _, first_a = np.unique(ia[idx], return_index=True)
    idx = idx[np.sort(first_a)]
    _, first_b = np.unique(ib[idx], return_index=True)
    idx = idx[np.sort(first_b)]
    if len(idx) < min_inliers:
        return
    a = pa.xy[ia[idx]].astype(np.float64)
    b = pb.xy[ib[idx]].astype(np.float64)
    if float(np.ptp(a[:, 0])) < 30.0 and float(np.ptp(a[:, 1])) < 30.0:
        return
    m, mi = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=tol_px, maxIters=2000)
    if m is None or mi is None:
        return
    mi = mi.reshape(-1).astype(bool)
    if int(mi.sum()) < min_inliers:
        return
    scale = math.hypot(float(m[(0, 0)]), float(m[(1, 0)]))
    if abs(scale - 1.0) > 0.05 or abs((_rot_of(m) - rot + 180.0) % 360.0 - 180.0) > 3.0:
        return
    h = np.vstack([m, [0.0, 0.0, 1.0]])
    support = _line_support(pa, pb, h)
    if 0 <= support:
        if support < min_line_support:
            return
    explained = _explained(pa, pb, h, tol_px + 1.0)
    if explained < min_explained:
        return
    return PrimitiveMatch(h, a[mi], b[mi], kinds[idx][mi], peak, second, support, explained)

def _explained(pa: 'PrimitiveSet', pb: 'PrimitiveSet', h: 'np.ndarray', tol: 'float') -> 'float':
    '''重叠区里 a、b 两边的（可投票）基元，有多少比例能在对方找到同类且位置一致的基元。'''

    def one(p: 'PrimitiveSet', q: 'PrimitiveSet', hh: 'np.ndarray') -> 'tuple[int, int]':
        sel = np.isin(p.kind, list(_KIND_WEIGHT))
        if not sel.any() or len(q) == 0:
            return (0, 0)
        xy = cv2.perspectiveTransform(p.xy[sel].reshape(-1, 1, 2).astype(np.float64), hh).reshape(-1, 2)
        kind = p.kind[sel]
        m = 12.0
        inside = (xy[:, 0] > m) & (xy[:, 1] > m) & (xy[:, 0] < q.width - m) & (xy[:, 1] < q.height - m)
        if not inside.any():
            return (0, 0)
        xy, kind = xy[inside], kind[inside]
        d = np.linalg.norm(xy[:, None, :] - q.xy[None, :, :].astype(np.float64), axis=2)
        same = kind[:, None] == q.kind[None, :]
        hit = ((d <= tol) & same).any(1)
        return int(hit.sum()), int(len(hit))

    h1, n1 = one(pa, pb, h)
    h2, n2 = one(pb, pa, np.linalg.inv(h))
    if n1 + n2 < 8:
        return 1.0
    return (h1 + h2) / float(n1 + n2)

def _point_to_box(pts: 'np.ndarray', box: 'np.ndarray') -> 'tuple[np.ndarray, np.ndarray, np.ndarray]':
    '''点到四边形边界的最近点、距离、所在边序号。'''

    best_d = np.full(len(pts), np.inf)
    best_p = np.zeros_like(pts)
    best_e = np.zeros(len(pts), np.int32)
    for q in range(4):
        a, b = box[q], box[(q + 1) % 4]
        ab = b - a
        t = np.clip((pts - a) @ ab / max(1e-9, float(ab @ ab)), 0.0, 1.0)
        p = a + t[:, None] * ab
        d = np.linalg.norm(pts - p, axis=1)
        better = d < best_d
        best_d[better] = d[better]
        best_p[better] = p[better]
        best_e[better] = q
    return best_p, best_d, best_e

def _cut_one_way(full: 'PrimitiveSet', cut: 'PrimitiveSet', h_fc: 'np.ndarray', max_px: 'float'):
    '''full 里完整的矩形投到 cut 里；若在 cut 里被画面切断，用 cut 露出的边界点核对。'''

    pairs_full, pairs_cut, resid = [], [], []
    if not full.rect_boxes or not cut.cut_polys:
        return pairs_full, pairs_cut, resid
    h_inv = np.linalg.inv(h_fc)
    for box in full.rect_boxes:
        proj = cv2.perspectiveTransform(box.reshape(-1, 1, 2).astype(np.float64), h_fc).reshape(-1, 2)
        inside = (proj[:, 0] >= 0) & (proj[:, 1] >= 0) & (proj[:, 0] < cut.width) & (proj[:, 1] < cut.height)
        if inside.all() or not inside.any():
            continue
        side = float(min(np.linalg.norm(proj[1] - proj[0]), np.linalg.norm(proj[2] - proj[1])))
        if side < 20.0:
            continue
        for poly in cut.cut_polys:
            if len(poly) < 6:
                pass
        continue
        nearest, dist, edge = _point_to_box(poly.astype(np.float64), proj)
        near = dist <= max(max_px * 3.0, 0.15 * side)
        if near.mean() < 0.6:
            pass
        continue
        meds = [float(np.median(dist[near & (edge == q)])) for q in range(4) if int(np.sum(near & (edge == q))) >= 4]
        if not meds:
            pass
        continue
        med = max(meds)
        if med > max_px:
            pass
        continue
        resid.append(med)
        step = max(1, int(near.sum()) // 12)
        pc = poly[near][::step].astype(np.float64)
        pf = cv2.perspectiveTransform(nearest[near][::step].reshape(-1, 1, 2), h_inv).reshape(-1, 2)
        pairs_full.append(pf)
        pairs_cut.append(pc)
        continue
        continue
    return pairs_full, pairs_cut, resid

def cut_component_pairs(pa: 'PrimitiveSet', pb: 'PrimitiveSet', h_ab: 'np.ndarray', max_px: 'float'=6.0) -> 'tuple[np.ndarray, np.ndarray, list[float]]':
    '''被重叠区切半的元件：用拍到完整元件的那张核对切半那张。

    返回 (a 点, b 点, 每个元件的中位残差)。点对是“切半元件露出的边界点 ↔ 完整矩形边上的最近点”，
    可直接作为平差约束；残差 > max_px 的视为不是同一个元件，不返回。
    '''

    h_ab = np.asarray(h_ab, np.float64)
    fa1, cb1, r1 = _cut_one_way(pa, pb, h_ab, max_px)
    fb2, ca2, r2 = _cut_one_way(pb, pa, np.linalg.inv(h_ab), max_px)
    a = fa1 + ca2
    b = cb1 + fb2
    if not a:
        return np.zeros((0, 2)), np.zeros((0, 2)), []
    return np.concatenate(a), np.concatenate(b), r1 + r2


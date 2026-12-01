'''PCB C 区形状锚点：把焊盘/孔/丝印提成几何基元，用于相似变换。'''

from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass
class Shape:
    kind: 'str'
    center: 'tuple[float, float]'
    area: 'float'
    width: 'float'
    height: 'float'
    angle: 'float'
    circularity: 'float'
    layer: 'str' = ''

def _binarize(image: 'np.ndarray') -> 'np.ndarray':
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bw

def layer_masks(image: 'np.ndarray') -> 'dict[str, np.ndarray]':
    '''把 C 区拆成丝印/铜/暗色/绿色几层，分别提轮廓。'''

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    white = ((s < 55) & (v > 150)).astype(np.uint8) * 255
    copper = ((h >= 8) & (h <= 35) & (s > 55) & (v > 70)).astype(np.uint8) * 255
    dark = ((v < 95) & (s > 25)).astype(np.uint8) * 255
    green = ((h >= 35) & (h <= 95) & (s > 45) & (v > 40)).astype(np.uint8) * 255
    return {'white': white, 'copper': copper, 'dark': dark, 'green': green}

def extract_shapes(image: 'np.ndarray', min_area: 'float'=60.0) -> 'list[Shape]':
    bw = _binarize(image)
    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > 0.25 * image.shape[0] * image.shape[1]:
            continue
        peri = float(cv2.arcLength(cnt, True))
        if peri <= 1e-6:
            continue
        (cx, cy), (w, h), angle = cv2.minAreaRect(cnt)
        circularity = 4.0 * np.pi * area / (peri * peri)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        n = len(approx)
        if circularity > 0.82:
            kind = 'circle'
        elif n == 3:
            kind = 'triangle'
        elif n == 4:
            kind = 'rect'
        elif min(w, h) < 4 or max(w, h) / max(1.0, min(w, h)) > 5:
            kind = 'line'
        else:
            kind = 'poly'
        out.append(Shape(kind, (float(cx), float(cy)), area, float(w), float(h), float(angle), float(circularity)))
        continue
    return out

def _size_close(a: 'Shape', b: 'Shape') -> 'bool':
    if a.kind != b.kind:
        return False
    wa, ha = max(a.width, a.height), min(a.width, a.height)
    wb, hb = max(b.width, b.height), min(b.width, b.height)
    if max(wa, wb) <= 0 or max(ha, hb) <= 0:
        return False
    return abs(wa - wb) / max(wa, wb) < 0.35 and abs(ha - hb) / max(ha, hb) < 0.35

def match_shapes(a_shapes: 'list[Shape]', b_shapes: 'list[Shape]', max_points: 'int'=60) -> 'list[tuple[tuple[float, float], tuple[float, float]]]':
    '''按类型/尺寸配对；只用中心，不依赖文字内容。'''

    pairs = []
    for a in a_shapes:
        best = None
        best_d = float('inf')
        for b in b_shapes:
            if _size_close(a, b):
                d = (a.center[0] - b.center[0]) ** 2 + (a.center[1] - b.center[1]) ** 2
                if d < best_d:
                    best_d, best = d, b
        if best is None:
            continue
        pairs.append((a.center, best.center))
        if len(pairs) >= max_points:
            break
    return pairs

def match_in_rect(a: 'np.ndarray', b: 'np.ndarray', rect_a: 'tuple[float, float, float, float]', rect_b: 'tuple[float, float, float, float]') -> 'tuple[np.ndarray | None, list]':
    '''在 A/B 各自矩形内提形状、配对，返回 A 全图→B 全图的相似变换。'''

    ax0, ay0, ax1, ay1 = [int(v) for v in rect_a]
    bx0, by0, bx1, by1 = [int(v) for v in rect_b]
    ca = a[max(0, ay0):max(0, ay1), max(0, ax0):max(0, ax1)]
    cb = b[max(0, by0):max(0, by1), max(0, bx0):max(0, bx1)]
    if ca.size == 0 or cb.size == 0:
        return None, []
    sa = extract_shapes(ca)
    sb = extract_shapes(cb)
    pairs = match_shapes(sa, sb)
    local = [((p[0][0] + ax0, p[0][1] + ay0), (p[1][0] + bx0, p[1][1] + by0)) for p in pairs]
    m = similarity_from_pairs(local)
    return m, local

def _triples(shapes: 'list[Shape]', limit: 'int'=24):
    pts = shapes[:limit]
    out = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            for k in range(j + 1, len(pts)):
                p = np.float32([pts[i].center, pts[j].center, pts[k].center])
                area = abs(float(np.cross(p[1] - p[0], p[2] - p[0]))) * 0.5
                if area < 150.0:
                    pass
            continue
            sides = sorted([float(np.linalg.norm(p[0] - p[1])), float(np.linalg.norm(p[1] - p[2])), float(np.linalg.norm(p[2] - p[0]))])
            if sides[2] <= 1e-6:
                continue
            desc = sides[0] / sides[2], sides[1] / sides[2]
            out.append((desc, p))
            continue
            continue
        continue
    return out

def _tri_close(a, b, tol: 'float'=0.12) -> 'bool':
    return abs(a[0] - b[0]) < tol and abs(a[1] - b[1]) < tol

def match_constellation_in_rect(a, b, rect_a, rect_b):
    '''用三角形星座找唯一相似变换，避免单形状假配对。'''

    ax0, ay0, ax1, ay1 = [int(v) for v in rect_a]
    bx0, by0, bx1, by1 = [int(v) for v in rect_b]
    ca = a[max(0, ay0):max(0, ay1), max(0, ax0):max(0, ax1)]
    cb = b[max(0, by0):max(0, by1), max(0, bx0):max(0, bx1)]
    if ca.size == 0 or cb.size == 0:
        return None, 0, []
    sa = extract_shapes(ca)
    sb = extract_shapes(cb)
    if len(sa) < 3 or len(sb) < 3:
        return None, 0, []
    ta = _triples(sa)
    tb = _triples(sb)
    best = None
    best_count = 0
    for da, pa in ta:
        for db, pb in tb:
            if not _tri_close(da, db):
                pass
        continue
        src = pa + np.float32([ax0, ay0])
        dst = pb + np.float32([bx0, by0])
        m = cv2.getAffineTransform(src, dst)
        m3 = np.vstack([m, [0, 0, 1.0]])
        count = 0
        for shape in sa:
            p = np.array([shape.center[0] + ax0, shape.center[1] + ay0, 1.0])
            q = m3 @ p
            qx, qy = q[0] - bx0, q[1] - by0
            for other in sb:
                if other.kind != shape.kind:
                    continue
                if abs(other.width - shape.width) > max(8.0, 0.4 * shape.width):
                    continue
                if abs(other.height - shape.height) > max(8.0, 0.4 * shape.height):
                    continue
                if not (other.center[0] - qx) ** 2 + (other.center[1] - qy) ** 2 < 400:
                    continue
                count += 1
                continue
            continue
        if not count > best_count:
            continue
        best_count = count
        best = m3
        continue
        continue
    if best is None or best_count < 4:
        return None, best_count, []
    return best, best_count, []

def select_layout_pairs(a_shapes: 'list[Shape]', b_shapes: 'list[Shape]', max_shapes: 'int'=12):
    '''按类型/尺寸配对，再用两两距离比例筛出布局一致的 3 对参考点。'''

    pairs = match_shapes(a_shapes, b_shapes, max_points=24)[:max_shapes]
    if len(pairs) < 3:
        return []
    best = []
    best_score = float('inf')
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            for k in range(j + 1, len(pairs)):
                p = [pairs[i][0], pairs[j][0], pairs[k][0]]
                q = [pairs[i][1], pairs[j][1], pairs[k][1]]
                da = [np.linalg.norm(np.array(p[a]) - np.array(p[b])) for a, b in ((0, 1), (1, 2), (0, 2))]
                db = [np.linalg.norm(np.array(q[a]) - np.array(q[b])) for a, b in ((0, 1), (1, 2), (0, 2))]
                if not min(da) < 20:
                    if min(db) < 20:
                        continue
                score = max((abs(da[m] / db[m] - 1.0) for m in range(3)))
                if not score < 0.15:
                    continue
                if not score < best_score:
                    continue
                best_score = score
                best = [pairs[i], pairs[j], pairs[k]]
                continue
            continue
        continue
    return best

def similarity_from_pairs(pairs: 'list[tuple[tuple[float, float], tuple[float, float]]]') -> 'np.ndarray | None':
    if len(pairs) < 2:
        return
    src = np.float32([p[0] for p in pairs])
    dst = np.float32([p[1] for p in pairs])
    m, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=3000)
    if m is None or mask is None or int(np.count_nonzero(mask)) < 2:
        return
    return np.vstack([m, [0.0, 0.0, 1.0]]).astype(np.float64)

def extract_shapes_layered(image: 'np.ndarray', min_area: 'float'=60.0) -> 'list[Shape]':
    '''按丝印/铜/暗色/绿色分层提形状，并记录 layer。'''

    out = []
    for name, mask in layer_masks(image).items():
        bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        for s in extract_shapes(bgr, min_area=min_area):
            s.layer = name
            out.append(s)
    return out


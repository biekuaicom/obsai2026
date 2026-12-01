'''坐标网格驱动的离线拼接。

适用于显微镜平台/手动网格拍照：照片按行列拍摄，重叠区只做小范围
相位相关微调，不做全局 ORB 盲拼。这样避免 PCB 重复焊盘/引脚把全局
位姿拉错。

如果拍摄顺序乱了，可把 `serpentine` 设为 False/True 或传入每张图的
(row, col) 坐标；没有坐标的照片不应强行塞入。
'''

from __future__ import annotations
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import cv2
import numpy as np
from pcb_ar.core.board_mask import foreground_mask

@dataclass
class GridStitchResult:
    image: 'np.ndarray'
    placed: 'int'
    total: 'int'
    step: 'tuple[float, float]'
    message: 'str'

def _phase_shift(a: 'np.ndarray', b: 'np.ndarray') -> 'tuple[float, float, float]':
    '''返回 b 相对 a 的平移和响应；输入大小相同。'''

    if a.shape != b.shape or a.size == 0:
        return (0.0, 0.0, 0.0)
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    win = cv2.createHanningWindow((ga.shape[1], ga.shape[0]), cv2.CV_32F)
    try:
        (dx, dy), response = cv2.phaseCorrelate(ga * win, gb * win)
    except cv2.error:
        return (0.0, 0.0, 0.0)
    return float(dx), float(dy), float(response)

def _refine_pair(previous: 'np.ndarray', current: 'np.ndarray', expected: 'tuple[float, float]', previous_pos: 'tuple[float, float]') -> 'tuple[float, float] | None':
    '''已知上一张位置和预期步长，在重叠区求小修正。'''

    h, w = current.shape[:2]
    dx, dy = expected
    if abs(dx) >= w or abs(dy) >= h:
        return
    if dx >= 0:
        a = previous[:, w - int(dx):]
    else:
        a = previous[:, :int(-dx)]
    if dy >= 0:
        a = a[:h - int(dy), :]
    else:
        a = a[int(-dy):, :]
    cx0 = 0 if dx >= 0 else int(-dx)
    cy0 = 0 if dy >= 0 else int(-dy)
    ov_w = int(w - abs(dx))
    ov_h = int(h - abs(dy))
    b = current[cy0:cy0 + ov_h, cx0:cx0 + ov_w]
    a = a[:ov_h, :ov_w]
    if a.size == 0 or b.size == 0:
        return
    shift_x, shift_y, response = _phase_shift(a, b)
    if not np.isfinite(shift_x) or not np.isfinite(shift_y) or response < 0.02:
        return
    if abs(shift_x) > 40 or abs(shift_y) > 40:
        return
    return previous_pos[0] + dx + shift_x, previous_pos[1] + dy + shift_y

def _calibrate_grid(cells, images, dx: 'float', dy: 'float', overlap: 'float') -> 'None':
    '''用 C 区实际匹配位移放置相邻图，不用固定 dx/dy 硬算。

    行内测左右位移，列内测上下位移；匹配失败才回退到固定步长。
    '''

    from pcb_ar.core.overlap_stitcher import _features, _match_band
    feats = [_features(im) for im in images]
    h, w = images[0].shape[:2]
    frac = max(0.1, min(0.45, overlap * 0.5 + 0.02))
    for _ in range(2):
        by_row = {}
        by_col = {}
        for t in cells:
            by_row.setdefault(t[1], []).append(t)
            by_col.setdefault(t[2], []).append(t)
        for items in by_row.values():
            items.sort(key=(lambda t: t[3][0]))
            for left, right in zip(items, items[1:]):
                M, inliers = _match_band(images[left[0]], images[right[0]], feats[left[0]], feats[right[0]], True, frac)
                mx = -M[(0, 2)] if M is not None else 0.0
                my = -M[(1, 2)] if M is not None else 0.0
                if M is not None and inliers >= 10 and abs(mx - dx) <= max(40.0, 0.3 * abs(dx)) and abs(my) <= 0.2 * h:
                    right[3][0] = float(left[3][0] + mx)
                    right[3][1] = float(left[3][1] + my)
                else:
                    right[3][0] = float(left[3][0] + dx)
                    right[3][1] = float(left[3][1])
            continue
        for items in by_col.values():
            items.sort(key=(lambda t: t[3][1]))
            for top, bottom in zip(items, items[1:]):
                M, inliers = _match_band(images[top[0]], images[bottom[0]], feats[top[0]], feats[bottom[0]], False, frac)
                mx = -M[(0, 2)] if M is not None else 0.0
                my = -M[(1, 2)] if M is not None else 0.0
                if M is not None and inliers >= 10 and abs(my - dy) <= max(40.0, 0.3 * abs(dy)) and abs(mx) <= 0.2 * w:
                    bottom[3][0] = float(top[3][0] + mx)
                    bottom[3][1] = float(top[3][1] + my)
                else:
                    bottom[3][0] = float(top[3][0])
                    bottom[3][1] = float(top[3][1] + dy)
            continue
        continue

def stitch_grid_folder(paths: 'Sequence[str | Path]', *, rows: 'int', cols: 'int', serpentine: 'bool'=False, overlap: 'float'=0.3, step: 'tuple[float, float] | None'=None, max_side: 'int'=3200, row_offsets: 'dict[int, tuple[float, float]] | None'=None, col_offsets: 'dict[int, tuple[float, float]] | None'=None, cell_offsets: 'dict[tuple[int, int], tuple[float, float]] | None'=None, render_mode: 'str'='cell') -> 'GridStitchResult':
    files = [Path(p) for p in paths]
    images = []
    for path in files:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is not None:
            images.append(image)
    if not images:
        raise ValueError('没有可读照片')
    h, w = images[0].shape[:2]
    if step is None:
        step = w * (1.0 - overlap), h * (1.0 - overlap)
    dx, dy = float(step[0]), float(step[1])
    cells = []
    index = 0
    for r in range(rows):
        order = range(cols)
        if serpentine and r % 2 == 1:
            order = range(cols - 1, -1, -1)
        for c in order:
            if index >= len(images):
                break
            cells.append((index, r, c, np.array([c * dx, r * dy], dtype=np.float64)))
            index += 1
        if index >= len(images):
            break
    if not cells:
        raise ValueError('网格没有放置任何照片')
    _calibrate_grid(cells, images, dx, dy, overlap)
    if row_offsets or col_offsets:
        for idx, r, c, pos in cells:
            if row_offsets and r in row_offsets:
                pos[0] += float(row_offsets[r][0])
                pos[1] += float(row_offsets[r][1])
            if col_offsets and c in col_offsets:
                pos[0] += float(col_offsets[c][0])
                pos[1] += float(col_offsets[c][1])
            if not cell_offsets:
                continue
            if (r, c) in cell_offsets:
                ox = max(-10.0, min(10.0, float(cell_offsets[r, c][0])))
                oy = max(-10.0, min(10.0, float(cell_offsets[r, c][1])))
                pos[0] += ox
                pos[1] += oy
    if render_mode == 'top':
        min_x = min((float(t[3][0]) for t in cells))
        min_y = min((float(t[3][1]) for t in cells))
        max_x = max((float(t[3][0]) + w for t in cells))
        max_y = max((float(t[3][1]) + h for t in cells))
        scale = min(1.0, max_side / float(max(max_x - min_x, max_y - min_y)))
        width = max(1, int(round((max_x - min_x) * scale)))
        height = max(1, int(round((max_y - min_y) * scale)))
        if width * height > 200000000:
            raise RuntimeError(f'canvas too large: {width}x{height}')
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        for idx, r, c, pos in cells:
            matrix = np.array([[scale, 0, (pos[0] - min_x) * scale], [0, scale, (pos[1] - min_y) * scale], [0, 0, 1]], dtype=np.float64)
            warped = cv2.warpAffine(images[idx], matrix[:2].astype(np.float32), (width, height), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)
            footprint = np.full(image.shape[:2], 255, dtype=np.uint8)
            fmask = cv2.warpAffine(footprint, matrix[:2].astype(np.float32), (width, height), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
            canvas[fmask] = warped[fmask]
            continue
        return GridStitchResult(image=canvas, placed=len(cells), total=len(images), step=(dx, dy), message=f'{len(cells)}/{len(images)} 张 / 步长 {dx:.1f},{dy:.1f} / 上层覆盖')
    x_bounds = {}
    row_y = {}
    for r in range(rows):
        row_cells = sorted([x for x in cells if x[1] == r], key=(lambda t: t[3][0]))
        if row_cells:
            xs = [float(t[3][0]) for t in row_cells]
            bounds = [xs[0]]
            for a, b in zip(xs, xs[1:]):
                if b < a + w:
                    bounds.append((b + a + w) / 2.0)
                else:
                    bounds.append((a + b) / 2.0)
            bounds.append(xs[-1] + w)
            x_bounds[r] = bounds
            row_y[r] = float(np.mean([t[3][1] for t in row_cells]))
    row_ids = sorted(row_y)
    y_bounds = []
    if row_ids:
        y_bounds = [row_y[row_ids[0]]]
        for a, b in zip(row_ids, row_ids[1:]):
            ya, yb = row_y[a], row_y[b]
            if yb < ya + h:
                y_bounds.append((yb + ya + h) / 2.0)
            else:
                y_bounds.append((ya + yb) / 2.0)
        y_bounds.append(row_y[row_ids[-1]] + h)
    min_x = min((x_bounds[r][0] for r in x_bounds))
    max_x = max((x_bounds[r][-1] for r in x_bounds))
    min_y = y_bounds[0]
    max_y = y_bounds[-1]
    scale = min(1.0, max_side / float(max(max_x - min_x, max_y - min_y)))
    width = max(1, int(round((max_x - min_x) * scale)))
    height = max(1, int(round((max_y - min_y) * scale)))
    if width * height > 200000000:
        raise RuntimeError(f'canvas too large: {width}x{height}')
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for idx, r, c, pos in cells:
        image = images[idx]
        row_cells = sorted([t for t in cells if t[1] == r], key=(lambda t: t[3][0]))
        ci = next((k for k, t in enumerate(row_cells) if t[0] == idx), None)
        if ci is None:
            continue
        x0w = x_bounds[r][ci]
        x1w = x_bounds[r][ci + 1]
        ri = row_ids.index(r)
        y0w = y_bounds[ri]
        y1w = y_bounds[ri + 1]
        matrix = np.array([[scale, 0.0, (pos[0] - min_x) * scale], [0.0, scale, (pos[1] - min_y) * scale], [0.0, 0.0, 1.0]], dtype=np.float64)
        warped = cv2.warpAffine(image, matrix[:2].astype(np.float32), (width, height), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)
        pad = 2
        x0 = max(0, int(round((x0w - min_x) * scale)) - pad)
        x1 = min(width, int(round((x1w - min_x) * scale)) + pad)
        y0 = max(0, int(round((y0w - min_y) * scale)) - pad)
        y1 = min(height, int(round((y1w - min_y) * scale)) + pad)
        if not x1 > x0:
            continue
        if not y1 > y0:
            continue
        canvas[y0:y1, x0:x1] = warped[y0:y1, x0:x1]
        continue
    return GridStitchResult(image=canvas, placed=len(cells), total=len(images), step=(dx, dy), message=f'{len(cells)}/{len(images)} 张 / 步长 {dx:.1f},{dy:.1f} / 直线接缝')


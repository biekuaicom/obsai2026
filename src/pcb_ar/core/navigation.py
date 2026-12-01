'''在标注框之间按“上下左右”跳转：找当前元件某个方向上最近的邻居。'''

from __future__ import annotations
import math
from typing import Mapping
DIRECTIONS = {'left': (-1.0, 0.0), 'right': (1.0, 0.0), 'up': (0.0, -1.0), 'down': (0.0, 1.0)}

def nearest_in_direction(centers: 'Mapping[str, tuple[float, float]]', origin_id: 'str', direction: 'str', *, cone_deg: 'float'=60.0) -> 'str':
    '''centers：{元件 id: 屏幕/画面坐标下的中心}。返回 direction 方向上最近的元件 id，没有时返回空串。

    先在 ±cone_deg/2 的扇形里找；扇形里没有，再退到整个半平面。评分 = 前进距离 + 2×横向偏移，
    这样同一行/同一列上的邻居优先，不会因为斜对角更近就跳过去。
    '''

    if origin_id not in centers or direction not in DIRECTIONS:
        return ''
    ox, oy = centers[origin_id]
    dx, dy = DIRECTIONS[direction]
    half = math.radians(cone_deg / 2.0)
    best_cone = None
    best_half = None
    for cid, (x, y) in centers.items():
        if cid == origin_id:
            continue
        vx, vy = x - ox, y - oy
        forward = vx * dx + vy * dy
        if forward <= 1e-6:
            continue
        lateral = abs(vx * dy - vy * dx)
        score = forward + 2.0 * lateral
        if math.atan2(lateral, forward) <= half:
            if best_cone is None or score < best_cone[0]:
                best_cone = score, cid
                continue
        if best_half is None or score < best_half[0]:
            best_half = score, cid
    chosen = best_cone or best_half
    if chosen:
        return chosen[1]
    return ''


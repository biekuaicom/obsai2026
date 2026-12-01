'''板面基元码（类二维码的量化编码）与组合码匹配。

思路
----
1. 基元（基础单元）：把画面按颜色分层（亮色=焊盘/引脚/丝印文字图标，暗色=通孔/
   黑色元件，暖色=黄/橙/铜，红，蓝），每层取连通块；每个连通块就是一个基元。
   元件的每个引脚、插座的每个孔、每个文字笔画块都各自成为基元，所以画面里
   只有半个元件时，露出来的引脚/孔仍然可用。碰到画面边缘的残缺块直接丢弃。
2. 基元码：(颜色层, 形状类, 尺寸档) 打包成一个整数。
   * 尺寸按对数分档（相邻档约差 1.3 倍）：1.0mm 与 1.1mm 落在同一档或相邻档，
     查询时对靠近档边界的值同时探测相邻档，所以有容差；1mm 与 2mm 一定不同码。
   * 形状分 实心紧凑(圆/方) / 稀疏紧凑(文字、图标、环) / 横向 / 纵向。
     横、纵是按图像坐标定的，所以同一个长条形基元转 90° 就是另一个码；
     圆孔、圆形色块属于“实心紧凑”，天然与角度无关。
   * 颜色层不同码不同：黄色元件和黑色元件不会混。
3. 线路：不把“一整片线路/一整片基材”当基元（它的外形随取景变化、没有确定中心），
   而是在绿色区域内按亮度把线路(浅绿)与基材(深绿)分开，取其分界线上的
   “节点”——拐角、线端、分叉角。节点码 = (线路层, 填充类, 线路所在方向 8 档)。
   大面积铺铜只贡献它的拐角；细线贡献拐弯与端点。
4. 组合码：每个基元与最近的几个邻居组成有向对，
   组合码 = (基元码A, 基元码B, 距离档, 方向档)。距离按对数分档（约 ±7% 容差，
   加边界探测），方向 15° 一档。A 在 B 左边和右边方向档不同，所以是不同的码。
5. 匹配：当前画面的组合码到关键帧的组合码索引里查表，每个命中给
   “平移量”投一票（稀有的组合权重大）；票数峰值就是两图的相对位置，
   再用峰值内的基元中心做一次 RANSAC 得到精确变换。
   全程是 numpy 向量化 + 排序数组二分查找，单次匹配约 1ms 量级。

与已有模块的关系（避免重复机制）
--------------------------------
* ORB（sparse_map.extract_features）是“纹理特征”，对重复纹理/细重叠带弱；
  基元码是“结构特征”，两者原理不同、互相校验，由 sparse_capture 负责融合。
* seam_elements / structural_map / shape_anchors 也提取焊盘、孔、线，但它们是
  “拿原始数值逐个比较 + 需要初值”，不能独立定位，且提取很慢（Hough/MSER）。
  拍照定位改由本模块承担；那几个模块只保留给完成建图后的结构数据/离线拼接。

前提：同一次扫描中相机高度不变（尺寸档、距离档以像素计）。
'''

from __future__ import annotations
import math
from dataclasses import dataclass, field
import cv2
import numpy as np
from pcb_ar.core.board_mask import foreground_mask
LAYER_BRIGHT = 1
LAYER_DARK = 2
LAYER_WARM = 3
LAYER_RED = 4
LAYER_BLUE = 5
LAYER_TRACE = 6
LAYER_BOARD = 7
SHAPE_FULL = 0
SHAPE_SPARSE = 1
SHAPE_H = 2
SHAPE_V = 3
LAYER_NAMES = {LAYER_BRIGHT: '亮色', LAYER_DARK: '暗色', LAYER_WARM: '暖色', LAYER_RED: '红', LAYER_BLUE: '蓝', LAYER_TRACE: '线路节点', LAYER_BOARD: '板边角'}
_K3 = np.ones((3, 3), np.uint8)
_MAX_SIZE_BIN = 31
_MAX_DIST_BIN = 63

@dataclass
class CodeConfig:
    width: 'int' = 800
    min_area: 'int' = 10
    max_area_frac: 'float' = 0.2
    max_units: 'int' = 420
    max_trace_units: 'int' = 120
    green_h: 'tuple[int, int]' = (35, 95)
    green_s_min: 'int' = 40
    bright_s_max: 'int' = 60
    bright_v_min: 'int' = 165
    dark_v_max: 'int' = 75
    warm_h: 'tuple[int, int]' = (8, 34)
    blue_h: 'tuple[int, int]' = (96, 135)
    color_s_min: 'int' = 70
    size_step: 'float' = 1.3
    dist_step: 'float' = 1.15
    dir_bins: 'int' = 24
    probe_margin: 'float' = 0.25
    aspect_split: 'float' = 1.4
    extent_split: 'float' = 0.62
    neighbors: 'int' = 5
    cross_neighbors: 'int' = 3
    min_pair_dist: 'float' = 12.0
    max_pair_dist_frac: 'float' = 0.4
    trace_min_contrast: 'float' = 12.0
    trace_ring_px: 'int' = 7
    big_area_frac: 'float' = 0.01
    max_big_nodes: 'int' = 40
    max_bucket: 'int' = 24
    vote_bin_px: 'float' = 12.0
    ransac_px: 'float' = 4.0
    min_inliers: 'int' = 6
    min_peak_ratio: 'float' = 1.2
    max_rotation_deg: 'float' = 12.0
    max_scale_error: 'float' = 0.1

@dataclass
class CodeSet:
    width: 'int'
    height: 'int'
    points: 'np.ndarray'
    codes: 'np.ndarray'
    alt_size: 'np.ndarray'
    alt_shape: 'np.ndarray'
    sizes: 'np.ndarray'
    pair_a: 'np.ndarray'
    pair_b: 'np.ndarray'
    pair_dist: 'np.ndarray'
    pair_ang: 'np.ndarray'
    _index: 'tuple[np.ndarray, np.ndarray] | None' = field(default=None, repr=False)
    _query: 'tuple[np.ndarray, np.ndarray] | None' = field(default=None, repr=False)
    @property
    def count(self) -> 'int':
        return int(self.points.shape[0])

    def layer_counts(self) -> 'dict[str, int]':
        out = {}
        if self.count == 0:
            return out
        layers = (self.codes >> 8).astype(np.int64)
        for layer, name in LAYER_NAMES.items():
            n = int(np.count_nonzero(layers == layer))
            if n:
                out[name] = n
        return out

    def describe(self) -> 'str':
        parts = [f'{k} {v}' for k, v in self.layer_counts().items()]
        return f'基元 {self.count}（' + ' · '.join(parts) + f'）· 组合 {int(self.pair_a.size)}'

    def index(self, cfg: 'CodeConfig') -> 'tuple[np.ndarray, np.ndarray]':
        if self._index is None:
            if self.pair_a.size == 0:
                self._index = np.zeros(0, np.int64), np.zeros(0, np.int64)
                return self._index
            db, _dalt, ab, _aalt = _pair_bins(self.pair_dist, self.pair_ang, cfg)
            keys = _key(self.codes[self.pair_a], self.codes[self.pair_b], db, ab)
            order = np.argsort(keys, kind='stable')
            self._index = keys[order], self.pair_a[order].astype(np.int64)
        return self._index

    def query(self, cfg: 'CodeConfig') -> 'tuple[np.ndarray, np.ndarray]':
        if self._query is None:
            if self.pair_a.size == 0:
                self._query = np.zeros(0, np.int64), np.zeros(0, np.int64)
                return self._query
            a, b = self.pair_a, self.pair_b
            db, dalt, ab, aalt = _pair_bins(self.pair_dist, self.pair_ang, cfg)
            keys = []
            owners = []
            for ca in self.codes[a], self.alt_size[a], self.alt_shape[a]:
                for cb in self.codes[b], self.alt_size[b], self.alt_shape[b]:
                    for d in db, dalt:
                        for an in ab, aalt:
                            valid = (ca >= 0) & (cb >= 0) & (d >= 0) & (an >= 0)
                            if np.any(valid):
                                keys.append(_key(ca[valid], cb[valid], d[valid], an[valid]))
                                owners.append(a[valid].astype(np.int64))
            if keys:
                self._query = np.concatenate(keys), np.concatenate(owners)
                return self._query
            self._query = np.zeros(0, np.int64), np.zeros(0, np.int64)
        return self._query


@dataclass
class CodeMatch:
    ok: 'bool' = False
    matrix: 'np.ndarray | None' = None
    inliers: 'int' = 0
    votes: 'float' = 0.0
    peak_ratio: 'float' = 0.0
    src: 'np.ndarray | None' = None
    dst: 'np.ndarray | None' = None
    message: 'str' = ''

def _pack(layer, shape, size_bin):
    return np.asarray(layer, dtype=np.int64) << 8 | np.asarray(shape, dtype=np.int64) << 5 | np.asarray(size_bin, dtype=np.int64)

def _key(code_a, code_b, dist_bin, dir_bin):
    ca = np.asarray(code_a, dtype=np.int64)
    cb = np.asarray(code_b, dtype=np.int64)
    d = np.asarray(dist_bin, dtype=np.int64)
    a = np.asarray(dir_bin, dtype=np.int64)
    return ((ca * 2048 + cb) * 64 + d) * 32 + a

def _log_bins(values, step: 'float', max_bin: 'int', margin: 'float'):
    '''对数分档。返回 (主档, 备选相邻档或 -1)。'''

    v = np.maximum(np.asarray(values, dtype=np.float64), 1.0)
    t = np.log(v) / math.log(step)
    base = np.floor(t)
    frac = t - base
    b = base.astype(np.int64)
    alt = np.where(frac < margin, b - 1, np.where(frac > 1.0 - margin, b + 1, -1))
    out_of_range = (b < 0) | (b > max_bin)
    b = np.clip(b, 0, max_bin)
    alt = np.where(out_of_range | (alt < 0) | (alt > max_bin), -1, alt)
    return b, alt.astype(np.int64)

def _pair_bins(dist, ang, cfg: 'CodeConfig'):
    db, dalt = _log_bins(dist, cfg.dist_step, _MAX_DIST_BIN, cfg.probe_margin)
    bins = int(cfg.dir_bins)
    t = np.asarray(ang, dtype=np.float64) % (2.0 * math.pi) / (2.0 * math.pi / bins)
    base = np.floor(t)
    frac = t - base
    ab = base.astype(np.int64) % bins
    aalt = np.where(frac < cfg.probe_margin, (ab - 1) % bins, np.where(frac > 1.0 - cfg.probe_margin, (ab + 1) % bins, -1)).astype(np.int64)
    return db, dalt, ab, aalt

def _blob_units(mask_bool: 'np.ndarray', layer: 'int', k: 'float', cfg: 'CodeConfig'):
    mask = cv2.morphologyEx(mask_bool.astype(np.uint8), cv2.MORPH_OPEN, _K3)
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return
    st = stats[1:]
    height, width = mask.shape[:2]
    x = st[:, cv2.CC_STAT_LEFT]
    y = st[:, cv2.CC_STAT_TOP]
    w = st[:, cv2.CC_STAT_WIDTH]
    h = st[:, cv2.CC_STAT_HEIGHT]
    area = st[:, cv2.CC_STAT_AREA]
    keep = (area >= cfg.min_area) & (area <= cfg.max_area_frac * height * width) & (x > 0) & (y > 0) & (x + w < width) & (y + h < height)
    if not np.any(keep):
        return
    w = w[keep].astype(np.float64)
    h = h[keep].astype(np.float64)
    area = area[keep].astype(np.float64)
    centers = cents[1:][keep]
    aspect = np.maximum(w, h) / np.maximum(1.0, np.minimum(w, h))
    extent = area / np.maximum(1.0, w * h)
    elong = aspect >= cfg.aspect_split
    compact_shape = np.where(extent >= cfg.extent_split, SHAPE_FULL, SHAPE_SPARSE)
    elong_shape = np.where(w >= h, SHAPE_H, SHAPE_V)
    shape = np.where(elong, elong_shape, compact_shape)
    near_aspect = np.abs(aspect - cfg.aspect_split) < 0.15
    alt_shape = np.where(near_aspect, np.where(elong, compact_shape, elong_shape), -1)
    near_extent = ~elong & ~near_aspect & (np.abs(extent - cfg.extent_split) < 0.05)
    alt_shape = np.where(near_extent, np.where(shape == SHAPE_FULL, SHAPE_SPARSE, SHAPE_FULL), alt_shape)
    size = np.sqrt(area) / k
    sb, salt = _log_bins(size, cfg.size_step, _MAX_SIZE_BIN, cfg.probe_margin)
    code = _pack(layer, shape, sb)
    alt_size_code = np.where(salt >= 0, _pack(layer, shape, np.maximum(salt, 0)), -1)
    alt_shape_code = np.where(alt_shape >= 0, _pack(layer, np.maximum(alt_shape, 0), sb), -1)
    points = (centers + 0.5) / k - 0.5
    return points, code, alt_size_code, alt_shape_code, size, area

def _trace_units(vv: 'np.ndarray', green: 'np.ndarray', k: 'float', cfg: 'CodeConfig'):
    '''线路(浅绿)/基材(深绿)分界线上的节点：拐角、线端、分叉角。'''

    height, width = vv.shape[:2]
    green_count = int(np.count_nonzero(green))
    if green_count < 0.08 * green.size:
        return
    vals = vv[green].reshape(-1, 1)
    thr, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hi = vals[vals > thr]
    lo = vals[vals <= thr]
    if hi.size < 0.03 * green_count or lo.size < 0.03 * green_count:
        return
    if float(hi.mean()) - float(lo.mean()) < cfg.trace_min_contrast:
        return
    trace = (green & (vv > thr)).astype(np.uint8) * 255
    trace = cv2.medianBlur(trace, 5)
    r = int(cfg.trace_ring_px)
    win = 2 * r + 3
    interior = (cv2.blur(green.astype(np.float32), (win, win)) > 0.9).astype(np.uint8)
    return _ring_nodes(trace, interior, LAYER_TRACE, 0, k, cfg, cfg.max_trace_units)

def _big_nodes(mask_bool: 'np.ndarray', layer: 'int', k: 'float', cfg: 'CodeConfig'):
    '''大物体 / 只拍到一部分的物体：取它轮廓上的拐角作为节点。

    集成块、插座、色块只露出一角时，整体的中心和尺寸都不可信，但露出来的那个角
    本身是确定的：它的位置、朝向（物体在角的哪一侧）与颜色层构成节点码。
    '''

    mask = cv2.morphologyEx(mask_bool.astype(np.uint8), cv2.MORPH_OPEN, _K3)
    n, labels, stats, _cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return
    height, width = mask.shape[:2]
    st = stats[1:]
    x = st[:, cv2.CC_STAT_LEFT]
    y = st[:, cv2.CC_STAT_TOP]
    w = st[:, cv2.CC_STAT_WIDTH]
    h = st[:, cv2.CC_STAT_HEIGHT]
    area = st[:, cv2.CC_STAT_AREA]
    cut = (x <= 0) | (y <= 0) | (x + w >= width) | (y + h >= height)
    big = (area >= cfg.big_area_frac * height * width) | cut & (area >= 150)
    if not np.any(big):
        return
    lut = np.zeros(n, dtype=np.uint8)
    lut[1:][big] = 255
    big_mask = cv2.medianBlur(lut[labels], 5)
    margin = 2 * int(cfg.trace_ring_px) + 2
    if height <= 2 * margin or width <= 2 * margin:
        return
    allowed = np.zeros((height, width), dtype=np.uint8)
    allowed[margin:height - margin, margin:width - margin] = 1
    return _ring_nodes(big_mask, allowed, layer, 4, k, cfg, cfg.max_big_nodes)

def _board_nodes(small: 'np.ndarray', k: 'float', cfg: 'CodeConfig'):
    '''电路板外轮廓的拐角（板角、缺口）。板边直线只能约束一个方向，不单独成节点。'''

    board = foreground_mask(small)
    if board.size == 0:
        return
    frac = float(np.count_nonzero(board)) / float(board.size)
    if frac > 0.97 or frac < 0.05:
        return
    height, width = board.shape[:2]
    margin = 2 * int(cfg.trace_ring_px) + 2
    if height <= 2 * margin or width <= 2 * margin:
        return
    allowed = np.zeros((height, width), dtype=np.uint8)
    allowed[margin:height - margin, margin:width - margin] = 1
    return _ring_nodes(cv2.medianBlur(board, 5), allowed, LAYER_BOARD, 0, k, cfg, 12)

def _ring_nodes(trace: 'np.ndarray', allowed: 'np.ndarray | None', layer: 'int', shape_base: 'int', k: 'float', cfg: 'CodeConfig', max_nodes: 'int'):
    '''二值区域边界上的拐角节点 + 环形采样编码（线路、大物体、板边共用）。'''

    height, width = trace.shape[:2]
    soft = cv2.GaussianBlur(trace, (5, 5), 0)
    r = int(cfg.trace_ring_px)
    corners = cv2.goodFeaturesToTrack(soft, maxCorners=int(max_nodes), qualityLevel=0.2, minDistance=10, mask=allowed, blockSize=7)
    if corners is None:
        return
    pts = corners.reshape(-1, 2).astype(np.float64)
    xs = np.round(pts[:, 0]).astype(np.int64)
    ys = np.round(pts[:, 1]).astype(np.int64)
    inside = (xs >= r) & (xs < width - r) & (ys >= r) & (ys < height - r)
    pts, xs, ys = pts[inside], xs[inside], ys[inside]
    if pts.shape[0] == 0:
        return
    ring = np.arange(16) * (2.0 * math.pi / 16.0)
    cos_r, sin_r = np.cos(ring), np.sin(ring)
    ox = np.round(r * cos_r).astype(np.int64)
    oy = np.round(r * sin_r).astype(np.int64)
    bits = trace[ys[:, None] + oy[None, :], xs[:, None] + ox[None, :]] > 0
    count = bits.sum(axis=1)
    vx = (bits * cos_r[None, :]).sum(axis=1)
    vy = (bits * sin_r[None, :]).sum(axis=1)
    mag = np.hypot(vx, vy) / np.maximum(count, 1)
    keep = (count >= 2) & (count <= 14) & (mag >= 0.35)
    if not np.any(keep):
        return
    pts, count, vx, vy = pts[keep], count[keep], vx[keep], vy[keep]
    fill = np.where(count <= 5, 0, np.where(count <= 10, 1, 2))
    t = np.arctan2(vy, vx) % (2.0 * math.pi) / (math.pi / 4.0)
    base = np.floor(t)
    frac = t - base
    db = base.astype(np.int64) % 8
    alt = np.where(frac < 0.25, (db - 1) % 8, np.where(frac > 0.75, (db + 1) % 8, -1))
    code = _pack(layer, shape_base + fill, db)
    alt_dir_code = np.where(alt >= 0, _pack(layer, shape_base + fill, np.maximum(alt, 0)), -1)
    alt_shape_code = np.full(code.shape, -1, dtype=np.int64)
    size = np.full(code.shape, r / k, dtype=np.float64)
    points = (pts + 0.5) / k - 0.5
    return points, code, alt_dir_code, alt_shape_code, size

def _build_pairs(points: 'np.ndarray', cfg: 'CodeConfig', width: 'int', codes: 'np.ndarray | None'=None):
    n = int(points.shape[0])
    empty = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.float32)
    if n < 2:
        return empty
    p = points.astype(np.float64)
    dx = p[None, :, 0] - p[:, None, 0]
    dy = p[None, :, 1] - p[:, None, 1]
    dist = np.hypot(dx, dy)
    max_dist = cfg.max_pair_dist_frac * float(width)
    dist = np.where((dist < cfg.min_pair_dist) | (dist > max_dist), np.inf, dist)
    kk = min(int(cfg.neighbors), n - 1)
    idx = np.argpartition(dist, kk - 1, axis=1)[:, :kk]
    d = np.take_along_axis(dist, idx, axis=1)
    valid = np.isfinite(d)
    if not np.any(valid):
        return empty
    a = np.repeat(np.arange(n), kk).reshape(n, kk)[valid]
    b = idx[valid]
    dd = d[valid]
    extra = min(int(cfg.cross_neighbors), n - 1)
    if codes is not None and extra > 0:
        c = np.asarray(codes)
        dist2 = np.where(c[None, :] == c[:, None], np.inf, dist)
        idx2 = np.argpartition(dist2, extra - 1, axis=1)[:, :extra]
        d2 = np.take_along_axis(dist2, idx2, axis=1)
        valid2 = np.isfinite(d2)
        if np.any(valid2):
            a2 = np.repeat(np.arange(n), extra).reshape(n, extra)[valid2]
            b2 = idx2[valid2]
            pair = np.unique(np.concatenate([a * n + b, a2 * n + b2]), return_index=True)[1]
            a = np.concatenate([a, a2])[pair]
            b = np.concatenate([b, b2])[pair]
            dd = np.concatenate([dd, d2[valid2]])[pair]
    ang = np.arctan2(p[b, 1] - p[a, 1], p[b, 0] - p[a, 0])
    return a.astype(np.int64), b.astype(np.int64), dd.astype(np.float32), ang.astype(np.float32)

def _empty_set(width: 'int', height: 'int') -> 'CodeSet':
    z = np.zeros(0, np.int64)
    f = np.zeros(0, np.float32)
    return CodeSet(width, height, np.zeros((0, 2), np.float32), z, z, z, f, z, z, f, f)

def extract_codes(image: 'np.ndarray', config: 'CodeConfig | None'=None) -> 'CodeSet':
    '''提取一张图的全部基元码与组合码。坐标与输入图一致。'''

    cfg = config or CodeConfig()
    if image is None or image.size == 0 or image.ndim != 3:
        return _empty_set(0, 0)
    h0, w0 = image.shape[:2]
    k = min(1.0, float(cfg.width) / float(max(1, w0)))
    if k < 0.999:
        small = cv2.resize(image, (max(8, int(round(w0 * k))), max(8, int(round(h0 * k)))), interpolation=cv2.INTER_AREA)
    else:
        small = image
        k = 1.0
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green_hue = (hh >= cfg.green_h[0]) & (hh <= cfg.green_h[1])
    green = green_hue & (ss > cfg.green_s_min) & (vv > 25)
    layers = (LAYER_BRIGHT, (ss < cfg.bright_s_max) & (vv > cfg.bright_v_min)), (LAYER_DARK, (vv < cfg.dark_v_max) & ~(green_hue & (ss > 70))), (LAYER_WARM, (hh >= cfg.warm_h[0]) & (hh <= cfg.warm_h[1]) & (ss > cfg.color_s_min) & (vv > 80)), (LAYER_RED, ((hh < cfg.warm_h[0]) | (hh > 170)) & (ss > cfg.color_s_min + 10) & (vv > 70)), (LAYER_BLUE, (hh >= cfg.blue_h[0]) & (hh <= cfg.blue_h[1]) & (ss > cfg.color_s_min) & (vv > 60))
    pts_l, code_l, asz_l, ash_l, size_l, area_l = [], [], [], [], [], []
    for layer, mask in layers:
        res = _blob_units(mask, layer, k, cfg)
        if res is not None:
            pts, code, asz, ash, size, area = res
            pts_l.append(pts)
            code_l.append(code)
            asz_l.append(asz)
            ash_l.append(ash)
            size_l.append(size)
            area_l.append(area)
    if pts_l:
        points = np.vstack(pts_l)
        codes = np.concatenate(code_l)
        alt_size = np.concatenate(asz_l)
        alt_shape = np.concatenate(ash_l)
        sizes = np.concatenate(size_l)
        areas = np.concatenate(area_l)
        if points.shape[0] > cfg.max_units:
            order = np.argsort(-areas, kind='stable')[:cfg.max_units]
            points, codes = points[order], codes[order]
            alt_size, alt_shape, sizes = alt_size[order], alt_shape[order], sizes[order]
    else:
        points = np.zeros((0, 2), np.float64)
        codes = alt_size = alt_shape = np.zeros(0, np.int64)
        sizes = np.zeros(0, np.float64)
    node_sets = [_trace_units(vv, green, k, cfg)]
    for layer, mask in layers:
        node_sets.append(_big_nodes(mask, layer, k, cfg))
    node_sets.append(_board_nodes(small, k, cfg))
    for trace in node_sets:
        if trace is not None:
            t_pts, t_code, t_asz, t_ash, t_size = trace
            points = np.vstack([points, t_pts])
            codes = np.concatenate([codes, t_code])
            alt_size = np.concatenate([alt_size, t_asz])
            alt_shape = np.concatenate([alt_shape, t_ash])
            sizes = np.concatenate([sizes, t_size])
    if points.shape[0] == 0:
        return _empty_set(w0, h0)
    pa, pb, pd, pang = _build_pairs(points, cfg, w0, codes)
    return CodeSet(width=int(w0), height=int(h0), points=points.astype(np.float32), codes=codes.astype(np.int64), alt_size=alt_size.astype(np.int64), alt_shape=alt_shape.astype(np.int64), sizes=sizes.astype(np.float32), pair_a=pa, pair_b=pb, pair_dist=pd, pair_ang=pang)

def match_codes(query: 'CodeSet', ref: 'CodeSet', config: 'CodeConfig | None'=None) -> 'CodeMatch':
    '''组合码查表 + 平移投票 + RANSAC。返回 查询图 -> 参考图 的变换。'''

    cfg = config or CodeConfig()
    if query is None or ref is None:
        return CodeMatch(message='无基元')
    if query.count < cfg.min_inliers or ref.count < cfg.min_inliers:
        return CodeMatch(message='基元不足')
    rkeys, rowner = ref.index(cfg)
    qkeys, qowner = query.query(cfg)
    if rkeys.size == 0 or qkeys.size == 0:
        return CodeMatch(message='组合码不足')
    lo = np.searchsorted(rkeys, qkeys, side='left')
    hi = np.searchsorted(rkeys, qkeys, side='right')
    cnt = hi - lo
    valid = (cnt > 0) & (cnt <= cfg.max_bucket)
    if not np.any(valid):
        return CodeMatch(message='没有相同的组合码')
    cnt_v = cnt[valid]
    total = int(cnt_v.sum())
    starts = np.cumsum(cnt_v) - cnt_v
    offs = np.arange(total) - np.repeat(starts, cnt_v)
    ridx = rowner[np.repeat(lo[valid], cnt_v) + offs]
    qidx = np.repeat(qowner[valid], cnt_v)
    weight = np.repeat(1.0 / np.sqrt(cnt_v.astype(np.float64)), cnt_v)
    shift = ref.points[ridx].astype(np.float64) - query.points[qidx].astype(np.float64)
    b = float(cfg.vote_bin_px)
    gx = int(math.ceil((query.width + ref.width) / b)) + 4
    gy = int(math.ceil((query.height + ref.height) / b)) + 4
    ix = np.floor((shift[:, 0] + query.width) / b).astype(np.int64) + 2
    iy = np.floor((shift[:, 1] + query.height) / b).astype(np.int64) + 2
    inb = (ix >= 0) & (ix < gx) & (iy >= 0) & (iy < gy)
    if not np.any(inb):
        return CodeMatch(message='投票越界')
    grid = np.zeros((gy, gx), dtype=np.float32)
    np.add.at(grid, (iy[inb], ix[inb]), weight[inb].astype(np.float32))
    smooth = cv2.boxFilter(grid, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    py, px = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    peak = float(smooth[py, px])
    rest = smooth.copy()
    rest[max(0, py - 2):py + 3, max(0, px - 2):px + 3] = 0.0
    second = float(rest.max())
    ratio = peak / max(second, 1e-6)
    near = inb & (np.abs(ix - px) <= 1) & (np.abs(iy - py) <= 1)
    if not np.any(near):
        return CodeMatch(votes=peak, peak_ratio=ratio, message='峰值为空')
    wn = weight[near]
    center = (shift[near] * wn[:, None]).sum(axis=0) / max(float(wn.sum()), 1e-9)
    sel = (np.abs(shift[:, 0] - center[0]) <= 1.5 * b) & (np.abs(shift[:, 1] - center[1]) <= 1.5 * b)
    pair_id = np.unique(qidx[sel].astype(np.int64) * int(ref.count) + ridx[sel].astype(np.int64))
    qi = pair_id // int(ref.count)
    ri = pair_id % int(ref.count)
    if np.unique(qi).size < cfg.min_inliers:
        return CodeMatch(inliers=int(np.unique(qi).size), votes=peak, peak_ratio=ratio, message='一致的基元太少')
    src = query.points[qi].astype(np.float32)
    dst = ref.points[ri].astype(np.float32)
    matrix, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=float(cfg.ransac_px), maxIters=1000, confidence=0.995, refineIters=10)
    if matrix is None or mask is None:
        return CodeMatch(votes=peak, peak_ratio=ratio, message='RANSAC 失败')
    inl = mask.reshape(-1) > 0
    inliers = int(min(np.unique(qi[inl]).size, np.unique(ri[inl]).size))
    scale = math.sqrt(max(1e-12, abs(float(np.linalg.det(matrix[:, :2])))))
    angle = abs(math.degrees(math.atan2(float(matrix[(1, 0)]), float(matrix[(0, 0)]))))
    h3 = np.eye(3, dtype=np.float64)
    h3[:2, :] = matrix
    ok = inliers >= cfg.min_inliers and ratio >= cfg.min_peak_ratio and abs(scale - 1.0) <= cfg.max_scale_error and angle <= cfg.max_rotation_deg
    return CodeMatch(ok=bool(ok), matrix=h3, inliers=inliers, votes=peak, peak_ratio=float(ratio), src=src[inl], dst=dst[inl], message=f'基元码 {inliers} 个一致 / 峰值比 {ratio:.1f}')


'''AR模式表笔定位：两支表笔的笔尖分别压在某个元件框左右两端（或上下两端）的焊盘上 → 报出这个元件。

只看四边形线框外边缘的焊盘（框外约 1 mm 的带子，框内只留很小一点余量），其它画面一概不看。
不跟踪表笔、不画表笔轮廓，只判断“焊盘有没有被压住”。

1. 参考画面：板子停稳时记一张参考（这几帧先对齐再平均，框按这几帧的平均位姿算）；板子真的挪了才重记。
   抖动补偿：每帧用相位相关求出和参考画面的亚像素整体位移，把当前画面对齐回参考画面再比较，
   轻微抖动（笔压上去板子晃一下、桌面震动）不再当成“板子在动”，也不会在元件边缘产生假变化。
2. 焊盘：参考画面里每个完整可见的框，四条边外各取一条带子；带子里“比板子底色更银 / 更亮”的像素 = 焊盘。
   板子底色 = 整张画面的中位数，所以绿、黄、蓝等底色的板子都适用（纯白板子和白焊盘差别小，检出率低）。
3. 压住：当前画面和参考相比，某条焊盘带里变化像素足够多 = 这个焊盘被压住。
4. 判定：某框左右两端（或上下两端）的焊盘都被压住，框内变化很少（笔横压在框上不算），
   且两端都没有被大面积挡住（手指等）→ 命中。两端都被大面积挡住 → 不报，给出错误提示。
5. 持续：两支笔一直停在这两个焊盘上 → 每 repeat_s 再报一次（界面持续闪框、持续响）；
   笔一拿开，当次就停止，不等待。
'''

from __future__ import annotations
import math
import time
from dataclasses import dataclass, field
import cv2
import numpy as np
from pcb_ar.core.geo import BBox, as_homography
from pcb_ar.core.probe_regions import (RegionConfig, RegionSample, build_sample, fill_quad, score_sample)
_K2 = np.ones((2, 2), np.uint8)
_K3 = np.ones((3, 3), np.uint8)
_K5 = np.ones((5, 5), np.uint8)
_K7 = np.ones((7, 7), np.uint8)

@dataclass
class ProbeConfig:
    work_width: 'int' = 480
    init_frames: 'int' = 3
    still_frac: 'float' = 0.02
    moving_frac: 'float' = 0.25
    max_shift_px: 'float' = 12.0
    align_deadband_px: 'float' = 0.5
    move_window_frames: 'int' = 3
    move_window_px: 'float' = 2.0
    learn_shift_px: 'float' = 3.0
    pose_move_px: 'float' = 60.0
    max_change_frac: 'float' = 0.35
    diff_floor: 'float' = 22.0
    noise_k: 'float' = 5.0
    ring_mm: 'float' = 1.0
    ring_frame_frac: 'float' = 0.035
    ring_min_px: 'float' = 3.0
    min_box_px: 'float' = 3.0
    max_box_frac: 'float' = 0.7
    pad_inner_px: 'float' = 1.0
    pad_inner_frac: 'float' = 0.05
    pad_across_frac: 'float' = 0.15
    pad_sat_margin: 'float' = 40.0
    pad_v_margin: 'float' = 25.0
    pad_v_min: 'int' = 90
    pad_min_px: 'int' = 3
    pad_touch_px: 'int' = 2
    pad_touch_frac: 'float' = 0.04
    pad_touch_cap: 'float' = 4.0
    blocked_frac: 'float' = 0.5
    interior_max_frac: 'float' = 0.1
    corner_frac: 'float' = 0.15
    segment_frac: 'float' = 0.1
    strong_floor: 'float' = 60.0
    body_block_frac: 'float' = 0.35
    red_press_frac: 'float' = 0.2
    red_press_min_px: 'int' = 8
    speck_px: 'int' = 3
    tip_min_area: 'int' = 25
    tip_min_len: 'float' = 12.0
    tip_edge_band: 'int' = 3
    tip_aspect_min: 'float' = 3.0
    tip_local_frac: 'float' = 0.12
    tip_min_rel: 'float' = 0.5
    tip_max_halfwidth_frac: 'float' = 0.035
    tip_max_blobs: 'int' = 6
    tip_margin_px: 'float' = 6.0
    tip_margin_frac: 'float' = 0.2
    confirm_pct: 'float' = 1.0
    ncc_press: 'float' = 0.9
    cover_pct: 'float' = 40.0
    red_hold_frac: 'float' = 0.12
    release_grace_frames: 'int' = 2
    release_grace_s: 'float' = 0.3
    shadow_ratio_min: 'float' = 0.4
    shadow_ratio_max: 'float' = 1.05
    shadow_chroma_max: 'float' = 0.12
    shadow_ncc_min: 'float' = 0.6
    shadow_texture_std: 'float' = 6.0
    cover_frac: 'float' = 0.85
    dwell_s: 'float' = 0.15
    min_dwell_frames: 'int' = 3
    repeat_s: 'float' = 0.4
    bg_alpha: 'float' = 0.1
    maintain_interval_s: 'float' = 0.2
    absorb_s: 'float' = 8.0
    ghost_ratio: 'float' = 0.7
    ghost_interval_s: 'float' = 0.25

@dataclass
class ProbeHit:
    component_id: 'str'
    axis: 'str'
    timestamp: 'float'
    score: 'float' = 0.0
    repeat: 'bool' = False

@dataclass
class ProbeFrame:
    state: 'str'
    candidate: 'tuple[str, str] | None' = None
    hit: 'ProbeHit | None' = None
    message: 'str' = ''
    changed: 'int' = 0
    warning: 'str' = ''
    debug: 'str' = ''
    shift: 'float' = 0.0
    samples: 'list' = field(default_factory=list)
    tips: 'list' = field(default_factory=list)
    cost_ms: 'float' = 0.0

def _rect_sum(ii: 'np.ndarray', x0, y0, x1, y1):
    '''积分图上一批矩形 [x0, x1) × [y0, y1) 的和（坐标已裁到画面内）。'''

    return ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]

def _zone_sums(ii: 'np.ndarray', xa, ya, xb, yb, w: 'int', h: 'int'):
    '''一批矩形区域（处理分辨率坐标）的变化像素数、占比、面积。'''

    xa = np.clip(np.round(xa), 0, w).astype(np.int64)
    ya = np.clip(np.round(ya), 0, h).astype(np.int64)
    xb = np.maximum(np.clip(np.round(xb), 0, w).astype(np.int64), xa)
    yb = np.maximum(np.clip(np.round(yb), 0, h).astype(np.int64), ya)
    area = (xb - xa) * (yb - ya)
    count = _rect_sum(ii, xa, ya, xb, yb)
    return count, count / np.maximum(area, 1), area

def _fft_size(n: 'int') -> 'int':
    '''不超过 n 的、cv2 认为最优的偶数 DFT 尺寸（奇数尺寸会让 phaseCorrelate 报出假的 0.5 px）。'''

    for m in range(n - n % 2, 1, -2):
        if cv2.getOptimalDFTSize(m) == m:
            return m
    return max(2, n - n % 2)

def pad_mask(image: 'np.ndarray', config: 'ProbeConfig | None'=None) -> 'np.ndarray':
    '''焊盘（银 / 白 / 亮色金属）像素，uint8 0/1，相对板子底色判断，兼容绿、黄、蓝等底色的板子。
    底色 = 整张画面的中位数（板子大面积都是底色，焊盘和丝印只占一小部分）。
    焊盘 = 比底色明显更不饱和（银色）或明显更亮；太暗的（元件本体、深色丝印）不算。
    纯白板子和白焊盘差别很小，只能靠亮度差，检出率会低。'''

    cfg = config or ProbeConfig()
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    s, v = hsv[(..., 1)].astype(np.int16), hsv[(..., 2)].astype(np.int16)
    s_base = float(np.median(s))
    v_base = float(np.median(v))
    less_sat = s <= s_base - cfg.pad_sat_margin
    brighter = v >= v_base + cfg.pad_v_margin
    not_dark = v >= max(cfg.pad_v_min, 0.8 * v_base)
    pad = ((less_sat | brighter) & not_dark).astype(np.uint8)
    return cv2.morphologyEx(pad, cv2.MORPH_OPEN, _K2)

class _Pads:
    '''参考画面上每个完整可见框四条边外的焊盘带（处理分辨率坐标）。'''

    def __init__(self, shape: 'tuple[int, int]') -> 'None':
        self.ids = []
        self.box = np.zeros((0, 4))
        self.ring = 0.0
        self.counts = np.zeros((0, 4), np.int64)
        self.rects = np.zeros((0, 4, 4), np.int64)
        self.masks = []
        self.zone = np.zeros(shape, bool)


class ProbeDetector:
    def __init__(self, config: 'ProbeConfig | None'=None, region_config: 'RegionConfig | None'=None) -> 'None':
        self.config = config or ProbeConfig()
        self.region_config = region_config or RegionConfig()
        self._board_src = None
        self._board_gray = None
        self.reset()

    def reset(self) -> 'None':
        self._shape = None
        self._small_shape = None
        self._scale = 1.0
        self._fft = None
        self._window = None
        self._ref_fft = None
        self._ref = None
        self._ref_gray = None
        self._ref_pose = None
        self._poses = []
        self._threshold = self.config.diff_floor
        self._age = None
        self._prev_gray = None
        self._still = 0
        self._noise = []
        self._last_t = None
        self._pads = None
        self._pads_key = None
        self._cand_key = None
        self._cand_since = 0.0
        self._cand_frames = 0
        self._latched = None
        self._last_hit_t = -1000000000.0
        self._ghost_t = -1000000000.0
        self._maint_dt = 0.0
        self._debug_text = ''
        self._learn_frames = []
        self._valid = None
        self._shift = (0.0, 0.0)
        self._shift_hist = []
        self._miss = 0
        self._last_cand_t = None
        self._learn_sum = None
        self._learn_n = 0
        self._learn_prev_full = None
        self._noise_full_list = []
        self._small_masks = {}
        self._ref_full = None
        self._noise_full = 2.0
        self._samples = {}
        self._samples_key = None
        self._zone_mask = None

    def _drop_reference(self) -> 'None':
        self._ref = None
        self._ref_gray = None
        self._ref_pose = None
        self._poses.clear()
        self._age = None
        self._still = 0
        self._noise.clear()
        self._pads = None
        self._cand_key = None
        self._latched = None
        self._learn_frames = []
        self._prev_gray = None
        self._shift_hist = []
        self._miss = 0
        self._last_cand_t = None
        self._learn_sum = None
        self._learn_n = 0
        self._learn_prev_full = None
        self._noise_full_list = []
        self._small_masks = {}
        self._ref_full = None
        self._samples = {}
        self._samples_key = None
        self._zone_mask = None

    @property
    def has_background(self) -> 'bool':
        return self._ref is not None

    @property
    def pads(self) -> '_Pads | None':
        return self._pads

    def update(self, image: 'np.ndarray', pose: 'np.ndarray | None', boxes: 'list[tuple[str, BBox]]', timestamp: 'float | None'=None, mm_per_px: 'float'=0.0, regions: 'dict[str, list[BBox]] | None'=None, board_image: 'np.ndarray | None'=None) -> 'ProbeFrame':
        '''image：当前画面（BGR）；pose：板 → 画面（2x3 / 3x3，未定位为 None）；
        boxes：[(元件 id, 板坐标框)]；mm_per_px：板图每像素多少毫米（0 = 没标定）；
        regions：{元件 id: [红框1, 红框2]}（板坐标）。只用手动红框判断，不再做自动焊盘检测；
        每个元件必须正好两个红框（两端各一个）才参与检测。
        board_image：电路板地图（全局图）。给了就用地图图案把红框校正到焊盘的真实位置。'''

        start = time.perf_counter()
        frame = self._update(image, pose, boxes, timestamp, regions or {}, board_image)
        frame.cost_ms = (time.perf_counter() - start) * 1000.0
        return frame

    def _update(self, image, pose, boxes, timestamp, regions, board_image) -> 'ProbeFrame':
        self._set_board(board_image)
        cfg = self.config
        t = time.monotonic() if timestamp is None else float(timestamp)
        dt = 0.0 if self._last_t is None else min(0.5, max(0.0, t - self._last_t))
        self._last_t = t
        h0, w0 = image.shape[:2]
        if self._shape != (h0, w0):
            self.reset()
            self._last_t = t
            self._shape = h0, w0
            self._scale = min(1.0, cfg.work_width / float(max(1, w0)))
            sw, sh = max(1, int(round(w0 * self._scale))), max(1, int(round(h0 * self._scale)))
            self._small_shape = sh, sw
            self._fft = _fft_size(max(4, sw // 2)), _fft_size(max(4, sh // 2))
            self._window = cv2.createHanningWindow(self._fft, cv2.CV_32F)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        sh, sw = self._small_shape
        small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_LINEAR) if self._scale < 1.0 else image
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        pose_h = as_homography(pose) if pose is not None else None
        if self._ref is None:
            if pose_h is None:
                self._still = 0
                self._learn_frames = []
                self._learn_sum = None
                self._prev_gray = None
                return ProbeFrame('no_pose', message='未定位')
            gray_full = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if self._scale < 1.0 else gray
            return self._learn(small, gray, pose_h, gray_full)
        dx, dy = self._phase_shift_xy(gray)
        shift = math.hypot(dx, dy)
        pose_limit = max(cfg.pose_move_px, 1.5 * cfg.max_shift_px / max(self._scale, 1e-6))
        if shift > cfg.max_shift_px or (pose_h is not None and self._pose_shift(pose_h) > pose_limit):
            self._drop_reference()
            return ProbeFrame('moving', message='板子在动', shift=shift)
        self._shift = (dx, dy)
        small, gray, valid = self._align(small, gray, dx, dy)
        self._valid = valid
        prev = self._prev_gray
        self._prev_gray = gray
        motion_frac, motion = self._motion(gray, prev, valid)
        if motion_frac > cfg.moving_frac:
            self._drop_reference()
            return ProbeFrame('moving', message='板子在动', shift=shift)
        self._shift_hist.append((dx, dy))
        del self._shift_hist[:-(cfg.move_window_frames + 1)]
        ox, oy = self._shift_hist[0]
        if math.hypot(dx - ox, dy - oy) > cfg.move_window_px:
            # 板子被慢慢推着走：暂停判定，不停参考画面，停下即可恢复。
            self._cand_key = None
            return ProbeFrame('moving', message='板子在动', shift=shift)
        ref_u8 = cv2.convertScaleAbs(self._ref)
        ref_g = cv2.cvtColor(ref_u8, cv2.COLOR_BGR2GRAY)
        gain = float(np.median(gray[::4, ::4]) + 1.0) / float(np.median(ref_g[::4, ::4]) + 1.0)
        gain = min(1.25, max(0.8, gain))
        if abs(gain - 1.0) > 0.01:
            ref_u8 = cv2.convertScaleAbs(self._ref, alpha=gain)
        over = cv2.subtract(small, cv2.dilate(ref_u8, _K3))
        under = cv2.subtract(cv2.erode(ref_u8, _K3), small)
        ch = cv2.split(cv2.max(over, under))
        diff = cv2.max(cv2.max(ch[0], ch[1]), ch[2])
        diff = cv2.bitwise_and(diff, diff, mask=valid)
        change = (diff > self._threshold).astype(np.uint8)
        change_frac = float(np.count_nonzero(change)) / change.size
        if change_frac > cfg.max_change_frac:
            self._drop_reference()
            return ProbeFrame('moving', message='画面整体变化')
        if motion is None:
            motion = np.zeros_like(change)
        if change_frac > 0 and t - self._ghost_t >= cfg.ghost_interval_s:
            self._ghost_t = t
            if self._absorb_ghosts(small, change, gray):
                self._pads = None
        cand, blocked_ids, shown, tips_cur = None, [], [], []
        if regions and self._ref_pose is not None and self._ref_full is not None:
            items = [(cid, yb, regions[cid]) for cid, yb in boxes if len(regions.get(cid, [])) == 2]
            self._ensure_samples(items)
            d_full = (dx / self._scale, dy / self._scale)
            tips = self._find_tips(change) if self._samples else []
            cand, blocked_ids, shown = self._judge(change, tips, image, d_full)
            tips_cur = [
                ((x + 0.5) / self._scale - 0.5 + d_full[0], (y + 0.5) / self._scale - 0.5 + d_full[1])
                for x, y in tips
            ]
        else:
            self._debug_text = ''
        hit = self._decide(cand, t)
        warning = ''
        if blocked_ids and cand is None:
            warning = f'{blocked_ids[0]} 两端被大面积遮挡，表笔无法判断，请移开手指或笔杆'
        self._maint_dt += dt
        if self._maint_dt >= cfg.maintain_interval_s:
            zone = getattr(self, '_zone_mask', None)
            if zone is None:
                zone = np.zeros(change.shape, bool)
            keep = (change > 0) & zone
            self._maintain(small, change, diff, motion, self._maint_dt, keep)
            self._maint_dt = 0.0
        message = '就绪' if cand is None else f'{cand[0]} 两端被压住'
        return ProbeFrame('ready', cand, hit, message, 0, warning, self._debug_text, shift, shown, tips_cur)

    def _learn(self, small: 'np.ndarray', gray: 'np.ndarray', pose_h: 'np.ndarray', gray_full: 'np.ndarray | None'=None) -> 'ProbeFrame':
        '''等板子停稳记参考：这一段静止的各帧都先对齐到第一帧（抵消轻微抖动），停稳 init_frames 帧后取平均。
        原图分辨率灰度也一起记（按整数像素对齐，不插值，不变糊），红框取样和打分用它。'''

        cfg = self.config
        if gray_full is None:
            gray_full = gray
        def restart() -> 'ProbeFrame':
            self._still = 1
            self._noise.clear()
            self._poses = [pose_h]
            self._ref_fft = self._crop_fft(gray)
            self._learn_frames = [small.astype(np.float32)]
            self._learn_sum = gray_full.astype(np.float32)
            self._learn_n = 1
            self._learn_prev_full = gray_full
            self._noise_full_list = []
            self._prev_gray = gray
            return ProbeFrame('learning', message='等板子停稳')

        if self._still == 0 or not self._learn_frames or self._prev_gray is None:
            return restart()
        dx, dy = self._phase_shift_xy(gray)
        shift = math.hypot(dx, dy)
        if shift > cfg.learn_shift_px:
            return restart()
        a_small, a_gray, valid = self._align(small, gray, dx, dy)
        motion_frac, _motion = self._motion(a_gray, self._prev_gray, valid)
        if motion_frac > cfg.still_frac:
            return restart()
        diff = cv2.absdiff(a_gray, self._prev_gray)[valid > 0]
        if diff.size:
            self._noise.append(float(np.median(diff[::4])) / 0.674 / math.sqrt(2.0))
        self._prev_gray = a_gray
        self._learn_frames.append(a_small.astype(np.float32))
        aligned_full = self._shift_int(gray_full, dx / self._scale, dy / self._scale)
        step = max(1, int(round(1.0 / max(self._scale, 1e-6))))
        if self._learn_prev_full is not None and self._learn_prev_full.shape == aligned_full.shape:
            d = cv2.absdiff(aligned_full[::step, ::step], self._learn_prev_full[::step, ::step])
            self._noise_full_list.append(float(np.median(d)) / 0.674 / math.sqrt(2.0))
        self._learn_prev_full = aligned_full
        if self._learn_sum is None:
            self._learn_sum = aligned_full.astype(np.float32)
            self._learn_n = 1
        else:
            cv2.accumulate(aligned_full, self._learn_sum)
            self._learn_n += 1
        self._poses.append(pose_h)
        self._still += 1
        if self._still < cfg.init_frames:
            return ProbeFrame('learning', message='等板子停稳', shift=shift)
        mean = np.mean(np.stack(self._learn_frames), axis=0)
        ref_small = np.clip(mean + 0.5, 0, 255).astype(np.uint8)
        self._set_reference(ref_small, cv2.cvtColor(ref_small, cv2.COLOR_BGR2GRAY))
        self._ref_full = cv2.convertScaleAbs(self._learn_sum, alpha=1.0 / max(1, self._learn_n))
        self._noise_full = float(np.median(self._noise_full_list)) if self._noise_full_list else 2.0
        self._learn_frames = []
        self._learn_sum = None
        self._learn_prev_full = None
        self._noise_full_list = []
        self._samples = {}
        self._samples_key = None
        self._prev_gray = self._ref_gray.copy()
        return ProbeFrame('ready', message='就绪', shift=shift)

    @staticmethod
    def _shift_int(img: 'np.ndarray', dx: 'float', dy: 'float') -> 'np.ndarray':
        '''整数像素平移 (-dx, -dy)（四舍五入，不插值）。'''

        ix, iy = int(round(dx)), int(round(dy))
        if ix == 0 and iy == 0:
            return img
        m = np.float32([[1, 0, -ix], [0, 1, -iy]])
        return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)

    def _set_board(self, board_image: 'np.ndarray | None') -> 'None':
        if board_image is self._board_src:
            return
        self._board_src = board_image
        if board_image is None:
            self._board_gray = None
            self._samples_key = None
            return
        self._board_gray = board_image if board_image.ndim == 2 else cv2.cvtColor(board_image, cv2.COLOR_BGR2GRAY)
        self._samples_key = None

    def _ensure_samples(self, items) -> 'None':
        '''参考画面记好后，按电路板地图取一次样（红框位置校正 + 参考灰度小块）；红框改了才重取。'''

        key = (id(self._board_gray),) + tuple(((cid, y.x, y.y, y.w, y.h) + tuple(((r.x, r.y, r.w, r.h) for r in reds)) for cid, y, reds in items))
        if key == self._samples_key:
            return
        self._samples_key = key
        self._samples = {}
        for cid, yellow, reds in items:
            s = build_sample(cid, yellow, reds, self._ref_pose, self._ref_full, self._board_gray, self.region_config)
            if s is not None:
                self._samples[cid] = s
        self._small_masks = {}
        if self._ref is not None:
            h, w = self._ref.shape[:2]
            zone = np.zeros((h, w), bool)
            sc = self._scale
            for cid, s in self._samples.items():
                x0, y0, x1, y1 = s.roi
                zone[int(y0 * sc):int(math.ceil(y1 * sc)), int(x0 * sc):int(math.ceil(x1 * sc))] = True
                qs = [(q + 0.5) * sc - 0.5 for q in s.quads]
                allq = np.concatenate(qs)
                sx0, sy0 = (int(max(0, math.floor(v))) for v in allq.min(axis=0))
                sx1 = int(min(w, math.ceil(allq[:, 0].max()) + 1))
                sy1 = int(min(h, math.ceil(allq[:, 1].max()) + 1))
                if not sx1 <= sx0:
                    if sy1 <= sy0:
                        continue
                masks = [fill_quad((sy1 - sy0, sx1 - sx0), q, (sx0, sy0)) for q in qs]
                self._small_masks[cid] = (sx0, sy0, sx1, sy1), masks
                continue
            self._zone_mask = zone

    def _find_tips(self, change: 'np.ndarray') -> 'list[tuple[int, int]]':
        '''在变化区域（处理分辨率，已对齐到参考画面）里找表笔尖，返回 [(x, y)]（处理分辨率像素）。

        表笔一定是从画面外伸进来的细长物体：
        1. 变化块碰到画面边缘 → 入口 = 碰边那段的中点；没碰边的只收细长的（长宽比 ≥ tip_aspect_min），入口 = 粗的那头；
        2. 笔尖 = 块里离入口最远的点（局部最远，两支笔连成一块时可以有两个）；
        3. 笔尖附近太粗的（手指、手掌、大片阴影）不算。
        光照变化、反光闪烁、亚像素抖动留下的碎边要么太小，要么不细长、不从边缘伸进来，都找不出笔尖。'''

        cfg = self.config
        fg = cv2.morphologyEx(change, cv2.MORPH_OPEN, _K2)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, _K3)
        h, w = fg.shape
        valid = self._valid if self._valid is not None and self._valid.shape == fg.shape else np.ones_like(fg)
        b = int(cfg.tip_edge_band)
        inner = cv2.erode(valid, np.ones((2 * b + 1, 2 * b + 1), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        band = (valid > 0) & (inner == 0)
        n, labels, stats, _c = cv2.connectedComponentsWithStats(fg, connectivity=8)
        if n <= 1:
            return []
        max_hw = cfg.tip_max_halfwidth_frac * w
        tips = []
        order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
        for i in order[:cfg.tip_max_blobs]:
            x, y, bw, bh, area = (int(v) for v in stats[i])
            if area < cfg.tip_min_area:
                break
            sub = labels[y:y + bh, x:x + bw] == i
            ys, xs = np.nonzero(sub)
            on_edge = band[y:y + bh, x:x + bw][ys, xs]
            if np.count_nonzero(on_edge) >= 2:
                ex, ey = float(xs[on_edge].mean()), float(ys[on_edge].mean())
            else:
                pts = np.column_stack([xs, ys]).astype(np.float32)
                _ctr, (rw, rh), _ang = cv2.minAreaRect(pts)
                if not min(rw, rh) < 1.0:
                    if max(rw, rh) / min(rw, rh) < cfg.tip_aspect_min:
                        continue
                mean = pts.mean(axis=0)
                _u, _s, vt = np.linalg.svd(pts - mean, full_matrices=False)
                axis = vt[0]
                proj = (pts - mean) @ axis
                lo, hi = float(proj.min()), float(proj.max())
                span = hi - lo
                fat_lo = np.count_nonzero(proj < lo + 0.2 * span) >= np.count_nonzero(proj > hi - 0.2 * span)
                ex, ey = (mean + axis * (lo if fat_lo else hi)).tolist()
            dist = np.hypot(xs - ex, ys - ey).astype(np.float32)
            dmax = float(dist.max())
            if dmax < cfg.tip_min_len:
                continue
            rr = max(2, int(round(cfg.tip_local_frac * dmax)))
            dmap = np.zeros(sub.shape, np.float32)
            dmap[ys, xs] = dist
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))
            local = sub & (dmap >= cv2.dilate(dmap, kernel) - 0.5) & (dmap >= cfg.tip_min_rel * dmax)
            cy, cx = np.nonzero(local)
            if cx.size == 0:
                continue
            thick = cv2.distanceTransform(sub.astype(np.uint8), cv2.DIST_L2, 3)
            seen = []
            found = 0
            for j in np.argsort(-dmap[cy, cx]):
                px, py = int(cx[j]), int(cy[j])
                if any(((px - qx) ** 2 + (py - qy) ** 2 < (2 * rr) ** 2 for qx, qy in seen)):
                    continue
                seen.append((px, py))
                r2 = 2 * rr
                win = thick[max(0, py - r2):py + r2 + 1, max(0, px - r2):px + r2 + 1]
                if float(win.max()) > max_hw:
                    continue
                tips.append((x + px, y + py))
                found += 1
                if not found >= 2:
                    if not len(seen) >= 6:
                        continue
                break
            continue
        return tips

    def _judge(self, change: 'np.ndarray', tips: 'list[tuple[int, int]]', image: 'np.ndarray', d_full: 'tuple[float, float]'):
        '''笔尖 → 红框：每个笔尖只归一个红框（离得最近 / 压得最深的那个）；元件两个红框都有笔尖、
        且原图灰度确认框里确实变了 → 候选。返回 (候选 (元件 id, 轴) 或 None, 两端都被盖住的元件 id, 显示用取样信息)。'''

        cfg = self.config
        sc = self._scale
        owner = {}
        for tx, ty in tips:
            p = (tx + 0.5) / sc - 0.5, (ty + 0.5) / sc - 0.5
            best = None
            for cid, s in self._samples.items():
                for i, q in enumerate(s.quads):
                    short = min(float(np.ptp(q[:, 0])), float(np.ptp(q[:, 1])))
                    margin = max(cfg.tip_margin_px, 2.5 / sc, cfg.tip_margin_frac * short)
                    sd = cv2.pointPolygonTest(q.astype(np.float32).reshape(-1, 1, 2), p, True)
                    if sd >= -margin and (best is None or sd > best[0]):
                        best = sd, cid, i
            if best is None:
                continue
            key = best[1], best[2]
            owner[key] = max(owner.get(key, -1000000000.0), best[0])
            continue
        parts = []
        shown = []
        blocked = []
        best_c = None
        for cid, s in self._samples.items():
            pcts = [0.0, 0.0]
            entry = self._small_masks.get(cid)
            if entry is not None:
                (x0, y0, x1, y1), masks = entry
                roi = change[y0:y1, x0:x1] > 0
                for i, m in enumerate(masks):
                    if m.shape == roi.shape:
                        total = int(np.count_nonzero(m))
                        pcts[i] = 100.0 * np.count_nonzero(roi & m) / total if total else 0.0
            tip = [(cid, 0) in owner, (cid, 1) in owner]
            covered = [pcts[i] >= cfg.cover_pct and not tip[i] for i in (0, 1)]
            ncc = [None, None]
            ok = [False, False]
            if any(tip):
                score = score_sample(s, image, d_full, self._noise_full, self.region_config)
                if score is not None:
                    for i in (0, 1):
                        if tip[i]:
                            ncc[i] = score.ncc[i]
                            ok[i] = score.raw[i] >= cfg.confirm_pct or score.ncc[i] <= cfg.ncc_press
            pressed = tip[0] and tip[1] and ok[0] and ok[1] and not (covered[0] or covered[1])
            info = {'cid': cid, 'quads': [q + np.float64(d_full) for q in s.quads], 'scores': pcts, 'tips': tip, 'ncc': ncc, 'pressed': pressed, 'refined': s.refined, 'match': s.match, 'offset': s.offset}
            shown.append(info)
            fix = f'校正{s.offset[0]:+.1f},{s.offset[1]:+.1f}px 匹配{s.match:.2f}' if s.refined else f'未校正(匹配{s.match:.2f})' if self._board_gray is not None else '未校正(无地图)'
            mark = ''.join(('●' if v else '-' for v in tip))
            rel = '/'.join(('-' if v is None else f'{v:.2f}' for v in ncc))
            head = f'{cid}: A{pcts[0]:.0f} B{pcts[1]:.0f} 笔尖{mark} 相关{rel} {fix}'
            if covered[0] and covered[1]:
                blocked.append(cid)
                parts.append(head + ' 两端被盖住')
                continue
            if covered[0] or covered[1]:
                parts.append(head + ' 一端被盖住')
                continue
            parts.append(head + (' 压住' if pressed else ''))
            if not pressed:
                continue
            depth = min(owner[cid, 0], owner[cid, 1])
            if best_c is not None and not depth > best_c[0]:
                continue
            best_c = depth, cid, 'lr' if s.lr else 'tb'
            continue
        self._debug_text = ' | '.join(parts)
        if best_c is None:
            return None, blocked, shown
        return (best_c[1], best_c[2]), blocked, shown

    def _align(self, small: 'np.ndarray', gray: 'np.ndarray', dx: 'float', dy: 'float'):
        '''当前画面平移 (-dx, -dy) 对齐回参考画面；返回对齐后的彩色 / 灰度画面和有效像素掩码（uint8 0/1）。'''

        h, w = gray.shape
        valid = np.ones((h, w), np.uint8)
        if math.hypot(dx, dy) < self.config.align_deadband_px:
            return small, gray, valid
        m = np.float32([[1, 0, -dx], [0, 1, -dy]])
        flags = cv2.INTER_LINEAR
        a_small = cv2.warpAffine(small, m, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
        a_gray = cv2.warpAffine(gray, m, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
        mx, my = int(math.ceil(abs(dx))) + 1, int(math.ceil(abs(dy))) + 1
        if dx > 0:
            valid[:, w - mx:] = 0
        else:
            valid[:, :mx] = 0
        if dy > 0:
            valid[h - my:, :] = 0
        else:
            valid[:my, :] = 0
        return a_small, a_gray, valid

    def _set_reference(self, small: 'np.ndarray', gray: 'np.ndarray') -> 'None':
        cfg = self.config
        self._ref = small.astype(np.float32)
        self._ref_gray = gray.copy()
        poses = np.stack(self._poses) if self._poses else None
        self._ref_pose = poses.mean(axis=0) if poses is not None else None
        noise = float(np.median(self._noise)) if self._noise else 2.0
        self._threshold = max(cfg.diff_floor, cfg.noise_k * noise)
        self._age = np.zeros(gray.shape, np.float32)
        self._ref_fft = self._crop_fft(gray)
        self._pads = None

    def _crop_fft(self, gray: 'np.ndarray') -> 'np.ndarray':
        half = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
        fw, fh = self._fft
        h, w = half.shape
        x0, y0 = (w - fw) // 2, (h - fh) // 2
        return half[y0:y0 + fh, x0:x0 + fw].astype(np.float32)

    def _phase_shift_xy(self, gray: 'np.ndarray') -> 'tuple[float, float]':
        '''当前画面相对参考画面的整体位移 (dx, dy)（处理分辨率像素，亚像素精度）：当前 ≈ 参考平移 (dx, dy)。'''

        if self._window is None or self._ref_fft is None:
            return (0.0, 0.0)
        cur = self._crop_fft(gray)
        (dx, dy), _resp = cv2.phaseCorrelate(self._ref_fft.copy(), cur.copy(), self._window)
        return 2.0 * float(dx), 2.0 * float(dy)

    def _phase_shift(self, gray: 'np.ndarray') -> 'float':
        '''和参考画面的整体位移大小（处理分辨率像素）。'''

        return float(math.hypot(*self._phase_shift_xy(gray)))

    def _motion(self, gray: 'np.ndarray', prev: 'np.ndarray | None', valid: 'np.ndarray | None'=None):
        '''相邻帧变化（两帧都已对齐到参考画面，允许 ±1 px 错位）。'''

        if prev is None or prev.shape != gray.shape:
            return (1.0, None)
        over = cv2.subtract(gray, cv2.dilate(prev, _K3))
        under = cv2.subtract(cv2.erode(prev, _K3), gray)
        motion = (cv2.max(over, under) > 0.6 * self._threshold).astype(np.uint8)
        if valid is not None:
            motion &= valid
        return float(np.count_nonzero(motion)) / motion.size, motion

    def _pose_shift(self, pose_h: 'np.ndarray') -> 'float':
        if self._ref_pose is None or self._shape is None:
            return 0.0
        h, w = self._shape
        corners = np.float64([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]]).T
        try:
            moved = pose_h @ (np.linalg.inv(self._ref_pose) @ corners)
        except np.linalg.LinAlgError:
            return float('inf')
        moved = moved[:2] / moved[2:3]
        return float(np.max(np.hypot(moved[0] - corners[0], moved[1] - corners[1])))

    @staticmethod
    def _boxes_key(boxes, mm_per_px: 'float') -> 'tuple':
        return (round(float(mm_per_px), 6),) + tuple(((c, b.x, b.y, b.w, b.h) for c, b in boxes))

    def _ring_px(self, pose_h: 'np.ndarray', width: 'int', mm_per_px: 'float') -> 'float':
        cfg = self.config
        if mm_per_px > 0:
            linear = math.sqrt(abs(float(np.linalg.det(pose_h[:2, :2]))))
            ring = cfg.ring_mm / mm_per_px * linear * self._scale
        else:
            ring = cfg.ring_frame_frac * width
        return max(cfg.ring_min_px, ring)

    def _build_pads(self, boxes, mm_per_px: 'float') -> '_Pads':
        cfg = self.config
        ref = self._ref
        shape = (1, 1) if ref is None else ref.shape[:2]
        pads = _Pads(shape)
        if not boxes or self._ref_pose is None or ref is None:
            return pads
        ref_u8 = cv2.convertScaleAbs(ref)
        h, w = ref_u8.shape[:2]
        pads.zone = np.zeros((h, w), bool)
        pad = pad_mask(ref_u8, cfg)
        m = self._ref_pose
        b = np.array([[x.x, x.y, x.w, x.h] for _c, x in boxes], np.float64)
        xs = np.stack([b[:, 0], b[:, 0] + b[:, 2], b[:, 0] + b[:, 2], b[:, 0]], axis=1)
        ys = np.stack([b[:, 1], b[:, 1], b[:, 1] + b[:, 3], b[:, 1] + b[:, 3]], axis=1)
        den = m[(2, 0)] * xs + m[(2, 1)] * ys + m[(2, 2)]
        fx = (m[(0, 0)] * xs + m[(0, 1)] * ys + m[(0, 2)]) / den * self._scale
        fy = (m[(1, 0)] * xs + m[(1, 1)] * ys + m[(1, 2)]) / den * self._scale
        x0, x1 = fx.min(axis=1), fx.max(axis=1)
        y0, y1 = fy.min(axis=1), fy.max(axis=1)
        bw, bh = x1 - x0, y1 - y0
        valid = (bw >= cfg.min_box_px) & (bh >= cfg.min_box_px) & (bw <= cfg.max_box_frac * w) & (bh <= cfg.max_box_frac * h) & (x0 >= 0) & (y0 >= 0) & (x1 <= w) & (y1 <= h)
        keep = np.nonzero(valid)[0]
        r = self._ring_px(m, w, mm_per_px)
        pads.ring = r
        pads.ids = [boxes[i][0] for i in keep]
        pads.box = np.stack([x0[keep], y0[keep], x1[keep], y1[keep]], axis=1)
        n = len(keep)
        pads.counts = np.zeros((n, 4), np.int64)
        pads.rects = np.zeros((n, 4, 4), np.int64)
        for k in range(n):
            bx0, by0, bx1, by1 = pads.box[k]
            ax = cfg.pad_across_frac * (bx1 - bx0)
            ay = cfg.pad_across_frac * (by1 - by0)
            ex = max(cfg.pad_inner_px, cfg.pad_inner_frac * (bx1 - bx0))
            ey = max(cfg.pad_inner_px, cfg.pad_inner_frac * (by1 - by0))
            specs = ((bx0 - r, by0 - ay, bx0 + ex, by1 + ay), ('x', bx0 - 2, bx0 + ex)), ((bx1 - ex, by0 - ay, bx1 + r, by1 + ay), ('x', bx1 - ex, bx1 + 2)), ((bx0 - ax, by0 - r, bx1 + ax, by0 + ey), ('y', by0 - 2, by0 + ey)), ((bx0 - ax, by1 - ey, bx1 + ax, by1 + r), ('y', by1 - ey, by1 + 2))
            side_masks = []
            for (rx0, ry0, rx1, ry1), (along, t0, t1) in enumerate(specs):
                ix0, (s, iy0) = int(max(0, math.floor(rx0))), enumerate(specs)
                ix1, iy1 = int(min(w, math.ceil(rx1))), int(min(h, math.ceil(ry1)))
                pads.rects[k, s] = ix0, iy0, ix1, iy1
                if ix1 - ix0 < 1 or iy1 - iy0 < 1:
                    side_masks.append(None)
                    continue
                pads.zone[iy0:iy1, ix0:ix1] = True
                sub = pad[iy0:iy1, ix0:ix1]
                if cv2.countNonZero(sub) < cfg.pad_min_px:
                    side_masks.append(None)
                    continue
                count, labels = cv2.connectedComponents(sub, connectivity=4)
                if along == 'x':
                    c0, c1 = int(max(0, math.floor(t0) - ix0)), int(max(0, math.ceil(t1) - ix0))
                    band = labels[:, c0:c1]
                else:
                    c0, c1 = int(max(0, math.floor(t0) - iy0)), int(max(0, math.ceil(t1) - iy0))
                    band = labels[c0:c1, :]
                lut = np.zeros(count, bool)
                lut[band.ravel()] = True
                lut[0] = False
                mask = lut[labels]
                total = int(np.count_nonzero(mask))
                if total < cfg.pad_min_px:
                    side_masks.append(None)
                    continue
                pads.counts[k, s] = total
                side_masks.append(cv2.dilate(mask.astype(np.uint8), _K7) > 0)
                continue
            pads.masks.append(side_masks)
            continue
        return pads

    def _score(self, change: 'np.ndarray'):
        '''返回 (候选 (元件 id, 轴) 或 None, 大面积挡住的框 id 列表, 被压住的框数)。'''

        cfg = self.config
        pads = self._pads
        if pads is None or not pads.ids:
            return None, [], 0
        h, w = change.shape
        n = len(pads.ids)
        x0, y0, x1, y1 = (pads.box[:, i] for i in range(4))
        bw, bh = x1 - x0, y1 - y0
        r = pads.ring
        ii = cv2.integral(change)
        def sums(rects):
            rects = np.asarray(rects, np.float64)
            rx0 = np.clip(np.round(rects[:, 0]), 0, w).astype(np.int64)
            ry0 = np.clip(np.round(rects[:, 1]), 0, h).astype(np.int64)
            rx1 = np.maximum(np.clip(np.round(rects[:, 2]), 0, w).astype(np.int64), rx0)
            ry1 = np.maximum(np.clip(np.round(rects[:, 3]), 0, h).astype(np.int64), ry0)
            area = (rx1 - rx0) * (ry1 - ry0)
            total = _rect_sum(ii, rx0, ry0, rx1, ry1)
            return total, total / np.maximum(area, 1)

        _, f_outer = sums([(x0 - r, y0, x0, y1), (x1, y0, x1 + r, y1), (x0, y0 - r, x1, y0), (x0, y1, x1, y1 + r)])
        blocked = (f_outer >= cfg.blocked_frac).T
        both = blocked[:, 0] & blocked[:, 1] | blocked[:, 2] & blocked[:, 3]
        blocked_ids = [pads.ids[i] for i in np.nonzero(both)[0]]
        pr = pads.rects
        strip_n, _ = sums([[pr[:, s, 0], pr[:, s, 1], pr[:, s, 2], pr[:, s, 3]] for s in range(4)])
        touched_px = np.zeros((n, 4), np.int64)
        for k, s in zip(*np.nonzero((strip_n.T > 0) & (pads.counts > 0))):
            ix0, iy0, ix1, iy1 = pr[k, s]
            touched_px[k, s] = int(np.count_nonzero(change[iy0:iy1, ix0:ix1][pads.masks[k][s]]))
        need = np.maximum(cfg.pad_touch_px, np.minimum(cfg.pad_touch_frac * pads.counts, cfg.pad_touch_cap))
        touched = (pads.counts > 0) & (touched_px >= need)
        changed = int(np.count_nonzero(touched.any(axis=1)))
        _, f_inside = sums([(x0 + 1, y0 + 1, x1 - 1, y1 - 1)])
        clean = f_inside[0] <= cfg.interior_max_frac
        _, f_corner = sums([(x0 - r, y0 - r, x0, y0), (x1, y0 - r, x1 + r, y0), (x0 - r, y1, x0, y1 + r), (x1, y1, x1 + r, y1 + r)])
        ya, yb = y0 + bh / 3, y0 + 2 * bh / 3
        xa, xb = x0 + bw / 3, x0 + 2 * bw / 3
        _, f_seg = sums([(x0 - r, y0, x0, ya), (x0 - r, ya, x0, yb), (x0 - r, yb, x0, y1), (x1, y0, x1 + r, ya), (x1, ya, x1 + r, yb), (x1, yb, x1 + r, y1), (x0, y0 - r, xa, y0), (xa, y0 - r, xb, y0), (xb, y0 - r, x1, y0), (x0, y1, xa, y1 + r), (xa, y1, xb, y1 + r), (xb, y1, x1, y1 + r)])
        passing = np.zeros((n, 4), bool)
        for s_, (ca, cb) in enumerate(((0, 2), (1, 3), (0, 1), (2, 3))):
            segs = (f_seg[3 * s_:3 * s_ + 3] >= cfg.segment_frac).sum(axis=0)
            passing[:, s_] = (f_corner[ca] >= cfg.corner_frac) & (f_corner[cb] >= cfg.corner_frac) & (segs >= 2)
        usable = touched & ~blocked & ~passing
        lr_ok = usable[:, 0] & usable[:, 1] & clean
        tb_ok = usable[:, 2] & usable[:, 3] & clean
        frac = touched_px / np.maximum(pads.counts, 1)
        lr_score = np.minimum(frac[:, 0], frac[:, 1])
        tb_score = np.minimum(frac[:, 2], frac[:, 3])
        use_tb = tb_ok & (~lr_ok | (tb_score > lr_score))
        ok = lr_ok | tb_ok
        if not ok.any():
            return None, blocked_ids, changed
        score = np.where(ok, np.where(use_tb, tb_score, lr_score), -1.0)
        k = int(np.argmax(score))
        return (pads.ids[k], 'tb' if use_tb[k] else 'lr'), blocked_ids, changed

    def _project(self, bboxes: 'list[BBox]'):
        '''板坐标框 → 处理分辨率下的轴对齐外接框（和参考画面的平均位姿）。'''

        m = self._ref_pose
        b = np.array([[x.x, x.y, x.w, x.h] for x in bboxes], np.float64)
        xs = np.stack([b[:, 0], b[:, 0] + b[:, 2], b[:, 0] + b[:, 2], b[:, 0]], axis=1)
        ys = np.stack([b[:, 1], b[:, 1], b[:, 1] + b[:, 3], b[:, 1] + b[:, 3]], axis=1)
        den = m[(2, 0)] * xs + m[(2, 1)] * ys + m[(2, 2)]
        fx = (m[(0, 0)] * xs + m[(0, 1)] * ys + m[(0, 2)]) / den * self._scale
        fy = (m[(1, 0)] * xs + m[(1, 1)] * ys + m[(1, 2)]) / den * self._scale
        return fx.min(axis=1), fx.max(axis=1), fy.min(axis=1), fy.max(axis=1)

    def _score_regions(self, strong: 'np.ndarray', items, raw=None, cur=None, ref=None):
        self._debug_text = ''
        parts = []
        try:
            result = self._score_regions_inner(strong, items, raw, parts, cur, ref)
        finally:
            self._debug_text = ' | '.join(parts)
        return result

    def _shadow_like(self, cur: 'np.ndarray', ref: 'np.ndarray') -> 'np.ndarray':
        '''一小块区域里“像阴影”的像素（bool）：三个通道按同一比例变暗 / 略变亮，且局部纹理和参考一致。
        纯平区域（没有纹理可比）一律不当阴影，避免把颜色接近的金属笔尖误当阴影排除。'''

        cfg = self.config
        c = cur.astype(np.float32) + 4.0
        r = ref.astype(np.float32) + 4.0
        ratio = c / r
        level = ratio.mean(axis=2)
        chroma = np.abs(ratio - level[(..., None)]).max(axis=2)
        gc = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gr = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
        k = (5, 5)
        mc, mr = cv2.blur(gc, k), cv2.blur(gr, k)
        vc = np.maximum(cv2.blur(gc * gc, k) - mc * mc, 0.0)
        vr = np.maximum(cv2.blur(gr * gr, k) - mr * mr, 0.0)
        cov = cv2.blur(gc * gr, k) - mc * mr
        ncc = cov / np.sqrt(vc * vr + 1e-6)
        textured = (vc >= cfg.shadow_texture_std ** 2) & (vr >= cfg.shadow_texture_std ** 2)
        return (level >= cfg.shadow_ratio_min) & (level <= cfg.shadow_ratio_max) & (chroma <= cfg.shadow_chroma_max) & textured & (ncc >= cfg.shadow_ncc_min)

    def _score_regions_inner(self, strong: 'np.ndarray', items, raw, parts: 'list[str]', cur=None, ref=None):
        '''手动红框判定（每个元件两个红框，两端各一个）。只看红框区域的变化，不做笔尖计算。
        strong：和参考相比明显变化的像素（表笔在焊盘上时，焊盘亮、表笔暗，所以主要是变暗）。
        1. 红框被手指 / 大块东西整块盖住（raw 几乎全变）的那一端不算；两端都盖住 → 错误提示；
        2. 黄框本体里强变化超过 body_block_frac → 元件被挡住大部分，不报；
        3. 两个红框之间（元件中间）强变化不超过 interior_max_frac，笔横压在元件上不算；
        4. 两个红框里强变化都占到 red_press_frac 以上 → 命中。
        返回 ((元件 id, 轴) 或 None, 两端都被盖住的元件 id 列表)。'''

        cfg = self.config
        h, w = strong.shape
        self._zone_mask = np.zeros((h, w), bool)
        if not items:
            return None, []
        geo = []
        for cid, yellow, reds in items:
            x0, x1, y0, y1 = self._project([yellow, reds[0], reds[1]])
            if (x0 >= 0).all() and (y0 >= 0).all():
                if not ((x1 <= w).all() and (y1 <= h).all()):
                    continue
                if (x1 - x0 < cfg.min_box_px).any() or (y1 - y0 < cfg.min_box_px).any():
                    continue
                ra = [(float(x0[i]), float(y0[i]), float(x1[i]), float(y1[i])) for i in (1, 2)]
                cxa, cya = (ra[0][0] + ra[0][2]) / 2, (ra[0][1] + ra[0][3]) / 2
                cxb, cyb = (ra[1][0] + ra[1][2]) / 2, (ra[1][1] + ra[1][3]) / 2
                lr = abs(cxa - cxb) >= abs(cya - cyb)
                if not lr or not cxa > cxb:
                    if not lr and cya > cyb:
                        ra = [ra[1], ra[0]]
                geo.append((cid, (float(x0[0]), float(y0[0]), float(x1[0]), float(y1[0])), ra, lr))
            continue
        strong = strong.copy()
        if cur is not None and ref is not None:
            for _cid, _yb, ra, _lr in geo:
                for ax0, ay0, ax1, ay1 in ra:
                    ix0, iy0 = int(max(0, math.floor(ax0))), int(max(0, math.floor(ay0)))
                    ix1, iy1 = int(min(w, math.ceil(ax1))), int(min(h, math.ceil(ay1)))
                    sub = strong[iy0:iy1, ix0:ix1]
                    if sub.size == 0 or not sub.any():
                        continue
                    sub[self._shadow_like(cur[iy0:iy1, ix0:ix1], ref[iy0:iy1, ix0:ix1])] = 0
                continue
        if cfg.speck_px > 1 and strong.any():
            n, labels, stats, _c = cv2.connectedComponentsWithStats(strong, connectivity=8)
            small_blob = stats[:, cv2.CC_STAT_AREA] < cfg.speck_px
            small_blob[0] = False
            if small_blob.any():
                strong[small_blob[labels]] = 0
        clean = cv2.dilate(strong, _K3)
        ii_s = cv2.integral(clean)
        ii_raw = cv2.integral(strong if raw is None else raw)
        def frac_in(ii, x0, y0, x1, y1):
            c, f, area = _zone_sums(ii, np.array([x0]), np.array([y0]), np.array([x1]), np.array([y1]), w, h)
            return float(c[0]), float(f[0]), float(area[0])

        held = {k[0] for k in (self._latched, self._cand_key) if k is not None}
        best = None
        blocked = []
        for cid, (bx0, by0, bx1, by1), ra, lr in geo:
            for ax0, ay0, ax1, ay1 in ra:
                self._zone_mask[int(ay0):int(np.ceil(ay1)), int(ax0):int(np.ceil(ax1))] = True
            covered = [frac_in(ii_raw, *r)[1] >= cfg.cover_frac for r in ra]
            if covered[0] and covered[1]:
                blocked.append(cid)
                parts.append(f'{cid}:整块被盖住')
                continue
            if covered[0] or covered[1]:
                parts.append(f'{cid}:一端被盖住')
                continue
            _c, body_f, _a = frac_in(ii_s, bx0, by0, bx1, by1)
            if body_f > cfg.body_block_frac:
                parts.append(f'{cid}:本体被挡{body_f:.0%}')
                continue
            if lr:
                mid = ra[0][2], by0, ra[1][0], by1
            else:
                mid = bx0, ra[0][3], bx1, ra[1][1]
            _c, mid_f, _a = frac_in(ii_s, *mid)
            if mid_f > cfg.interior_max_frac:
                parts.append(f'{cid}:中间{mid_f:.0%}')
                continue
            on_frac = cfg.red_hold_frac if cid in held else cfg.red_press_frac
            pressed = []
            for r in ra:
                c, f, area = frac_in(ii_s, *r)
                pressed.append(f >= on_frac and c >= cfg.red_press_min_px)
            fr = [frac_in(ii_s, *r)[1] for r in ra]
            stats = []
            dmap = getattr(self, '_dmap', None)
            if dmap is not None:
                for r in ra:
                    ix0, iy0 = int(max(0, np.floor(r[0]))), int(max(0, np.floor(r[1])))
                    ix1, iy1 = int(min(w, np.ceil(r[2]))), int(min(h, np.ceil(r[3])))
                    sub = dmap[iy0:iy1, ix0:ix1].ravel()
                    if not sub.size:
                        pass
            continue
            stats.append(f'中位{np.median(sub):.0f}/P90 {np.percentile(sub, 90):.0f}')
            continue
            parts.append(f'{cid}:红A{fr[0]:.0%} 红B{fr[1]:.0%} 中间{mid_f:.0%} 本体{body_f:.0%} 阈{getattr(self, '_dthr', 0):.0f} 差[{' ; '.join(stats)}]')
            if not all(pressed):
                continue
            score = min((frac_in(ii_s, *r)[1] for r in ra))
            if best is not None and not score > best[0]:
                continue
            best = score, cid, 'lr' if lr else 'tb'
            continue
        if best is None:
            return None, blocked
        return (best[1], best[2]), blocked

    def _decide(self, cand: 'tuple[str, str] | None', t: 'float') -> 'ProbeHit | None':
        """命中锁存。松开按墙上时钟（release_grace_s，默认 0.3 秒），
        不按“漏检了几帧”——后台线程若因上一帧未完成而跳过，两帧之间可能隔很久。"""
        cfg = self.config
        grace_s = float(getattr(cfg, 'release_grace_s', 0.3))
        if cand is None:
            self._cand_key = None
            if self._latched is not None:
                self._miss += 1
                last = self._last_cand_t
                if last is None:
                    last = t
                    self._last_cand_t = t
                if t - last >= grace_s:
                    self._latched = None
                    self._miss = 0
                    self._last_cand_t = None
            return None
        self._miss = 0
        self._last_cand_t = t
        if self._latched is not None and cand != self._latched:
            self._latched = None
        if cand == self._latched:
            if t - self._last_hit_t >= cfg.repeat_s:
                self._last_hit_t = t
                return ProbeHit(cand[0], cand[1], t, repeat=True)
            return None
        if cand != self._cand_key:
            self._cand_key = cand
            self._cand_since = t
            self._cand_frames = 1
            return None
        self._cand_frames += 1
        if t - self._cand_since >= cfg.dwell_s and self._cand_frames >= cfg.min_dwell_frames:
            self._latched = cand
            self._last_hit_t = t
            self._cand_key = None
            return ProbeHit(cand[0], cand[1], t)
        return None

    def _absorb_ghosts(self, small, change, gray) -> 'int':
        '''变化块的边界：当前画面没有边缘、参考画面有 → 东西已经拿走，是参考画面里留下的鬼影，并入参考。'''

        if self._ref_gray is None:
            return 0
        count, labels = cv2.connectedComponents(cv2.dilate(change, _K5), connectivity=8)
        if count <= 1:
            return 0
        edge = cv2.dilate(change, _K3) != cv2.erode(change, _K3)
        edge[:2, :] = False
        edge[-2:, :] = False
        edge[:, :2] = False
        edge[:, -2:] = False
        soft = cv2.GaussianBlur(change.astype(np.float32), (5, 5), 0)
        nx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, ksize=3)[edge]
        ny = cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=3)[edge]
        norm = np.sqrt(nx * nx + ny * ny) + 1e-6
        nx, ny = nx / norm, ny / norm
        def outline(img):
            gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)[edge]
            gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)[edge]
            return np.abs(gx * nx + gy * ny) - np.abs(gx * ny - gy * nx)

        lab = labels[edge].astype(np.int64)
        cur = np.bincount(lab, outline(gray), minlength=count)
        ref = np.bincount(lab, outline(self._ref_gray), minlength=count)
        npx = np.bincount(lab, minlength=count)
        ghost = (npx >= 4) & (ref > 0) & (cur < self.config.ghost_ratio * ref)
        ghost[0] = False
        if not ghost.any():
            return 0
        mask = ghost[labels] & (cv2.dilate(change, _K3) > 0)
        zone = getattr(self, '_zone_mask', None)
        if zone is not None:
            mask &= ~zone
        self._ref[mask] = small[mask]
        self._ref_gray[mask] = gray[mask]
        if self._age is not None:
            self._age[mask] = 0.0
        change[mask] = 0
        return int(ghost.sum())

    def _maintain(self, small, change, diff, motion, dt: 'float', keep=None) -> 'None':
        cfg = self.config
        if self._ref is None:
            return
        busy = cv2.dilate(((diff > 0.5 * self._threshold) | (motion > 0)).astype(np.uint8), _K5)
        quiet = (busy == 0).astype(np.uint8)
        valid = self._valid
        if valid is not None and valid.shape == quiet.shape:
            quiet &= valid
        cv2.accumulateWeighted(small, self._ref, cfg.bg_alpha, mask=quiet)
        if self._age is None:
            return
        static = (change > 0) & (motion == 0)
        if keep is not None:
            static &= ~keep
        self._age = np.where(static, self._age + dt, 0.0).astype(np.float32)
        old = self._age > cfg.absorb_s
        if old.any():
            self._ref[old] = small[old]
            self._ref_gray[old] = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)[old]
            self._age[old] = 0.0
            self._pads = None



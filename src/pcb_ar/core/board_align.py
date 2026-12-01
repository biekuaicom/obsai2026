'''电路板方向测量：画面里“横平竖直”的主方向相对画面的角度。

电路板上的板边、丝印线框、芯片和插座的边、绝大多数走线都是横平竖直的。
统计画面里所有边缘的方向（按 90° 折叠），最集中的那个方向就是电路板相对画面的
旋转角。它有两个用途：

* 拍照前提示用户把板子摆正（0° = 板边与画面边平行）；
* 每张照片都有一个不依赖“上一张”的绝对角度。逐张拼接时旋转误差会一张张累积，
  长方形的板子越拼越弯成扇形；有了绝对角度，累积误差就被消掉了。

画面里没有板边也能测（靠丝印、元件、走线），有板边时板边本身就是最强的直线。
'''

from __future__ import annotations
import cv2
import numpy as np
_BINS = 360

def _fold(angle: 'float') -> 'float':
    '''折叠到 (-45, 45]。'''

    return float((angle + 45.0) % 90.0 - 45.0)

def measure_alignment(image: 'np.ndarray', hint: 'float | None'=None, *, width: 'int'=640, fixed_tilt: 'tuple[float, float] | None'=None) -> 'tuple[float, float, tuple[float | None, float | None]]':
    '''返回 (角度, 可信度, 梯形量)。

    梯形量 = (横线角度随 y 的变化率, 竖线角度随 x 的变化率)，单位 度/半个画面宽；
    相机没有正对板面时不为 0。相机固定时它是常数，调用方可以把多帧的测量值
    取平均后通过 fixed_tilt 传回来，角度会更稳。

    角度单位为度，范围 (-45, 45]，正值表示板子在画面里顺时针偏转。
    可信度 0~1：有多少边缘集中在主方向上；低于约 0.15 说明画面里没有足够的直线。
    hint：已知的大致角度（度）。给出时优先取它附近的峰（避免被大量 45° 斜线带偏）。
    '''

    if image is None or image.size == 0:
        return (0.0, 0.0, (None, None))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    if w > width:
        k = width / float(w)
        gray = cv2.resize(gray, (width, max(8, int(round(h * k)))), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 2.0)
    gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(gx, gy)
    threshold = max(float(np.percentile(mag, 85)), 12.0)
    sel = mag >= threshold
    if int(np.count_nonzero(sel)) < 400:
        return (0.0, 0.0, (None, None))
    weight = mag[sel].astype(np.float64)
    theta = np.degrees(np.arctan2(gy[sel], gx[sel]).astype(np.float64)) % 90.0
    hist = np.bincount(np.minimum((theta * (_BINS / 90.0)).astype(np.int64), _BINS - 1), weights=weight, minlength=_BINS)
    kernel = np.array([1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0])
    padded = np.concatenate([hist[-3:], hist, hist[:3]])
    smooth = np.convolve(padded, kernel, mode='valid')
    peak_bin = int(np.argmax(smooth))
    if float(smooth[peak_bin]) < 4.0 * max(float(np.median(smooth)), 1e-9):
        return (0.0, 0.0, (None, None))
    if hint is not None:
        centers = (np.arange(_BINS) + 0.5) * (90.0 / _BINS)
        near = np.abs((centers - hint + 45.0) % 90.0 - 45.0) <= 5.0
        if np.any(near) and float(smooth[near].max()) >= 0.35 * float(smooth[peak_bin]):
            peak_bin = int(np.flatnonzero(near)[int(np.argmax(smooth[near]))])
    angle = (peak_bin + 0.5) * (90.0 / _BINS)
    ys, xs = np.nonzero(sel)
    gh, gw = gray.shape[:2]
    xn = (xs - gw / 2.0) / (gw / 2.0)
    yn = (ys - gh / 2.0) / (gw / 2.0)
    vertical = np.abs(gx[sel]) > np.abs(gy[sel])
    inside = None
    tilt = [0.0, 0.0] if fixed_tilt is None else [float(fixed_tilt[0]), float(fixed_tilt[1])]
    measured = [None, None]
    for window in (2.5, 1.5, 1.0, 0.8):
        delta = (theta - angle + 45.0) % 90.0 - 45.0
        model = np.where(vertical, tilt[1] * xn, tilt[0] * yn)
        inside = np.abs(delta - model) <= window
        if float(weight[inside].sum()) <= 0:
            return (0.0, 0.0, (None, None))
        parts = []
        for k, (family, coord) in enumerate(((~vertical, yn), (vertical, xn))):
            m = inside & family
            wsum = float(weight[m].sum())
            if wsum <= 0:
                pass
        continue
        c, d, wt = coord[m], delta[m], weight[m]
        cm = float((wt * c).sum() / wsum)
        dm = float((wt * d).sum() / wsum)
        var = float((wt * (c - cm) ** 2).sum() / wsum)
        slope = 0.0
        if var > 0.03:
            slope = float(np.clip((wt * (c - cm) * (d - dm)).sum() / wsum / var, -2.5, 2.5))
            measured[k] = slope
        slope = float(fixed_tilt[k]) if fixed_tilt is not None else 0.0
        tilt[k] = slope if fixed_tilt is not None else float(measured[k] or 0.0)
        parts.append((dm - slope * cm, wsum))
        continue
        if not parts:
            return (0.0, 0.0, (None, None))
        angle += sum((a * w for a, w in parts)) / sum((w for _a, w in parts))
        continue
    confidence = float(weight[inside].sum() / max(float(weight.sum()), 1e-9))
    return _fold(angle), confidence, (measured[0], measured[1])

def measure_orientation(image: 'np.ndarray', hint: 'float | None'=None, *, width: 'int'=640, min_length: 'float'=20.0) -> 'tuple[float, float]':
    '''电路板相对画面的绝对方向（度，(-45, 45]），用直线段而不是逐像素梯度。

    梯度直方图在 0°/90° 附近会被像素网格“吸”过去（实测把 -2.5° 量成 0°），
    并且圆焊盘、文字的底噪让可信度只有 0.05 左右。这里改用 LSD 直线段：
    板边、走线、丝印框、芯片/插座的边几乎都是横平竖直的长直线，按“长度^1.5”
    加权（长线说了算，焊盘/文字的短碎线几乎不起作用），按 90° 折叠后取峰，
    再在峰附近用加权平均细化到 0.1° 以内。

    可信度 = 峰附近 ±1.5° 内的直线（加权）占全部直线的比例，0~1；
    正常电路板照片 0.5~0.9，低于 0.25 时不要用。
    hint：已知的大致角度；峰不唯一时优先取它附近 ±3° 的峰。
    '''

    if image is None or image.size == 0:
        return (0.0, 0.0)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    scale = 1.0
    if w > width:
        scale = width / float(w)
        gray = cv2.resize(gray, (width, max(8, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    try:
        lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    except cv2.error:
        return (0.0, 0.0)
    if lines is None:
        return (0.0, 0.0)
    seg = lines.reshape(-1, 4).astype(np.float64)
    dx = seg[:, 2] - seg[:, 0]
    dy = seg[:, 3] - seg[:, 1]
    length = np.hypot(dx, dy)
    keep = length >= min_length * max(scale, 0.5)
    if int(np.count_nonzero(keep)) < 8:
        return (0.0, 0.0)
    ang = (np.degrees(np.arctan2(dy[keep], dx[keep])) + 45.0) % 90.0 - 45.0
    weight = length[keep] ** 1.5
    hist = np.bincount(np.minimum(((ang + 45.0) * (_BINS / 90.0)).astype(np.int64), _BINS - 1), weights=weight, minlength=_BINS)
    kernel = np.exp(-0.5 * (np.arange(-8, 9) / 3.0) ** 2)
    smooth = np.convolve(np.concatenate([hist[-8:], hist, hist[:8]]), kernel, mode='valid')
    centers = (np.arange(_BINS) + 0.5) * (90.0 / _BINS) - 45.0
    peak = float(centers[int(np.argmax(smooth))])
    if hint is not None:
        near = np.abs((centers - hint + 45.0) % 90.0 - 45.0) <= 3.0
        if np.any(near) and float(smooth[near].max()) >= 0.5 * float(smooth.max()):
            peak = float(centers[near][int(np.argmax(smooth[near]))])
    for window in (1.5, 0.8):
        res = (ang - peak + 45.0) % 90.0 - 45.0
        sel = np.abs(res) <= window
        total = float(weight[sel].sum())
        if total <= 0:
            return (0.0, 0.0)
        peak += float((weight[sel] * res[sel]).sum()) / total
    res = (ang - peak + 45.0) % 90.0 - 45.0
    confidence = float(weight[np.abs(res) <= 1.5].sum() / max(float(weight.sum()), 1e-9))
    return _fold(peak), confidence

def dominant_angle(image: 'np.ndarray', hint: 'float | None'=None, *, width: 'int'=640, fixed_tilt: 'tuple[float, float] | None'=None) -> 'tuple[float, float]':
    '''返回 (角度, 可信度)，说明见 measure_alignment。'''

    angle, confidence, _tilt = measure_alignment(image, hint, width=width, fixed_tilt=fixed_tilt)
    return angle, confidence

def relative_rotation(reference: 'float', current: 'float') -> 'float':
    '''两张图主方向之差（度），折叠到 (-45, 45]：把 current 图转到 reference 图需要的旋转。'''

    return _fold(reference - current)


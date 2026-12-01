'''不依赖 AI 模型的元件初分类：丝印文字规则 + 外观（颜色/引脚）规则。

结果只是“建议类别”，用来给框一个合理的位号前缀（电阻 R、电容 C…），最终以人工核对为准。

外观规则（显微镜下常见的贴片元件）：
* 黑色本体 + 长轴两端各一块白/银色焊端            -> 电阻 R
* 黄/橙色本体 + 两端焊端（钽电容）、米黄/棕色本体 + 两端焊端（MLCC） -> 电容 C
* 黑色本体 + 3 个引脚                             -> 三极管 Q
* 黑色本体 + 4 个以上引脚                          -> 芯片 U
看不出引脚时不下结论（返回 None），交给文字规则或人工。
'''

from __future__ import annotations
import re
from dataclasses import dataclass
import cv2
import numpy as np
from pcb_ar.core.geo import BBox
from pcb_ar.core.models import category_for_prefix

@dataclass
class PartGuess:
    category: 'str'
    prefix: 'str'
    confidence: 'float'
    reason: 'str'
    body: 'BBox | None' = None
    pins: 'int' = 0

_REFDES_PREFIXES = ('LED', 'RN', 'RV', 'FB', 'ZD', 'IC', 'CN', 'SW', 'BT', 'TP', 'JP', 'R', 'C', 'L', 'D', 'Q', 'U', 'J', 'Y', 'F', 'K', 'T')
_REFDES_RE = re.compile('^(' + '|'.join(_REFDES_PREFIXES) + ')([0-9OIl]{1,4})([A-Z]?)$')
_RES_CODE_RE = re.compile('^(\\d{3,4}|\\d+R\\d+|R\\d{2,3}|\\d{2}[A-HSXYZ])$')

def normalize_refdes(text: 'str') -> 'str':
    '''OCR 读到的位号规范化：去空格/标点、转大写，数字部分里的 O/I/l 改成 0/1。'''

    t = re.sub('[\\s_\\-\\.·:：]', '', text or '').upper()
    m = _REFDES_RE.match(t)
    if not m:
        return ''
    digits = m.group(2).replace('O', '0').replace('I', '1').replace('L', '1')
    if not digits.isdigit() or int(digits) == 0:
        return ''
    return f'{m.group(1)}{int(digits)}{m.group(3)}'

def classify_text(text: 'str') -> 'tuple[str, str, str, str]':
    '''丝印文字分类，返回 (kind, 位号, 前缀, 类别)。

    kind："refdes" 读到的是位号（R12、C3、U1…）；"value" 像贴片电阻代码（103、4R7）；"text" 其它文字。
    '''

    refdes = normalize_refdes(text)
    if refdes:
        prefix = re.match('^[A-Z]+', refdes).group(0)
        return 'refdes', refdes, prefix, category_for_prefix(prefix) or '候选元件'
    t = re.sub('\\s', '', text or '').upper()
    if _RES_CODE_RE.match(t):
        return ('value', '', 'R', '电阻')
    return ('text', '', 'TXT', '丝印文字')

def _components(mask: 'np.ndarray', min_area: 'int') -> 'list[tuple[int, int, int, int, int]]':
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[k])
        if area >= min_area:
            out.append((x, y, w, h, area))
    return out

def guess_part(image: 'np.ndarray', bbox: 'BBox', *, margin: 'float'=0.35) -> 'PartGuess | None':
    '''看 bbox（整板坐标）附近的颜色和引脚，猜元件类别；看不准返回 None。'''

    if image is None or image.size == 0 or bbox.w < 3 or bbox.h < 3:
        return
    H, W = image.shape[:2]
    m = max(3.0, margin * max(bbox.w, bbox.h))
    x0, y0 = int(max(0, bbox.x - m)), int(max(0, bbox.y - m))
    x1, y1 = int(min(W, bbox.x2 + m)), int(min(H, bbox.y2 + m))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    crop = image[y0:y1, x0:x1]
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[(..., 0)].astype(np.int32), hsv[(..., 1)].astype(np.int32), hsv[(..., 2)].astype(np.int32)
    bright = (v >= 165) & (s <= 80)
    dark = v <= 80
    yellow = (h >= 12) & (h <= 38) & (s >= 110) & (v >= 110)
    tan = (h >= 6) & (h <= 30) & (s >= 35) & (s < 110) & (v >= 70) & (v < 210) & ~bright
    ix0, iy0 = int(bbox.x - x0), int(bbox.y - y0)
    ix1, iy1 = int(np.ceil(bbox.x2 - x0)), int(np.ceil(bbox.y2 - y0))
    inner = np.zeros(crop.shape[:2], bool)
    inner[max(0, iy0):iy1, max(0, ix0):ix1] = True
    inner_area = max(1, int(inner.sum()))
    fractions = {'dark': float((dark & inner).sum()) / inner_area, 'yellow': float((yellow & inner).sum()) / inner_area, 'tan': float((tan & inner).sum()) / inner_area}
    kind = max(fractions, key=fractions.get)
    if fractions[kind] < 0.25:
        return
    body_mask = {'dark': dark, 'yellow': yellow, 'tan': tan}[kind]
    body_mask = cv2.morphologyEx(body_mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    bodies = _components(body_mask, 6)
    if not bodies:
        return
    bx, by, bw, bh, barea = max(bodies, key=(lambda c: c[4] * (2 if inner[c[1] + c[3] // 2, c[0] + c[2] // 2] else 1)))
    if barea < 0.15 * inner_area:
        return
    short = max(1, min(bw, bh))
    reach = max(2, int(round(short * 0.6)))
    zone = bx - reach, by - reach, bx + bw + reach, by + bh + reach
    pins = []
    for px, py, pw, ph, parea in _components(bright & ~body_mask, max(3, int(barea * 0.01))):
        cx, cy = px + pw / 2.0, py + ph / 2.0
        if zone[0] <= cx <= zone[2]:
            if not zone[1] <= cy <= zone[3]:
                continue
        if parea > barea * 1.5:
            continue
        inside = bx + bw * 0.2 < cx < bx + bw * 0.8 and by + bh * 0.2 < cy < by + bh * 0.8
        if inside:
            continue
        pins.append((cx, cy, px, py, pw, ph))
    n = len(pins)
    ux0, uy0, ux1, uy1 = bx, by, bx + bw, by + bh
    for _, _, px, py, pw, ph in pins:
        ux0, uy0 = min(ux0, px), min(uy0, py)
        ux1, uy1 = max(ux1, px + pw), max(uy1, py + ph)
    body = BBox(ux0 + x0, uy0 + y0, ux1 - ux0, uy1 - uy0)
    def opposite_ends() -> 'bool':
        if n != 2:
            return False
        (ax, ay, *_), (cx2, cy2, *_) = pins
        bcx, bcy = bx + bw / 2.0, by + bh / 2.0
        horizontal = abs(ax - cx2) >= abs(ay - cy2)
        if horizontal:
            return (ax - bcx) * (cx2 - bcx) < 0 and abs(ax - cx2) >= bw * 0.6
        return (ay - bcy) * (cy2 - bcy) < 0 and abs(ay - cy2) >= bh * 0.6

    if opposite_ends():
        if kind == 'dark':
            return PartGuess('电阻', 'R', 0.6, '黑色本体 + 两端白色焊端', body, n)
        if kind == 'yellow':
            return PartGuess('电容', 'C', 0.55, '黄色本体 + 两端焊端（钽电容）', body, n)
        return PartGuess('电容', 'C', 0.5, '米黄/棕色本体 + 两端焊端（贴片电容）', body, n)
    if kind == 'dark' and n == 3:
        return PartGuess('三极管', 'Q', 0.45, '黑色本体 + 3 个引脚', body, n)
    if kind == 'dark' and n >= 4:
        return PartGuess('芯片', 'U', 0.45, f'黑色本体 + {n} 个引脚', body, n)


'''AI 识别后台线程与结果写入工程。'''

from __future__ import annotations
import math
import traceback
from pathlib import Path
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from pcb_ar.core.geo import (BBox, bbox_contains_ratio, bbox_iou)
from pcb_ar.core.models import (STATUS_PENDING, Component, Project, new_component, refdes_prefix)
from pcb_ar.core.recognition import (RecognitionResult, RecognitionUnavailable, recognize_board)
AI_SOURCES = ('ai', 'ocr')

class RecognitionThread(QThread):
    progress = pyqtSignal(int, int, str)
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)
    def __init__(self, image: 'np.ndarray', model_path: 'Path | None', *, do_text: 'bool'=True, detector_scale: 'float'=1.0, region: 'BBox | None'=None, margin: 'float'=0.25, target_id: 'str'='', mode: 'str'='', parent=None) -> 'None':
        '''region：只识别整板图里的这一块（右键框选识别）。image 仍传整板图，线程里裁剪。

        target_id / mode：对某个已有的框“重新识别”（mode = "ocr" 或 "ai"），结果写回这个框。
        '''

        super().__init__(parent)
        self.image = image
        self.model_path = model_path
        self.do_text = do_text
        self.detector_scale = detector_scale
        self.region = region
        self.margin = margin
        self.target_id = target_id
        self.mode = mode
        self._cancel = False

    def cancel(self) -> 'None':
        self._cancel = True

    def run(self) -> 'None':
        try:
            image, dx, dy = self.image, 0, 0
            if self.region is not None:
                image, dx, dy = crop_with_margin(self.image, self.region, self.margin)
            result = recognize_board(image, model_path=self.model_path, do_objects=self.model_path is not None, do_text=self.do_text, detector_scale=self.detector_scale, progress=self.progress.emit, cancelled=(lambda: self._cancel))
            if self._cancel:
                self.failed.emit('')
                return
            if self.region is not None:
                result.shifted(dx, dy).restricted_to(self.region)
            self.finished_ok.emit(result)
            return
        except RecognitionUnavailable as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f'AI 识别失败：{exc}\n{traceback.format_exc(limit=2)}')


def crop_with_margin(image: 'np.ndarray', region: 'BBox', margin: 'float'=0.25) -> 'tuple[np.ndarray, int, int]':
    '''裁出 region 加四周外边距（至少 24 px，让边上的元件和文字是完整的）。返回 (裁剪图, x0, y0)。'''

    H, W = image.shape[:2]
    m = max(24.0, margin * max(region.w, region.h))
    x0, y0 = int(max(0, math.floor(region.x - m))), int(max(0, math.floor(region.y - m)))
    x1, y1 = int(min(W, math.ceil(region.x2 + m))), int(min(H, math.ceil(region.y2 + m)))
    return image[y0:y1, x0:x1].copy(), x0, y0

def _overlaps_existing(project: 'Project', bbox: 'BBox', threshold: 'float') -> 'bool':
    if threshold <= 0:
        return False
    for comp in project.components:
        if bbox_iou(bbox, comp.bbox) >= threshold or bbox_contains_ratio(bbox, comp.bbox) >= 0.85:
            return True
    return False

def _link_radius(text_box: 'BBox', obj_box: 'BBox') -> 'float':
    return max(3.0 * max(text_box.h, 4.0), 1.5 * max(obj_box.w, obj_box.h))

def apply_recognition(project: 'Project', result: 'RecognitionResult', *, replace_pending: 'bool'=True, skip_overlap: 'float'=0.0) -> 'tuple[int, int, int]':
    '''把识别结果写成待核对的标注。返回 (新增元件数, 新增文字类标注数, 删除的旧 AI 结果数)。

    编码规则（位号整个工程唯一）：
    * 元件按类别编号：电阻 R1、R2…，电容 C1、C2…，认不出类别的是 X1、X2…；
    * 丝印上读到位号（R12、C3、U1）：附近有同类/未分类的元件框就把它命名为该位号，否则按该位号新建
      一个框在丝印处的元件；位号已被占用时改用同前缀的下一个空号；
    * 元件本体上的电阻代码（103、4R7）且外观像电阻/电容：按该类别编号，框取元件本体；
    * 其余文字：TXT1、TXT2…
    replace_pending：先删掉上一次 AI 识别留下、还没人工核对过的结果，避免重复。
    skip_overlap：>0 时跳过和已有标注重叠（IoU ≥ 该值）的结果，框选区域补识别时用。
    '''

    removed = 0
    if replace_pending:
        before = len(project.components)
        project.components = [c for c in project.components if c.source not in AI_SOURCES if c.status != STATUS_PENDING]
        removed = before - len(project.components)
    n_obj = 0
    created_objects = []
    for det in result.objects:
        if _overlaps_existing(project, det.bbox, skip_overlap):
            continue
        note = f'AI 识别 {det.label} · 置信度 {det.confidence:.2f}'
        if det.hint:
            note += f' · 外观：{det.hint}'
        comp = new_component(project.next_refdes(det.prefix), det.bbox, category=det.category, note=note, source='ai', code_origin='auto')
        comp.angle = float(det.angle or 0.0)
        if det.polygon:
            comp.extended['轮廓'] = ' '.join((f'{x:.0f},{y:.0f}' for x, y in det.polygon))
        project.add_component(comp)
        created_objects.append(comp)
        n_obj += 1
        continue
    from pcb_ar.core.part_guess import classify_text
    n_txt = 0
    linked = set()
    for txt in result.texts:
        kind, refdes, prefix, category = txt.kind, txt.refdes, txt.prefix, txt.category
        if not kind:
            kind, refdes, prefix, category = classify_text(txt.text)
            if kind == 'value':
                kind, prefix, category = 'text', 'TXT', '丝印文字'
        if kind == 'refdes':
            target = _nearest_object(created_objects, txt.bbox, prefix, linked)
            free = project.find_by_refdes(refdes) is None
            if target is not None:
                if free:
                    target.refdes = refdes
                    target.code_origin = 'silk'
                    if target.category in ('候选元件', '未分类'):
                        target.category = category
                    target.core[2].value = (target.core[2].value + f' · 丝印位号 {txt.text}').strip(' ·')
                    linked.add(target.id)
                    continue
            box = txt.bbox
            if _overlaps_existing(project, box, skip_overlap):
                continue
            code = refdes if free else project.next_refdes(prefix)
            comp = new_component(code, box, category=category, note=f'丝印位号 {txt.text} · 置信度 {txt.confidence:.2f} · 框在丝印处，可拖到元件本体上', source='ocr', code_origin='silk' if free else 'auto')
            comp.extended['丝印'] = txt.text
        elif kind == 'value':
            box = txt.body or txt.bbox
            if _overlaps_existing(project, box, skip_overlap):
                continue
            comp = new_component(project.next_refdes(prefix), box, category=category, value=txt.text, note=f'本体印字 {txt.text}' + (f' · 外观：{txt.hint}' if txt.hint else ''), source='ocr', code_origin='auto')
        else:
            if _overlaps_existing(project, txt.bbox, skip_overlap):
                continue
            comp = new_component(project.next_refdes('TXT'), txt.bbox, category='丝印文字', value=txt.text, note=f'文字识别 · 置信度 {txt.confidence:.2f}', source='ocr', code_origin='auto')
        project.add_component(comp)
        n_txt += 1
        continue
    project.extra['ai_recognition'] = {'model': result.model_name, 'objects': n_obj, 'texts': n_txt, 'linked_refdes': len(linked), 'mirrored_text': bool(result.mirrored_text), 'elapsed_sec': round(float(result.elapsed_sec), 1)}
    project.touch()
    return n_obj, n_txt, removed

def apply_to_component(project: 'Project', component_id: 'str', result: 'RecognitionResult', mode: 'str', image: 'np.ndarray | None'=None) -> 'str':
    '''把对某个框的“重新识别”结果写回这个框（框的位置/大小不动）。返回给用户看的一句话。

    * OCR：丝印位号（R12）→ 改位号（空闲时）和类型；印字（103、4R7）→ 写进“参数”；其余文字写进“参数”
      （丝印文字框）或扩展字段“识别文字”。
    * AI：取和这个框重叠最多的检测结果定类型；模型只说“有元件”或没检测到时，按外观（颜色/引脚）判断。
    类型变了而位号是程序给的，就换成新类型的下一个位号（已有 R2 就给 R3）。
    '''

    from pcb_ar.core.models import prefix_for_category
    from pcb_ar.core.part_guess import classify_text, guess_part
    comp = project.find_by_id(component_id)
    if comp is None:
        return '找不到这个元件（可能已被删除）。'
    old_refdes, old_category = comp.refdes, comp.category
    found = []
    new_category = ''
    if mode == 'ocr':
        texts = sorted(result.texts, key=(lambda t: (t.bbox.y, t.bbox.x)))
        if not texts:
            return f'{comp.refdes}：框里没有读到文字（可以把框拉大一点再试，或改用 AI 识别）。'
        joined = ' '.join((t.text for t in texts))
        comp.extended['识别文字'] = joined
        found.append(f'读到“{joined}”')
        refdes_hits = []
        values = []
        for t in texts:
            kind, refdes, _prefix, category = classify_text(t.text)
            if kind == 'refdes':
                refdes_hits.append((refdes, category))
            else:
                if kind != 'value':
                    continue
                values.append(t.text)
        if comp.category == '丝印文字' and not refdes_hits:
            comp.core[0].value = joined
        elif refdes_hits:
            refdes, category = refdes_hits[0]
            if category:
                new_category = category
            if project.find_by_refdes(refdes) is None or project.find_by_refdes(refdes) is comp:
                project.rename_component(comp.id, refdes, origin='silk')
            else:
                found.append(f'丝印位号 {refdes} 已被别的元件占用，没有改位号')
        if values:
            comp.core[0].value = values[0]
            if comp.category in ('候选元件', '未分类', '丝印文字'):
                if image is not None:
                    guess = guess_part(image, comp.bbox)
                    if guess is not None:
                        new_category = guess.category
        elif comp.category != '丝印文字':
            if not refdes_hits and not comp.core[0].value:
                comp.core[0].value = joined
    else:
        best, best_score = None, 0.0
        for det in result.objects:
            score = bbox_iou(det.bbox, comp.bbox) + 0.5 * bbox_contains_ratio(det.bbox, comp.bbox)
            if score > best_score:
                best, best_score = det, score
        if best is not None:
            found.append(f'AI：{best.label} {best.confidence:.2f}')
            if best.prefix != 'X':
                new_category = best.category
                if best.hint:
                    found.append(f'外观：{best.hint}')
        if not new_category and image is not None:
            guess = guess_part(image, comp.bbox)
            if guess is not None:
                new_category = guess.category
                found.append(f'外观：{guess.reason}')
        if not found:
            return f'{comp.refdes}：AI 没有认出这个框里的元件，类型保持“{comp.category}”，请人工选择。'
    if new_category and new_category != comp.category:
        comp.category = new_category
        if comp.code_origin == 'auto' and refdes_prefix(comp.refdes) != prefix_for_category(new_category):
            project.rename_component(comp.id, project.next_refdes(prefix_for_category(new_category)), origin='auto')
    note = f'重新识别（{'OCR' if mode == 'ocr' else 'AI'}）：' + '；'.join(found)
    comp.notes = (comp.notes + '\n' + note).strip()
    comp.touch()
    project.touch()
    changes = []
    if comp.refdes != old_refdes:
        changes.append(f'位号 {old_refdes} → {comp.refdes}')
    if comp.category != old_category:
        changes.append(f'类型 {old_category} → {comp.category}')
    summary = '；'.join(changes) if changes else '位号和类型没有变化'
    return f'{comp.refdes}：{'；'.join(found)}。{summary}。'

def _nearest_object(objects: 'list[Component]', text_box: 'BBox', prefix: 'str', used: 'set[str]') -> 'Component | None':
    tx, ty = text_box.center
    best = None
    for comp in objects:
        if comp.id in used:
            continue
        comp_prefix = refdes_prefix(comp.refdes)
        if comp_prefix not in (prefix, 'X'):
            if not (prefix in ('IC',) and comp_prefix == 'U'):
                continue
        cx, cy = comp.bbox.center
        dist = math.hypot(cx - tx, cy - ty)
        if dist <= _link_radius(text_box, comp.bbox) and (best is None or dist < best[0]):
            best = dist, comp
    if best:
        return best[1]


'''AI 识别：在拼好的整板图上识别元件（YOLOv11 ONNX）和丝印文字（RapidOCR）。

只依赖 ONNX Runtime 推理，不打包 torch / paddle / ultralytics。

* 元件检测 ``OnnxYoloDetector``：读取 Ultralytics 导出的 YOLOv11 检测或分割 ONNX 模型
  （``yolo export format=onnx``），类别名取自模型元数据。整板图很大，按模型输入尺寸分块推理，
  再在整板坐标里合并。模型文件可替换；训练/导出见 ``scripts/train_pcb_yolo.py``。
* 丝印文字 ``SilkscreenOcr``：RapidOCR（PP-OCR ONNX 模型随 rapidocr 包自带）。显微镜画面常是
  左右镜像的，先抽几块比较“原样/镜像”两种方向哪种读得出更多可信文字，再整图识别。

识别结果只是待核对的起点，必须人工确认。
'''

from __future__ import annotations
import ast
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
import cv2
import numpy as np
from pcb_ar.core.geo import BBox
ProgressCb = Callable[[int, int, str], None]
CancelCb = Callable[[], bool]
MODEL_FILENAMES = ('pcb_yolo11.onnx', 'pcb_yolo.onnx')
CATEGORY_MAP: 'dict[str, tuple[str, str]]' = {'resistor': ('电阻', 'R'), 'r': ('电阻', 'R'), 'capacitor': ('电容', 'C'), 'c': ('电容', 'C'), 'electrolytic_capacitor': ('电容', 'C'), 'inductor': ('电感', 'L'), 'diode': ('二极管', 'D'), 'led': ('二极管', 'D'), 'transistor': ('三极管', 'Q'), 'mosfet': ('三极管', 'Q'), 'ic': ('芯片', 'U'), 'chip': ('芯片', 'U'), 'integrated_circuit': ('芯片', 'U'), 'connector': ('连接器', 'J'), 'header': ('连接器', 'J'), 'pin_header': ('连接器', 'J'), 'crystal': ('晶振', 'Y'), 'oscillator': ('晶振', 'Y'), 'fuse': ('保险丝', 'F'), 'switch': ('开关', 'SW'), 'button': ('开关', 'SW'), 'relay': ('继电器', 'K'), 'transformer': ('变压器', 'T'), 'battery': ('电池', 'BT'), 'via': ('过孔', 'V'), 'mounting_hole': ('安装孔', 'H'), 'hole': ('安装孔', 'H'), 'test_point': ('测试点', 'TP'), 'label': ('丝印文字', 'TXT'), 'text': ('丝印文字', 'TXT'), 'symbol': ('丝印符号', 'SYM'), 'logo': ('丝印符号', 'SYM'), 'trace': ('走线', 'W'), 'solder_joint': ('焊点', 'SJ'), 'pad': ('焊盘', 'P'), 'component': ('候选元件', 'X'), 'any': ('候选元件', 'X'), 'object': ('候选元件', 'X'), 'other': ('候选元件', 'X'), 'marker': ('丝印符号', 'SYM'), 'switch_button': ('开关', 'SW'), 'potentiometer': ('电位器', 'RV'), 'ferrite_bead': ('磁珠', 'FB'), 'power_capacitor': ('电容', 'C'), 'resistor_network': ('排阻', 'RN'), 'jumper': ('跳线', 'JP'), 'clock': ('晶振', 'Y'), 'emi_filter': ('滤波器', 'FL'), 'display': ('显示屏', 'DS'), 'u': ('芯片', 'U'), 'q': ('三极管', 'Q'), 'd': ('二极管', 'D'), 'l': ('电感', 'L'), 'j': ('连接器', 'J'), 'fb': ('磁珠', 'FB'), 'rn': ('排阻', 'RN'), 'tp': ('测试点', 'TP'), 'sw': ('开关', 'SW'), 'y': ('晶振', 'Y'), 'f': ('保险丝', 'F'), 't': ('变压器', 'T')}

def category_for(label: 'str') -> 'tuple[str, str]':
    key = re.sub('[\\s\\-/]+', '_', label.strip().lower())
    if key in CATEGORY_MAP:
        return CATEGORY_MAP[key]
    if key.endswith('s') and key[:-1] in CATEGORY_MAP:
        return CATEGORY_MAP[key[:-1]]
    for suffix in ('_capacitor', '_resistor', '_diode', '_inductor', '_connector'):
        if key.endswith(suffix):
            return CATEGORY_MAP[suffix[1:]]
    return label.strip() or '候选元件', 'X'

class RecognitionUnavailable(RuntimeError):
    pass

def ai_runtime_status() -> 'tuple[bool, bool]':
    '''(onnxruntime 可用, rapidocr 可用)。AI 是可选模块：两者都没装时拼接/标注照常工作。'''

    import importlib.util
    def has(name: 'str') -> 'bool':
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            return False

    ort = has('onnxruntime')
    return ort, ort and has('rapidocr')

@dataclass
class ObjectDetection:
    bbox: 'BBox'
    label: 'str'
    category: 'str'
    prefix: 'str'
    confidence: 'float'
    polygon: 'list[tuple[float, float]]' = field(default_factory=list)
    angle: 'float' = 0.0
    hint: 'str' = ''

@dataclass
class TextDetection:
    bbox: 'BBox'
    text: 'str'
    confidence: 'float'
    polygon: 'list[tuple[float, float]]' = field(default_factory=list)
    kind: 'str' = ''
    refdes: 'str' = ''
    prefix: 'str' = ''
    category: 'str' = ''
    body: 'BBox | None' = None
    hint: 'str' = ''

@dataclass
class RecognitionResult:
    objects: 'list[ObjectDetection]' = field(default_factory=list)
    texts: 'list[TextDetection]' = field(default_factory=list)
    mirrored_text: 'bool' = False
    model_name: 'str' = ''
    elapsed_sec: 'float' = 0.0
    def shifted(self, dx: 'float', dy: 'float') -> "'RecognitionResult'":
        '''把局部（裁剪图）坐标平移到整板坐标。'''

        def mv(b: 'BBox | None') -> 'BBox | None':
            if b is None:
                return
            return BBox(b.x + dx, b.y + dy, b.w, b.h)

        def mvp(poly: 'list[tuple[float, float]]') -> 'list[tuple[float, float]]':
            return [(x + dx, y + dy) for x, y in poly]

        for o in self.objects:
            o.bbox = mv(o.bbox)
            o.polygon = mvp(o.polygon)
        for t in self.texts:
            t.bbox = mv(t.bbox)
            t.polygon = mvp(t.polygon)
            t.body = mv(t.body)
        return self

    def restricted_to(self, region: 'BBox') -> "'RecognitionResult'":
        '''只留中心落在 region 里的结果（框选识别时裁剪图带了外边距）。'''

        self.objects = [o for o in self.objects if region.contains_point(*o.bbox.center)]
        self.texts = [t for t in self.texts if region.contains_point(*t.bbox.center)]
        return self


def classify_texts(image: 'np.ndarray | None', texts: 'list[TextDetection]') -> 'None':
    '''给每条丝印文字分类：位号（R12）直接定类别；像电阻代码（103）的再看外观确认本体。'''

    from pcb_ar.core.part_guess import classify_text, guess_part
    for t in texts:
        kind, refdes, prefix, category = classify_text(t.text)
        t.kind, t.refdes, t.prefix, t.category = kind, refdes, prefix, category
        if kind == 'value':
            guess = guess_part(image, t.bbox, margin=0.9) if image is not None else None
            if guess is not None and guess.prefix in ('R', 'C'):
                t.prefix, t.category, t.body = guess.prefix, guess.category, guess.body
                t.hint = guess.reason
            else:
                t.kind, t.prefix, t.category = 'text', 'TXT', '丝印文字'

def refine_objects(image: 'np.ndarray | None', objects: 'list[ObjectDetection]') -> 'None':
    '''单类定位器 / 没认出类别（前缀 X）的框，用外观规则补一个建议类别。'''

    if image is None:
        return
    from pcb_ar.core.part_guess import guess_part
    for o in objects:
        if o.prefix != 'X':
            continue
        guess = guess_part(image, o.bbox)
        if guess is not None:
            o.category, o.prefix = guess.category, guess.prefix
            o.hint = guess.reason

def find_default_model(extra: 'str | Path | None'=None) -> 'Path | None':
    '''依次找：配置里的路径、exe/仓库旁的 models/、随包资源 assets/models/。'''

    from pcb_ar.paths import app_root, resource_path
    candidates = []
    if extra:
        candidates.append(Path(extra))
    for name in MODEL_FILENAMES:
        candidates.append(app_root() / 'models' / name)
        candidates.append(resource_path(f'assets/models/{name}'))
    for path in candidates:
        if not path.is_file():
            continue
        if path.suffix.lower() != '.onnx':
            continue
        return path
    others = model_files('.onnx')
    if others:
        return others[0]

def model_files(suffix: 'str'='.onnx') -> 'list[Path]':
    '''程序目录 models\\ 下某种后缀的模型文件，最新的排前面。'''

    from pcb_ar.paths import app_root
    folder = app_root() / 'models'
    try:
        pass
    except OSError:
        return []
    try:
        files = [p for p in folder.iterdir() if p.is_file() if p.suffix.lower() == suffix]
    except OSError:
        return []
    return sorted(files, key=(lambda p: p.stat().st_mtime), reverse=True)

def unconverted_pt_models() -> 'list[Path]':
    '''models\\ 里放了 PyTorch 权重（.pt）但旁边没有同名 .onnx 的文件：程序不能直接用，需要先转换。'''

    return [p for p in model_files('.pt') if not p.with_suffix('.onnx').is_file()]

PT_CONVERT_HINT = '本程序只用 ONNX 格式（.onnx）的模型推理，不能直接读 PyTorch 的 .pt 文件。\n在任意一台装了 Python 的电脑上转换一次即可：\n  pip install -U ultralytics\n  yolo export model=any_best.pt format=onnx imgsz=1024\n把生成的 any_best.onnx 放进程序目录的 models 文件夹（或用“切换 AI 元件模型”选择它）。'

def _tiles(length: 'int', tile: 'int', overlap: 'int') -> 'list[int]':
    if length <= tile:
        return [0]
    step = max(1, tile - overlap)
    starts = list(range(0, length - tile + 1, step))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts

def _nms(boxes: 'np.ndarray', scores: 'np.ndarray', iou: 'float') -> 'np.ndarray':
    '''boxes: (N,4) x1,y1,x2,y2。返回保留的下标（按分数从高到低）。'''

    if len(boxes) == 0:
        return np.zeros(0, np.int64)
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores)
    keep = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        ix1 = np.maximum(x1[i], x1[rest])
        iy1 = np.maximum(y1[i], y1[rest])
        ix2 = np.minimum(x2[i], x2[rest])
        iy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        union = areas[i] + areas[rest] - inter
        ratio = inter / np.maximum(union, 1e-9)
        contain = inter / np.maximum(np.minimum(areas[i], areas[rest]), 1e-9)
        order = rest[(ratio <= iou) & (contain <= 0.8)]
    return np.asarray(keep, np.int64)

def decode_yolo_output(output: 'np.ndarray', num_classes: 'int', conf: 'float', iou: 'float', protos: 'np.ndarray | None'=None, input_hw: 'tuple[int, int]'=(640, 640)) -> 'list[tuple[np.ndarray, int, float, np.ndarray | None]]':
    '''解码 YOLOv8/11 的原始输出 (1, 4+nc[+nm], N)。

    返回 [(x1y1x2y2 输入像素, 类别, 分数, 掩膜(输入尺寸, bool) 或 None)]。
    '''

    pred = np.asarray(output, np.float32)
    if pred.ndim == 3:
        pred = pred[0]
    if protos is None and _is_end2end(pred, num_classes):
        return _decode_end2end(pred, conf)
    nm = 0
    if protos is not None:
        p = np.asarray(protos)
        nm = int(p.shape[1] if p.ndim == 4 else p.shape[0])
    channels = 4 + num_classes + nm
    if pred.shape[0] == channels and pred.shape[1] != channels:
        pred = pred.T
    elif pred.shape[1] != channels and pred.shape[0] < pred.shape[1]:
        pred = pred.T
    cls_scores = pred[:, 4:4 + num_classes]
    if cls_scores.size == 0:
        return []
    cls_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(len(pred)), cls_ids]
    sel = scores >= conf
    if not np.any(sel):
        return []
    pred, cls_ids, scores = pred[sel], cls_ids[sel], scores[sel]
    cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    keep_all = []
    for c in np.unique(cls_ids):
        idx = np.nonzero(cls_ids == c)[0]
        keep_all.extend(idx[_nms(boxes[idx], scores[idx], iou)].tolist())
    out = []
    coeffs = pred[:, 4 + num_classes:]
    proto = None
    if protos is not None and coeffs.shape[1] > 0:
        proto = np.asarray(protos, np.float32)
        if proto.ndim == 4:
            proto = proto[0]
    for k in keep_all:
        mask = None
        if proto is not None and proto.shape[0] == coeffs.shape[1]:
            nm, mh, mw = proto.shape
            m = (coeffs[k] @ proto.reshape(nm, -1)).reshape(mh, mw)
            m = cv2.resize(1.0 / (1.0 + np.exp(-m)), (input_hw[1], input_hw[0]), interpolation=cv2.INTER_LINEAR)
            x1, y1, x2, y2 = boxes[k]
            crop = np.zeros_like(m, dtype=bool)
            crop[max(0, int(y1)):max(0, int(math.ceil(y2))), max(0, int(x1)):max(0, int(math.ceil(x2)))] = True
            mask = (m > 0.5) & crop
        out.append((boxes[k], int(cls_ids[k]), float(scores[k]), mask))
        continue
    return out

def _is_end2end(pred: 'np.ndarray', num_classes: 'int') -> 'bool':
    '''YOLO26 / YOLOv10 免 NMS 导出：(N, 6) = x1,y1,x2,y2,score,cls。'''

    if pred.ndim != 2 or pred.shape[1] != 6:
        return False
    return 4 + num_classes != 6 or pred.shape[0] != 6

def _decode_end2end(pred: 'np.ndarray', conf: 'float') -> 'list[tuple[np.ndarray, int, float, np.ndarray | None]]':
    out = []
    for row in pred:
        score = float(row[4])
        if not score < conf:
            if row[2] - row[0] < 1 or row[3] - row[1] < 1:
                continue
            out.append((row[:4].astype(np.float64), int(round(float(row[5]))), score, None))
    return out

def _obb_corners(cx: 'float', cy: 'float', w: 'float', h: 'float', angle_rad: 'float') -> 'np.ndarray':
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    dx = np.array([-w, w, w, -w]) / 2.0
    dy = np.array([-h, -h, h, h]) / 2.0
    return np.stack([cx + dx * c - dy * s, cy + dx * s + dy * c], axis=1)

def decode_yolo_obb_output(output: 'np.ndarray', num_classes: 'int', conf: 'float', iou: 'float') -> 'list[tuple[np.ndarray, int, float, np.ndarray]]':
    '''解码 YOLOv11-OBB 旋转框输出。

    支持两种导出：(1, 4+nc+1, N) = cx,cy,w,h,各类分数,角度(弧度)；
    以及 YOLO26 免 NMS 的 (1, N, 7) = cx,cy,w,h,score,cls,角度。
    返回 [(外接框 x1y1x2y2, 类别, 分数, 四个角点 (4,2))]，NMS 按外接框做。
    '''

    pred = np.asarray(output, np.float32)
    if pred.ndim == 3:
        pred = pred[0]
    channels = 4 + num_classes + 1
    rows = []
    if pred.ndim == 2 and pred.shape[1] == 7 and channels != 7:
        for cx, cy, w, h, sc, cl, ang in pred:
            if sc >= conf:
                rows.append((cx, cy, w, h, float(sc), int(round(float(cl))), float(ang)))
        nms = False
    else:
        if pred.shape[0] == channels and pred.shape[1] != channels:
            pred = pred.T
        scores_all = pred[:, 4:4 + num_classes]
        if scores_all.size == 0:
            return []
        cls_ids = np.argmax(scores_all, axis=1)
        scores = scores_all[np.arange(len(pred)), cls_ids]
        for k in np.nonzero(scores >= conf)[0]:
            cx, cy, w, h = pred[k, :4]
            rows.append((cx, cy, w, h, float(scores[k]), int(cls_ids[k]), float(pred[k, -1])))
        nms = True
    if not rows:
        return []
    corners = [_obb_corners(*r[:4], r[6]) for r in rows]
    boxes = np.array([[c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()] for c in corners])
    scores = np.array([r[4] for r in rows])
    classes = np.array([r[5] for r in rows])
    keep = []
    if nms:
        for c in np.unique(classes):
            idx = np.nonzero(classes == c)[0]
            keep.extend(idx[_nms(boxes[idx], scores[idx], iou)].tolist())
    else:
        keep = list(range(len(rows)))
    return [(boxes[k], int(classes[k]), float(scores[k]), corners[k]) for k in keep]

def _is_corners(extra: 'np.ndarray | None') -> 'bool':
    return extra is not None and extra.dtype != bool and extra.shape == (4, 2)

def _mask_polygon(mask: 'np.ndarray', dx: 'float', dy: 'float', scale: 'float') -> 'list[tuple[float, float]]':
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    c = max(contours, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2)
    return [(float(x) * scale + dx, float(y) * scale + dy) for x, y in c]

class OnnxYoloDetector:
    '''YOLOv11 检测/分割 ONNX 模型的分块推理。'''

    def __init__(self, model_path: 'str | Path', *, conf: 'float'=0.3, iou: 'float'=0.5, scale: 'float'=1.0, threads: 'int'=0, overlap: 'float'=0.25) -> 'None':
        self.overlap = min(0.5, max(0.0, float(overlap)))
        try:
            import onnxruntime as ort
        except Exception as exc:
            raise RecognitionUnavailable(f'未安装 onnxruntime：{exc}') from exc
        path = Path(model_path)
        if not path.is_file():
            raise RecognitionUnavailable(f'找不到模型文件：{path}')
        opts = ort.SessionOptions()
        if threads > 0:
            opts.intra_op_num_threads = threads
        try:
            self.session = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
        except Exception as exc:
            raise RecognitionUnavailable(f'模型无法加载：{exc}') from exc
        self.model_path = path
        self.conf = float(conf)
        self.iou = float(iou)
        self.scale = float(scale)
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = list(inp.shape)
        imgsz = meta.get('imgsz')
        hw = None
        if imgsz:
            try:
                v = ast.literal_eval(imgsz)
                hw = (int(v[0]), int(v[1])) if isinstance(v, (list, tuple)) else (int(v), int(v))
            except Exception:
                hw = None
        if hw is None:
            h = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else 640
            w = shape[3] if len(shape) == 4 and isinstance(shape[3], int) else 640
            hw = int(h), int(w)
        self.input_hw = hw
        names = {}
        if meta.get('names'):
            try:
                raw = ast.literal_eval(meta['names'])
            except Exception:
                names = {}
            try:
                names = {int(k): str(v) for k, v in (raw.items() if isinstance(raw, dict) else enumerate(raw))}
            except Exception:
                names = {}
        outputs = self.session.get_outputs()
        out0 = outputs[0].shape
        nm = 0
        if len(outputs) > 1 and len(outputs[1].shape) == 4 and isinstance(outputs[1].shape[1], int):
            nm = int(outputs[1].shape[1])
        if not names:
            channels = out0[1] if len(out0) == 3 and isinstance(out0[1], int) else 0
            names = {i: f'class_{i}' for i in range(max(1, channels - 4 - nm))}
        self.names = names
        self.task = meta.get('task', 'segment' if nm else 'detect')
        self.num_masks = nm
        self.obb = self.task == 'obb'

    @property
    def description(self) -> 'str':
        return f'{self.model_path.name}（{self.task}，{len(self.names)} 类，输入 {self.input_hw[1]}×{self.input_hw[0]}）'

    def _infer_tile(self, tile_bgr: 'np.ndarray') -> 'list[tuple[np.ndarray, int, float, np.ndarray | None]]':
        ih, iw = self.input_hw
        canvas = np.full((ih, iw, 3), 114, np.uint8)
        th, tw = tile_bgr.shape[:2]
        canvas[:min(ih, th), :min(iw, tw)] = tile_bgr[:ih, :iw]
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None])
        outs = self.session.run(None, {self.input_name: blob})
        if getattr(self, 'obb', False):
            return decode_yolo_obb_output(outs[0], len(self.names), self.conf, self.iou)
        protos = outs[1] if len(outs) > 1 and self.num_masks else None
        return decode_yolo_output(outs[0], len(self.names), self.conf, self.iou, protos, self.input_hw)

    def detect(self, image: 'np.ndarray', *, progress: 'ProgressCb | None'=None, cancelled: 'CancelCb | None'=None) -> 'list[ObjectDetection]':
        if image is None or image.size == 0:
            return []
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        s = max(0.001, self.scale)
        work = image if abs(s - 1.0) < 0.001 else cv2.resize(image, None, fx=1.0 / s, fy=1.0 / s, interpolation=cv2.INTER_AREA)
        H, W = work.shape[:2]
        ih, iw = self.input_hw
        overlap = float(getattr(self, 'overlap', 0.25))
        ys = _tiles(H, ih, int(ih * overlap))
        xs = _tiles(W, iw, int(iw * overlap))
        total = len(ys) * len(xs)
        boxes = []
        scores = []
        classes = []
        polys = []
        angles = []
        n = 0
        for y in ys:
            for x in xs:
                if cancelled and cancelled():
                    return []
                n += 1
                if progress:
                    progress(n, total, f'元件识别 {n}/{total}')
                for box, cls, score, mask in self._infer_tile(work[y:y + ih, x:x + iw]):
                    b = box.astype(np.float64).copy()
                    b[[0, 2]] = np.clip(b[[0, 2]], 0, min(iw, W - x)) + x
                    b[[1, 3]] = np.clip(b[[1, 3]], 0, min(ih, H - y)) + y
                    if b[2] - b[0] < 2 or b[3] - b[1] < 2:
                        pass
                continue
                boxes.append(b * s)
                scores.append(score)
                classes.append(cls)
                if _is_corners(mask):
                    q = np.asarray(mask, np.float64)
                    polys.append([(float(px + x) * s, float(py + y) * s) for px, py in q])
                    ang = math.degrees(math.atan2(q[(1, 1)] - q[(0, 1)], q[(1, 0)] - q[(0, 0)]))
                    angles.append((ang + 90.0) % 180.0 - 90.0)
                    continue
                polys.append(_mask_polygon(mask, x * s, y * s, s) if mask is not None else [])
                angles.append(0.0)
                continue
                continue
            continue
        if not boxes:
            return []
        B = np.asarray(boxes)
        S = np.asarray(scores)
        C = np.asarray(classes)
        result = []
        for c in np.unique(C):
            idx = np.nonzero(C == c)[0]
            for k in idx[_nms(B[idx], S[idx], self.iou)]:
                x1, y1, x2, y2 = B[k]
                label = self.names.get(int(c), f'class_{int(c)}')
                category, prefix = category_for(label)
                result.append(ObjectDetection(BBox(x1, y1, x2 - x1, y2 - y1), label, category, prefix, float(S[k]), polys[k], angles[k]))
        result.sort(key=(lambda d: (d.bbox.y, d.bbox.x)))
        return result


_MEANINGLESS = re.compile('^[\\W_]*$')

def _keep_text(text: 'str', score: 'float', min_score: 'float') -> 'bool':
    t = text.strip()
    if score < min_score or _MEANINGLESS.match(t):
        return False
    core = re.sub('[\\W_]', '', t)
    if len(core) < 2:
        return score >= 0.97 and core not in ('O', 'o', '0', 'Q', 'D', 'C', 'U')
    return True

class SilkscreenOcr:
    '''RapidOCR 分块识别丝印文字。'''

    def __init__(self, *, tile: 'int'=480, overlap: 'int'=96, upscale: 'float'=2.0, min_score: 'float'=0.75, mirror: 'bool | None'=None, vertical: 'bool'=True) -> 'None':
        try:
            from rapidocr import RapidOCR
        except Exception as exc:
            raise RecognitionUnavailable(f'未安装 rapidocr：{exc}') from exc
        try:
            self.engine = RapidOCR(params={'Global.log_level': 'error'})
        except Exception as exc:
            raise RecognitionUnavailable(f'文字识别模型无法加载：{exc}') from exc
        self.tile = int(tile)
        self.overlap = int(overlap)
        self.upscale = float(upscale)
        self.min_score = float(min_score)
        self.mirror = mirror
        self.vertical = bool(vertical)
        self.mirrored = False

    def _read(self, tile: 'np.ndarray') -> 'list[tuple[np.ndarray, str, float]]':
        up = self.upscale
        im = tile if abs(up - 1.0) < 0.001 else cv2.resize(tile, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
        r = self.engine(im)
        boxes = getattr(r, 'boxes', None)
        txts = getattr(r, 'txts', None) or ()
        scs = getattr(r, 'scores', None) or ()
        if boxes is None:
            return []
        out = []
        for box, txt, sc in zip(boxes, txts, scs):
            out.append((np.asarray(box, np.float64).reshape(-1, 2) / up, str(txt), float(sc)))
        return out

    def _sample_score(self, image: 'np.ndarray', flip: 'bool', origins: 'list[tuple[int, int]]', cancelled: 'CancelCb | None'=None) -> 'float':
        total = 0.0
        for x, y in origins:
            if cancelled and cancelled():
                break
            tile = image[y:y + self.tile, x:x + self.tile]
            if flip:
                tile = cv2.flip(tile, 1)
            for _, txt, sc in self._read(tile):
                if _keep_text(txt, sc, self.min_score):
                    total += sc * len(re.sub('[\\W_]', '', txt))
        return total

    def _choose_mirror(self, image: 'np.ndarray', xs: 'list[int]', ys: 'list[int]', cancelled: 'CancelCb | None'=None) -> 'bool':
        if self.mirror is not None:
            return bool(self.mirror)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        cand = []
        for y in ys:
            for x in xs:
                g = gray[y:y + self.tile, x:x + self.tile]
                cand.append((float(np.mean(g > 200)), x, y))
        cand.sort(reverse=True)
        origins = [(x, y) for _, x, y in cand[:4]]
        normal = self._sample_score(image, False, origins, cancelled)
        flipped = self._sample_score(image, True, origins, cancelled)
        return flipped > normal * 1.15

    def read(self, image: 'np.ndarray', *, progress: 'ProgressCb | None'=None, cancelled: 'CancelCb | None'=None) -> 'list[TextDetection]':
        if image is None or image.size == 0:
            return []
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        H, W = image.shape[:2]
        ys = _tiles(H, self.tile, self.overlap)
        xs = _tiles(W, self.tile, self.overlap)
        if progress:
            progress(0, 1, '判断丝印方向…')
        flip = self._choose_mirror(image, xs, ys, cancelled)
        if cancelled and cancelled():
            return []
        self.mirrored = flip
        total = len(ys) * len(xs)
        boxes = []
        polys = []
        texts = []
        scores = []
        n = 0
        for y in ys:
            for x in xs:
                if cancelled and cancelled():
                    return []
                n += 1
                if progress:
                    progress(n, total, f'丝印文字识别 {n}/{total}')
                tile = image[y:y + self.tile, x:x + self.tile]
                th, tw = tile.shape[:2]
                if flip:
                    tile = cv2.flip(tile, 1)
                found = [(q, t, s, False) for q, t, s in self._read(tile)]
                if cancelled and cancelled():
                    return []
                if self.vertical:
                    rot = cv2.rotate(tile, cv2.ROTATE_90_CLOCKWISE)
                    found += [(q, t, s, True) for q, t, s in self._read(rot)]
                for quad, txt, sc, rotated in found:
                    if not _keep_text(txt, sc, self.min_score):
                        pass
                continue
                q = quad.copy()
                if rotated:
                    q = np.stack([q[:, 1], th - q[:, 0]], axis=1)
                if flip:
                    q[:, 0] = tw - q[:, 0]
                q[:, 0] += x
                q[:, 1] += y
                x1, y1 = q.min(axis=0)
                x2, y2 = q.max(axis=0)
                boxes.append(np.array([x1, y1, x2, y2]))
                polys.append(q)
                texts.append(txt.strip())
                scores.append(sc + 0.01 * len(txt.strip()))
                continue
                continue
            continue
        if not boxes:
            return []
        B = np.asarray(boxes)
        keep = _nms(B, np.asarray(scores), 0.3)
        out = []
        for k in keep:
            x1, y1, x2, y2 = B[k]
            out.append(TextDetection(BBox(x1, y1, x2 - x1, y2 - y1), texts[k], float(min(1.0, scores[k] - 0.01 * len(texts[k]))), [(float(a), float(b)) for a, b in polys[k]]))
        out.sort(key=(lambda d: (d.bbox.y, d.bbox.x)))
        return out


def recognize_board(image: 'np.ndarray', *, model_path: 'str | Path | None', do_objects: 'bool'=True, do_text: 'bool'=True, detector_scale: 'float'=1.0, overlap: 'float'=0.25, progress: 'ProgressCb | None'=None, cancelled: 'CancelCb | None'=None) -> 'RecognitionResult':
    import time
    started = time.perf_counter()
    result = RecognitionResult()
    if do_objects and model_path:
        detector = OnnxYoloDetector(model_path, scale=detector_scale, overlap=overlap)
        result.model_name = detector.description
        result.objects = detector.detect(image, progress=progress, cancelled=cancelled)
    if do_text and (not cancelled or not cancelled()):
        ocr = SilkscreenOcr()
        result.texts = ocr.read(image, progress=progress, cancelled=cancelled)
        result.mirrored_text = ocr.mirrored
    if not cancelled or not cancelled():
        if progress:
            progress(1, 1, '按文字和外观归类…')
        refine_objects(image, result.objects)
        classify_texts(image, result.texts)
    result.elapsed_sec = time.perf_counter() - started
    return result


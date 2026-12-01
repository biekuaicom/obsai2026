'''实时 AR 的 AI 辅助（可开关）：对当前显微镜画面做元件检测 / 丝印文字识别并叠加显示。

* 只处理“最新的一帧”，处理不过来的帧直接跳过，不拖慢视频和地图定位；
* 显微镜画面通常只是板子的一小块，识别量远小于整板，一般 0.3~2 秒出一次结果；
* 识别时如果地图定位已锁定，结果换算到整板坐标，之后随板子移动一起移动；
  未锁定（没有工程/地图、换了板子）时按当时的画面坐标显示，几秒后自动淡出。
* AI 结果只作提示（虚线框），不写入工程；正式标注仍以人工核对为准。
'''

from __future__ import annotations
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np
from PyQt6.QtCore import (QRectF, QThread, Qt, pyqtSignal)
from PyQt6.QtGui import (QColor, QFont, QPainter, QPen, QPolygonF)
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QGraphicsItem
_WORK_WIDTH = 1280
_MIN_INTERVAL_S = 0.35
_FRAME_HOLD_S = 2.5

@dataclass
class LiveAiItem:
    polygon: 'np.ndarray'
    label: 'str'
    kind: 'str'
    confidence: 'float'

@dataclass
class LiveAiResult:
    items: 'list[LiveAiItem]' = field(default_factory=list)
    matrix: 'np.ndarray | None' = None
    frame_shape: 'tuple[int, int]' = (0, 0)
    elapsed_ms: 'float' = 0.0
    stamp: 'float' = 0.0
    engines: 'str' = ''

def _as_h(matrix: 'np.ndarray | None') -> 'np.ndarray | None':
    if matrix is None:
        return
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape == (2, 3):
        h = np.eye(3)
        h[:2, :] = m
        return h
    if m.shape == (3, 3):
        return m

def _apply(h: 'np.ndarray', pts: 'np.ndarray') -> 'np.ndarray':
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ h.T
    w = p[:, 2:3]
    w[np.abs(w) < 1e-9] = 1e-9
    return p[:, :2] / w

class LiveAiAssist(QThread):
    result_ready = pyqtSignal(object)
    failed = pyqtSignal(str)
    def __init__(self, model_path: 'Path | None', *, detector_scale: 'float'=1.0, parent=None) -> 'None':
        super().__init__(parent)
        self.model_path = model_path
        self.detector_scale = float(detector_scale or 1.0)
        self._event = threading.Event()
        self._alive = True
        self._pending = None
        self.mirror = None

    def submit(self, frame: 'np.ndarray', matrix: 'np.ndarray | None') -> 'None':
        self._pending = frame, None if matrix is None else np.array(matrix, dtype=np.float64)
        self._event.set()

    def stop(self) -> 'None':
        self._alive = False
        self._event.set()

    def _cancelled(self) -> 'bool':
        return not self._alive

    def run(self) -> 'None':
        try:
            from pcb_ar.core.recognition import OnnxYoloDetector, SilkscreenOcr
            detector = None
            if self.model_path is not None:
                detector = OnnxYoloDetector(self.model_path, scale=self.detector_scale)
            ocr = SilkscreenOcr(tile=640, overlap=64, upscale=1.5, vertical=False)
        except Exception as exc:
            self.failed.emit(f'实时 AI 无法启动：{exc}')
        engines = '元件+丝印' if detector is not None else '仅丝印文字'
        last = 0.0
        while self._alive:
            self._event.wait(0.3)
            self._event.clear()
            item = self._pending
            if not item is None or not self._alive:
                continue
            wait = _MIN_INTERVAL_S - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
                item = self._pending or item
            self._pending = None
            frame, matrix = item
            started = time.perf_counter()
            try:
                result = self._recognize(frame, matrix, detector, ocr)
            except Exception as exc:
                self.failed.emit(f'实时 AI 识别出错：{exc}\n{traceback.format_exc(limit=2)}')
            last = time.monotonic()
            if not self._alive:
                return
            result.elapsed_ms = (time.perf_counter() - started) * 1000.0
            result.engines = engines
            self.result_ready.emit(result)

    def _recognize(self, frame, matrix, detector, ocr) -> 'LiveAiResult':
        h, w = frame.shape[:2]
        k = 1.0
        work = frame
        if w > _WORK_WIDTH:
            k = _WORK_WIDTH / float(w)
            work = cv2.resize(frame, (_WORK_WIDTH, max(1, int(round(h * k)))), interpolation=cv2.INTER_AREA)
        items = []
        if detector is not None:
            for det in detector.detect(work, cancelled=self._cancelled):
                b = det.bbox
                poly = np.array([[b.x, b.y], [b.x + b.w, b.y], [b.x + b.w, b.y + b.h], [b.x, b.y + b.h]], float)
                items.append(LiveAiItem(poly / k, det.category or det.label, 'object', det.confidence))
        if self._alive:
            ocr.mirror = self.mirror
            texts = ocr.read(work, cancelled=self._cancelled)
            if self.mirror is None:
                self.mirror = bool(ocr.mirrored)
            for t in texts:
                poly = np.asarray(t.polygon, float) if t.polygon else None
                if poly is None or len(poly) < 3:
                    b = t.bbox
                    poly = np.array([[b.x, b.y], [b.x + b.w, b.y], [b.x + b.w, b.y + b.h], [b.x, b.y + b.h]], float)
                items.append(LiveAiItem(poly / k, t.text, 'text', t.confidence))
                continue
        return LiveAiResult(items=items, matrix=matrix, frame_shape=(h, w), stamp=time.monotonic())


class LiveAiLayer(QGraphicsItem):
    '''在视频画面（场景坐标 = 画面像素）上画 AI 结果：青色虚线 = 元件，黄色虚线 = 丝印文字。'''

    _COLORS = {'object': QColor('#22D3EE'), 'text': QColor('#FACC15')}
    def __init__(self) -> 'None':
        super().__init__()
        self.setZValue(15)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self._result = None
        self._board_polys = None
        self._shown = []
        self._bounds = QRectF()

    def clear(self) -> 'None':
        self._result = None
        self._board_polys = None
        self._set_shown([])

    def set_result(self, result: 'LiveAiResult', current: 'np.ndarray | None') -> 'None':
        self._result = result
        self._board_polys = None
        h = _as_h(result.matrix)
        if h is not None:
            try:
                inv = np.linalg.inv(h)
            except np.linalg.LinAlgError:
                self._board_polys = None
            try:
                self._board_polys = [_apply(inv, it.polygon) for it in result.items]
            except np.linalg.LinAlgError:
                self._board_polys = None
        self.update_pose(current)

    def update_pose(self, current: 'np.ndarray | None') -> 'None':
        result = self._result
        if result is None:
            return
        h = _as_h(current)
        if self._board_polys is not None and h is not None:
            shown = [(_apply(h, poly), it) for poly, it in zip(self._board_polys, result.items)]
        elif time.monotonic() - result.stamp <= _FRAME_HOLD_S:
            shown = [(it.polygon, it) for it in result.items]
        else:
            shown = []
        self._set_shown(shown)

    def _set_shown(self, shown: 'list[tuple[np.ndarray, LiveAiItem]]') -> 'None':
        self.prepareGeometryChange()
        self._shown = shown
        if shown:
            pts = np.vstack([p for p, _ in shown])
            x1, y1 = pts.min(axis=0)
            x2, y2 = pts.max(axis=0)
            self._bounds = QRectF(x1 - 60, y1 - 60, x2 - x1 + 120, y2 - y1 + 120)
        else:
            self._bounds = QRectF()
        self.update()

    @property
    def visible_count(self) -> 'int':
        return len(self._shown)

    def boundingRect(self) -> 'QRectF':
        return self._bounds

    def paint(self, painter: 'QPainter', option, widget=None) -> 'None':
        if not self._shown:
            return
        scale = max(0.001, abs(painter.worldTransform().m11()))
        font = QFont('Microsoft YaHei UI')
        font.setPixelSize(max(4, int(round(12 / scale))))
        font.setBold(True)
        painter.setFont(font)
        for poly, it in self._shown:
            color = self._COLORS.get(it.kind, QColor('#22D3EE'))
            pen = QPen(color, 1.6, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(QPolygonF([QPointF(float(x), float(y)) for x, y in poly]))
            x = float(poly[:, 0].min())
            y = float(poly[:, 1].min())
            label = f'AI {it.label}'
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(label) + 6 / scale
            th = fm.height()
            rect = QRectF(x, y - th - 2 / scale, tw, th)
            painter.fillRect(rect, QColor(5, 8, 13, 190))
            painter.setPen(color)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
            continue



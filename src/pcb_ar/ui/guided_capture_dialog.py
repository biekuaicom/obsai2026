'''默认轻量捕获工作台：稳定检查、红色覆盖、重叠校验、关键帧地图。'''

from __future__ import annotations
import threading
import time
import traceback
from pathlib import Path
from typing import Callable
import cv2
import numpy as np
from PyQt6.QtCore import (QPointF, QRectF, QThread, QTimer, Qt, pyqtSignal)
from PyQt6.QtCore import QUrl
from PyQt6.QtGui import (QColor, QDesktopServices, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF)
from PyQt6.QtWidgets import (QCheckBox, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QMessageBox, QProgressBar, QPushButton, QScrollArea, QVBoxLayout, QWidget)
from pcb_ar.core.imageio import write_image
from pcb_ar.paths import default_project_dir
from pcb_ar.core.sparse_capture import (CapturePreview, SparseCaptureError, SparseCaptureResult, SparseCaptureSession)
from pcb_ar.ui.qt_utils import (char_width, compact_button, fit_to_screen, qimage_from_bgr)
from pcb_ar.ui.sounds import SoundBoard, edit_sound_settings
FrameProvider = Callable[[], tuple[np.ndarray | None, float]]
_DISPLAY_MAX_WIDTH = 1280
_OVERLAY_MAX_WIDTH = 640
_INFO_BAR_H = 30
_INFO_BG = QColor('#1E63B8')
_INFO_TEXT = QColor('#FFFFFF')

def _build_red_overlay(mask: 'np.ndarray | None') -> 'QImage | None':
    '''把（已缩小的）覆盖 mask 转成半透明红色 QImage；绘制时按画面矩形拉伸。'''

    if mask is None or mask.size == 0:
        return
    m = mask
    if m.shape[1] > _OVERLAY_MAX_WIDTH:
        k = _OVERLAY_MAX_WIDTH / float(m.shape[1])
        m = cv2.resize(m, (_OVERLAY_MAX_WIDTH, max(1, int(round(m.shape[0] * k)))), interpolation=cv2.INTER_NEAREST)
    binary = (m > 0).astype(np.uint8)
    if not np.any(binary):
        return
    h, w = binary.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[binary > 0] = (255, 70, 90, 66)
    edge = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    rgba[edge > 0] = (255, 82, 104, 230)
    return QImage(rgba.data, w, h, int(rgba.strides[0]), QImage.Format.Format_RGBA8888).copy()

class CapturePreviewWidget(QWidget):
    def __init__(self, parent=None) -> 'None':
        super().__init__(parent)
        self._frame_image = None
        self._frame_size = (0, 0)
        self._overlay = None
        self._polygons = []
        self._status = '等待实时画面'
        self._can_capture = False
        self._show_legend = True
        self._align = None
        self._overlap_side = 0.0
        self._overlap_vertical = 0.0
        self._covered_fraction = 0.0
        self._overlap_reason = ''
        self.setMinimumSize(360, 260)
        self.setStyleSheet('background: #05080D; border-radius: 8px;')

    def set_data(self, frame: 'np.ndarray | None', polygons: 'list[np.ndarray]', status: 'str', can_capture: 'bool'=False, show_legend: 'bool'=True, coverage_mask: 'np.ndarray | None'=None, alignment: 'tuple[float, str] | None'=None, overlap_side: 'float'=0.0, overlap_vertical: 'float'=0.0, covered_fraction: 'float'=0.0, overlap_reason: 'str'='') -> 'None':
        if frame is None or frame.size == 0:
            self._frame_image = None
            self._frame_size = (0, 0)
        else:
            h, w = frame.shape[:2]
            self._frame_size = w, h
            shown = frame
            if w > _DISPLAY_MAX_WIDTH:
                k = _DISPLAY_MAX_WIDTH / float(w)
                shown = cv2.resize(frame, (_DISPLAY_MAX_WIDTH, max(1, int(round(h * k)))), interpolation=cv2.INTER_LINEAR)
            self._frame_image = qimage_from_bgr(shown)
        self._overlay = _build_red_overlay(coverage_mask)
        self._polygons = polygons
        self._status = status
        self._can_capture = can_capture
        self._show_legend = show_legend
        self._align = alignment
        self._overlap_side = overlap_side
        self._overlap_vertical = overlap_vertical
        self._covered_fraction = covered_fraction
        self._overlap_reason = overlap_reason
        self.update()

    @staticmethod
    def _paint_alignment(painter: 'QPainter', cx: 'float', cy: 'float', angle: 'float', state: 'str') -> 'None':
        _paint_alignment_dial(painter, cx, cy, angle, state)

    def _paint_overlap_bar(self, painter: 'QPainter', strip: 'QRectF') -> 'float':
        '''在画面下方的蓝色信息条右端画总重叠进度；返回占用的宽度（左侧留给状态文字）。'''

        frac = max(0.0, min(1.0, float(self._covered_fraction)))
        if frac <= 0.0 or strip.width() < 360:
            return 0.0
        label = f'总重叠 {frac:.0%}（最低 15%）'
        painter.save()
        painter.setFont(QFont('Microsoft YaHei UI', 9, QFont.Weight.Bold))
        text_w = float(painter.fontMetrics().horizontalAdvance(label)) + 8
        bar_w = 120.0
        total = text_w + bar_w + 14
        x = strip.right() - total
        bar = QRectF(x + text_w, strip.center().y() - 7, bar_w, 14)
        painter.setPen(_INFO_TEXT)
        painter.drawText(QRectF(x, strip.top(), text_w, strip.height()), Qt.AlignmentFlag.AlignVCenter, label)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(10, 40, 90))
        painter.drawRoundedRect(bar, 4, 4)
        painter.setBrush(QColor('#2DD4A7') if frac >= 0.15 else QColor('#FF5F73'))
        painter.drawRoundedRect(QRectF(bar.left() + 2, bar.top() + 2, (bar.width() - 4) * frac, bar.height() - 4), 3, 3)
        painter.restore()
        return total

    def _paint_overlap_hint(self, painter: 'QPainter', coverage: 'QRectF | None', target: 'QRectF') -> 'None':
        if self._overlap_reason == 'overlap_low':
            color = QColor('#FF5F73')
            text = '重叠不足：请增加红色重叠'
            outward = True
        elif self._covered_fraction >= 0.7:
            color = QColor('#2DD4A7')
            text = '重叠充足：可以减少红色重叠'
            outward = False
        else:
            return
        if coverage is None or coverage.width() < 20 or coverage.height() < 20:
            coverage = target
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(color, 3))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        horizontal = self._overlap_side <= self._overlap_vertical
        if horizontal:
            y = coverage.center().y()
            for edge, sign in (coverage.left(), -1), (coverage.right(), 1):
                if outward:
                    x1, x2 = edge + sign * 10, edge + sign * 42
                else:
                    x1, x2 = edge + sign * 42, edge + sign * 10
                painter.drawLine(QPointF(x1, y), QPointF(x2, y))
                painter.drawLine(QPointF(x2, y), QPointF(x2 - sign * 9, y - 6))
                painter.drawLine(QPointF(x2, y), QPointF(x2 - sign * 9, y + 6))
            ty = min(target.bottom() - 4, coverage.bottom() + 6)
            tx = min(max(coverage.center().x(), target.left() + 130), target.right() - 130)
        else:
            x = coverage.center().x()
            for edge, sign in (coverage.top(), -1), (coverage.bottom(), 1):
                if outward:
                    y1, y2 = edge + sign * 10, edge + sign * 42
                else:
                    y1, y2 = edge + sign * 42, edge + sign * 10
                painter.drawLine(QPointF(x, y1), QPointF(x, y2))
                painter.drawLine(QPointF(x, y2), QPointF(x - 6, y2 - sign * 9))
                painter.drawLine(QPointF(x, y2), QPointF(x + 6, y2 - sign * 9))
            ty = min(target.bottom() - 22, coverage.bottom() + 8)
            tx = min(max(x, target.left() + 130), target.right() - 130)
        painter.setFont(QFont('Microsoft YaHei UI', 9, QFont.Weight.Bold))
        painter.setPen(color)
        painter.drawText(QRectF(tx - 130, ty, 260, 22), Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def paintEvent(self, event) -> 'None':
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor('#05080D'))
        if self._frame_image is None:
            painter.setPen(QColor('#526274'))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, '等待实时画面…')
            return
        w, h = self._frame_size
        top_bar = _INFO_BAR_H if self._show_legend else 0
        bottom_bar = _INFO_BAR_H
        area = self.rect().adjusted(6, 6 + top_bar, -6, -6 - bottom_bar)
        scale = min(area.width() / max(w, 1), area.height() / max(h, 1))
        draw_w, draw_h = int(w * scale), int(h * scale)
        x0 = area.left() + (area.width() - draw_w) // 2
        y0 = area.top() + (area.height() - draw_h) // 2
        target = QRectF(x0, y0, draw_w, draw_h)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(target, self._frame_image)
        if self._overlay is not None:
            painter.save()
            painter.setClipRect(target)
            painter.drawImage(target, self._overlay)
            painter.restore()
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.WindingFill)
        has_polygon = False
        for poly in self._polygons:
            if len(poly) < 3:
                continue
            qpoly = QPolygonF([QPointF(x0 + float(p[0]) * scale, y0 + float(p[1]) * scale) for p in poly])
            one = QPainterPath()
            one.addPolygon(qpoly)
            one.closeSubpath()
            path = path.united(one) if has_polygon else one
            has_polygon = True
        if has_polygon:
            painter.save()
            painter.setClipRect(target)
            painter.fillPath(path, QColor(255, 70, 90, 66))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(255, 82, 104, 220), 2.0))
            painter.drawPath(path)
            painter.restore()
        border = QColor('#2DD4A7') if self._can_capture else QColor('#F5A524')
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(border, 2))
        painter.drawRect(target)
        if self._align is not None and self._show_legend:
            cx, cy = x0 + draw_w - 150, y0 + 120
            self._paint_alignment(painter, cx, cy, self._align[0], self._align[1])
        painter.setFont(QFont('Microsoft YaHei UI', 9))
        bottom = QRectF(x0, y0 + draw_h + 3, draw_w, bottom_bar - 3)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_INFO_BG)
        painter.drawRoundedRect(bottom, 5, 5)
        used = self._paint_overlap_bar(painter, bottom)
        painter.setFont(QFont('Microsoft YaHei UI', 9))
        painter.setPen(_INFO_TEXT)
        status_rect = bottom.adjusted(10, 0, -10 - used, 0)
        status = painter.fontMetrics().elidedText(self._status, Qt.TextElideMode.ElideRight, int(max(0.0, status_rect.width())))
        painter.drawText(status_rect, Qt.AlignmentFlag.AlignVCenter, status)
        if self._show_legend:
            legend = QRectF(x0, y0 - top_bar, draw_w, top_bar - 3)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_INFO_BG)
            painter.drawRoundedRect(legend, 5, 5)
            painter.setBrush(QColor(255, 70, 90, 150))
            painter.setPen(QPen(QColor(255, 120, 135), 1.5))
            painter.drawRect(QRectF(legend.left() + 10, legend.center().y() - 6.5, 13, 13))
            painter.setPen(_INFO_TEXT)
            painter.drawText(legend.adjusted(30, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter, '红色 = 已拍摄覆盖区')


def _paint_alignment_dial(painter: 'QPainter', cx: 'float', cy: 'float', angle: 'float', state: 'str') -> 'None':
    '''圆形摆正指示：红色虚线十字 = 画面的水平/垂直，彩色实线十字 = 电路板的横竖方向。

    两个十字重合（0°）时变绿。为了看得清，小于 9° 的偏差在图上放大 5 倍显示，
    旁边的数字是真实角度。
    '''

    radius = 52.0
    color = {'ok': QColor('#2DD4A7'), 'warn': QColor('#F5A524'), 'bad': QColor('#FF5F73')}.get(state, QColor('#F5A524'))
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(color, 2.5))
    painter.drawEllipse(QPointF(cx, cy), radius, radius)
    painter.setPen(QPen(QColor(255, 60, 80, 230), 1.4, Qt.PenStyle.DashLine))
    painter.drawLine(QPointF(cx - radius, cy), QPointF(cx + radius, cy))
    painter.drawLine(QPointF(cx, cy - radius), QPointF(cx, cy + radius))
    if state != 'none':
        shown = max(-45.0, min(45.0, angle * 5.0)) if abs(angle) < 9.0 else angle
        painter.save()
        painter.translate(cx, cy)
        painter.rotate(shown)
        painter.setPen(QPen(color, 2.5))
        painter.drawLine(QPointF(-radius + 5, 0), QPointF(radius - 5, 0))
        painter.drawLine(QPointF(0, -radius + 5), QPointF(0, radius - 5))
        painter.restore()
    painter.setFont(QFont('Microsoft YaHei UI', 10, QFont.Weight.Bold))
    painter.setPen(color)
    if state == 'none' and abs(angle) < 0.05:
        text = '方向 —'
    elif state == 'ok':
        text = f'{angle:+.1f}° 已摆正'
    else:
        text = f'{angle:+.1f}°'
    painter.drawText(QRectF(cx - 70, cy + radius + 10, 140, 20), Qt.AlignmentFlag.AlignCenter, text)
    painter.restore()

class _PreviewAnalyzer(threading.Thread):
    '''后台分析线程：特征提取/匹配/红区计算都在这里做，界面线程只负责显示。

    只分析“最新的一帧”，来不及处理的帧直接跳过；所有对 session 的访问
    （预览、拍摄、撤销、重置）都必须持有 self.lock。
    '''

    def __init__(self, session: 'SparseCaptureSession') -> 'None':
        super().__init__(name='guided-preview', daemon=True)
        self.session = session
        self.lock = threading.Lock()
        self._event = threading.Event()
        self._alive = True
        self._frame = None
        self.result = None
        self.elapsed_ms = 0.0
        self.error = ''
        self._seq = 0

    def submit(self, frame: 'np.ndarray', timestamp: 'float | None'=None) -> 'None':
        self._frame = frame, timestamp
        self._event.set()

    def discard(self) -> 'None':
        self._frame = None
        self.result = None

    def stop(self) -> 'None':
        self._alive = False
        self._event.set()

    def run(self) -> 'None':
        while self._alive:
            self._event.wait(0.2)
            self._event.clear()
            item = self._frame
            self._frame = None
            if not item is None or not self._alive:
                continue
            frame, timestamp = item
            started = time.perf_counter()
            try:
                with self.lock:
                    preview = self.session.preview(frame, timestamp)
            except Exception as exc:
                self.error = f'{type(exc).__name__}: {exc}'
                continue
            elapsed = (time.perf_counter() - started) * 1000.0
            self.elapsed_ms = elapsed if self.elapsed_ms <= 0 else 0.7 * self.elapsed_ms + 0.3 * elapsed
            self._seq += 1
            self.result = self._seq, preview


class SparseBuildThread(QThread):
    progress = pyqtSignal(int, int, str)
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)
    def __init__(self, session: 'SparseCaptureSession', parent=None) -> 'None':
        super().__init__(parent)
        self.session = session

    def run(self) -> 'None':
        try:
            result = self.session.finish(progress=self.progress.emit)
            self.finished_ok.emit(result)
            return
        except SparseCaptureError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f'生成稀疏地图失败：{exc}\n{traceback.format_exc(limit=2)}')


class GuidedCaptureDialog(QDialog):
    _BASE_INTERVAL_MS = 33
    _ANGLE_SOUND_HOLD_S = 0.3
    _ANGLE_SOUND_GAP_S = 0.6
    def __init__(self, frame_provider: 'FrameProvider', parent=None, sounds: 'SoundBoard | None'=None) -> 'None':
        super().__init__(parent)
        self.sounds = sounds
        self._angle_announced = ''
        self._angle_candidate = ''
        self._angle_candidate_since = 0.0
        self._angle_last_sound = 0.0
        self.setWindowTitle('拍照建图 · Guided Capture')
        self.setModal(True)
        self.setSizeGripEnabled(True)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.frame_provider = frame_provider
        self.photo_dir = default_project_dir() / 'captures' / time.strftime('guided_%Y%m%d-%H%M%S')
        self.session = SparseCaptureSession(photo_dir=self.photo_dir)
        self.session.config.align_first_required = True
        self.result = None
        self._running = False
        self._first_auto_done = False
        self._build_thread = None
        self._timer = QTimer(self)
        self._timer.setInterval(self._BASE_INTERVAL_MS)
        self._timer.timeout.connect(self._tick)
        self._tick_ms = 0.0
        self._thumb_version = -1
        self._analyzer = None
        self._shown_frame = None
        self._submitted_frame = None
        self._preview_seq = 0
        self._preview = None
        self.saved_overview_path = None
        self._build_ui()
        self._update_buttons()
        fit_to_screen(self, 1240, 850)

    def _build_ui(self) -> 'None':
        root = QHBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(14)
        left = QVBoxLayout()
        left.setSpacing(8)
        subtitle = QLabel('停在清晰稳定画面拍第一张；移动后确保红色覆盖还在，再拍下一张。红色是全部已拍关键帧的覆盖并集，每拍一张立即并入总览，不攒到最后再拼。')
        subtitle.setWordWrap(True)
        subtitle.setObjectName('Muted')
        left.addWidget(subtitle)
        self.preview = CapturePreviewWidget()
        left.addWidget(self.preview, 1)
        hint = QLabel('红色区域是全部已拍关键帧的覆盖并集。规则：红色不能完全消失（重叠不足会拒绝），也不能几乎铺满（移动太少会拒绝）。每次保留 30%~50% 红色重叠最合适（最少 25%）；第二行起左右、上下两个方向都要有重叠。右上角圆形指示显示板子相对画面的偏转，每次拍照前把板边转到与画面边平行（指示变绿）。')
        hint.setWordWrap(True)
        hint.setStyleSheet('color: #F5A524;')
        left.addWidget(hint)
        root.addLayout(left, 1)
        panel = QWidget()
        right = QVBoxLayout(panel)
        right.setContentsMargins(0, 0, 4, 0)
        right.setSpacing(8)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(panel)
        scroll.setFixedWidth(int(round((22 * char_width(self) + 24) * 0.8)))
        self._right_scroll = scroll
        card = QFrame()
        card.setObjectName('Card')
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 12, 12, 12)
        card_layout.setSpacing(7)
        card_layout.addWidget(QLabel('捕获状态'))
        self.status_label = QLabel('点击「开始捕获」')
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet('font-size: 13px; color: #DDE9F4;')
        card_layout.addWidget(self.status_label)
        self.metrics_label = QLabel('关键帧 0 · 清晰度 — · 移动 —')
        self.metrics_label.setObjectName('Muted')
        self.metrics_label.setWordWrap(True)
        card_layout.addWidget(self.metrics_label)
        self.overlap_label = QLabel('已覆盖 —')
        self.overlap_label.setObjectName('Muted')
        self.overlap_label.setWordWrap(True)
        card_layout.addWidget(self.overlap_label)
        self.red_guard_label = QLabel('红区面积/外形：—')
        self.red_guard_label.setObjectName('Muted')
        self.red_guard_label.setWordWrap(True)
        card_layout.addWidget(self.red_guard_label)
        self.quality_label = QLabel('稳定性：等待')
        self.quality_label.setObjectName('Muted')
        self.quality_label.setWordWrap(True)
        card_layout.addWidget(self.quality_label)
        self.auto_first = QCheckBox('摆正并稳定后自动拍第一张')
        self.auto_first.setChecked(False)
        card_layout.addWidget(self.auto_first)
        self.rectify_check = QCheckBox('完成后按板边拉正（推荐）')
        self.rectify_check.setChecked(True)
        card_layout.addWidget(self.rectify_check)
        right.addWidget(card)
        overview_title = QLabel('增量总览（逐张合并）')
        overview_title.setObjectName('Muted')
        right.addWidget(overview_title)
        self.overview_label = QLabel('每拍一张会立即并入这里')
        self.overview_label.setObjectName('Card')
        self.overview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.overview_label.setMinimumHeight(118)
        self.overview_label.setMaximumHeight(138)
        self.overview_label.setWordWrap(True)
        self.overview_label.setStyleSheet('color: #7C8FA5; font-size: 11px;')
        right.addWidget(self.overview_label)
        self.start_button = QPushButton('开始捕获')
        self.start_button.setObjectName('Primary')
        self.start_button.clicked.connect(self.start_capture)
        self.capture_button = QPushButton('区域拍照')
        self.capture_button.setEnabled(False)
        self.capture_button.clicked.connect(self.capture_now)
        self.undo_button = QPushButton('撤销上张')
        self.undo_button.setEnabled(False)
        self.undo_button.setToolTip('后退一步：只取消最后拍的一张，之前的照片全部保留；可以连续撤销。')
        self.undo_button.clicked.connect(self.undo_last)
        self.finish_button = QPushButton('地图拼接')
        self.finish_button.setToolTip('拍完后把全部照片拼接成整张电路板地图')
        self.finish_button.setEnabled(False)
        self.finish_button.clicked.connect(self.finish_capture)
        self.cancel_button = QPushButton('取消')
        self.cancel_button.clicked.connect(self.reject)
        self.sound_button = QPushButton('音效设置')
        self.sound_button.setToolTip('开关提示音、调音量、把各个提示音换成自己喜欢的音频文件')
        self.sound_button.clicked.connect(self.edit_sounds)
        self.sound_button.setVisible(self.sounds is not None)
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        for row, pair in enumerate(((self.start_button, self.capture_button), (self.undo_button, self.sound_button), (self.finish_button, self.cancel_button))):
            for col, button in enumerate(pair):
                compact_button(button)
                grid.addWidget(button, row, col, Qt.AlignmentFlag.AlignLeft)
        grid.setColumnStretch(2, 1)
        right.addLayout(grid)
        self.auto_continue = QCheckBox('建图完成后自动进入核对')
        self.auto_continue.setChecked(True)
        self.auto_continue.setToolTip('整张图自动保存到拍照文件夹，并直接作为新工程打开，进入元件识别/人工核对。')
        right.addWidget(self.auto_continue)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        right.addWidget(self.progress)
        self.build_status = QLabel('至少拍摄 2 张后才能地图拼接')
        self.build_status.setObjectName('Muted')
        self.build_status.setWordWrap(True)
        right.addWidget(self.build_status)
        self.result_bar = QFrame()
        self.result_bar.setObjectName('Card')
        result_layout = QVBoxLayout(self.result_bar)
        result_layout.setContentsMargins(8, 7, 8, 7)
        self.result_label = QLabel('')
        self.result_label.setWordWrap(True)
        result_layout.addWidget(self.result_label)
        result_buttons = QHBoxLayout()
        result_buttons.setSpacing(6)
        apply_button = QPushButton('进入核对')
        apply_button.setObjectName('Primary')
        apply_button.setToolTip('作为新工程打开，进入元件识别与人工核对')
        apply_button.clicked.connect(self.accept)
        self.export_button = QPushButton('导出整张图…')
        self.export_button.clicked.connect(self.export_overview)
        compact_button(apply_button)
        compact_button(self.export_button)
        result_buttons.addWidget(apply_button)
        result_buttons.addWidget(self.export_button)
        result_buttons.addStretch(1)
        result_layout.addLayout(result_buttons)
        self.result_bar.hide()
        right.addWidget(self.result_bar)
        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setStyleSheet('color: #223044;')
        right.addWidget(divider)
        note = QLabel('说明：每拍一张都会立即并入上方低分辨率总览；完成后用于人工查看/自动标注，实时定位默认使用稀疏关键帧数据库。')
        note.setWordWrap(True)
        note.setObjectName('Muted')
        right.addWidget(note)
        right.addStretch(1)
        root.addWidget(scroll, 0)

    def _sound(self, key: 'str') -> 'None':
        if self.sounds is not None:
            self.sounds.play(key)

    def edit_sounds(self) -> 'None':
        if self.sounds is not None:
            edit_sound_settings(self.sounds, self)

    def _announce_angle(self, state: 'str') -> 'None':
        '''角度指示变绿/黄/红时报音；新颜色要稳定一小会儿，且两次之间有最短间隔。'''

        if state not in ('ok', 'warn', 'bad'):
            self._angle_candidate = ''
            return
        if state == self._angle_announced:
            self._angle_candidate = ''
            return
        now = time.monotonic()
        if state != self._angle_candidate:
            self._angle_candidate = state
            self._angle_candidate_since = now
            return
        if now - self._angle_candidate_since < self._ANGLE_SOUND_HOLD_S:
            return
        if now - self._angle_last_sound < self._ANGLE_SOUND_GAP_S:
            return
        self._angle_announced = state
        self._angle_candidate = ''
        self._angle_last_sound = now
        self._sound({'ok': 'angle_ok', 'warn': 'angle_warn', 'bad': 'angle_bad'}[state])

    def start_capture(self) -> 'None':
        restarting = self._running or self.session.count > 0 or self.result is not None
        if restarting:
            self._sound('restart')
        self._angle_announced = ''
        self._angle_candidate = ''
        analyzer = self._ensure_analyzer()
        with analyzer.lock:
            analyzer.discard()
            self.session.config.rectify_board = self.rectify_check.isChecked()
            self.session.reset()
        self._preview = None
        self._preview_seq = 0
        self._shown_frame = None
        self._submitted_frame = None
        self.result = None
        self._first_auto_done = False
        self._running = True
        self.result_bar.hide()
        self.build_status.setText('等待稳定画面…')
        self.progress.setValue(0)
        self.start_button.setText('重新开始')
        self.preview.set_data(None, [], '等待实时画面…')
        self._thumb_version = -1
        self.overview_label.setPixmap(QPixmap())
        self.overview_label.setText('每拍一张会立即并入这里')
        self.red_guard_label.setText('红区面积/外形：—')
        self.red_guard_label.setStyleSheet('color: #7C8FA5; font-size: 11px;')
        self._tick_ms = 0.0
        self._timer.setInterval(self._BASE_INTERVAL_MS)
        self._timer.start()
        self._update_buttons()

    def _ensure_analyzer(self) -> '_PreviewAnalyzer':
        if self._analyzer is None or not self._analyzer.is_alive():
            self._analyzer = _PreviewAnalyzer(self.session)
            self._analyzer.start()
        return self._analyzer

    def _stop_analyzer(self) -> 'None':
        analyzer = self._analyzer
        self._analyzer = None
        if analyzer is not None:
            analyzer.stop()
            analyzer.join(timeout=3.0)

    def _session_lock(self):
        return self._ensure_analyzer().lock

    def _tick(self) -> 'None':
        frame, frame_time = self.frame_provider()
        if frame is None:
            self.status_label.setText('没有实时画面，请先在主界面启动摄像头/演示')
            return
        analyzer = self._ensure_analyzer()
        if frame is not self._submitted_frame:
            self._submitted_frame = frame
            analyzer.submit(frame, frame_time if frame_time and frame_time > 0 else None)
        fresh = False
        result = analyzer.result
        if result is not None and result[0] != self._preview_seq:
            self._preview_seq, self._preview = result
            self._tick_ms = analyzer.elapsed_ms
            fresh = True
        preview = self._preview
        if frame is not self._shown_frame or fresh:
            self._shown_frame = frame
            if preview is None:
                self.preview.set_data(frame, [], '正在分析画面…')
            else:
                self.preview.set_data(frame, preview.coverage_polygons, preview.message, preview.can_capture, coverage_mask=preview.coverage_mask, alignment=(preview.board_angle, preview.angle_state), overlap_side=preview.overlap_side, overlap_vertical=preview.overlap_vertical, covered_fraction=preview.covered_fraction, overlap_reason=preview.reason)
        if not fresh or preview is None:
            if analyzer.error:
                self.build_status.setText(f'分析线程异常：{analyzer.error}')
            return
        self._update_metrics(preview)
        self._refresh_overview_thumb()
        if self._running and self.result is None:
            self._announce_angle(preview.angle_state)
        if self.auto_first.isChecked() and self.session.count == 0 and preview.stable and preview.can_capture and not self._first_auto_done:
            with analyzer.lock:
                acceptance = self.session.capture()
            if acceptance.accepted:
                self._sound('capture_ok')
                self._first_auto_done = True
                self._after_session_change()
                self.status_label.setText(acceptance.message)
                self.build_status.setText('第一张已保存并并入总览；移动电路板/视野并保留红色覆盖，再拍下一张。')
                self._refresh_overview_thumb()
        self._update_buttons()

    def _after_session_change(self) -> 'None':
        '''拍摄/撤销后旧的分析结果作废，等下一次分析。'''

        if self._analyzer is not None:
            self._analyzer.result = None
        self._preview = None
        self._submitted_frame = None

    def _update_metrics(self, preview: 'CapturePreview') -> 'None':
        self.status_label.setText(preview.message)
        self.quality_label.setText(f'稳定性：{'稳定' if preview.stable else '未稳定'} · 清晰度 {preview.sharpness:.0f}')
        local_text = '全图回退' if preview.global_fallback else '局部候选'
        self.overlap_label.setText(f'红色重叠 {preview.covered_fraction:.0%}（左右 {preview.overlap_side:.0%} · 上下 {preview.overlap_vertical:.0%}）· 内点 {preview.inliers} · {local_text}')
        red = preview.red_metrics
        if preview.red_anomaly:
            state = '异常'
            color = '#FF5F73'
        elif preview.red_warning:
            state = '波动'
            color = '#F5A524'
        else:
            state = '稳定'
            color = '#7C8FA5'
        text = f'红区面积 {red.area_fraction:.0%} · 连通 {red.components} · 外形 {state}'
        if preview.red_warning:
            text += f'（{preview.red_warning}）'
        self.red_guard_label.setText(text)
        self.red_guard_label.setStyleSheet(f'color: {color}; font-size: 11px;')
        self.metrics_label.setText(f'关键帧 {self.session.count} · 移动 {preview.motion_px:.1f}px · 匹配 {preview.matches} · 分析 {self._tick_ms:.0f}ms')

    def _refresh_overview_thumb(self) -> 'None':
        image = self.session.overview_image
        version = self.session.overview_version
        if image is None:
            self.overview_label.setText('拍照阶段只记录位姿/覆盖，完成后统一拼接')
            return
        if version == self._thumb_version:
            return
        self._thumb_version = version
        self._show_overview(image)

    def _show_overview(self, image: 'np.ndarray') -> 'None':
        if image is None or image.size == 0:
            return
        qimage = qimage_from_bgr(image)
        target_w = max(220, self.overview_label.width() - 12)
        target_h = max(100, self.overview_label.height() - 10)
        pixmap = QPixmap.fromImage(qimage).scaled(target_w, target_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.overview_label.setText('')
        self.overview_label.setPixmap(pixmap)

    def capture_now(self) -> 'None':
        with self._session_lock():
            acceptance = self.session.capture()
        if acceptance.accepted:
            self._sound('capture_ok')
            self._after_session_change()
        self.status_label.setText(acceptance.message)
        if self.session.count >= 2:
            self.build_status.setText(f'已拍摄 {self.session.count} 张，拍完后点「地图拼接」。')
        self._refresh_overview_thumb()
        self._update_buttons()

    def undo_last(self) -> 'None':
        if self.session.count == 0:
            return
        with self._session_lock():
            acceptance = self.session.undo_last()
        if acceptance.accepted:
            self._sound('undo_ok')
            self._after_session_change()
            self._first_auto_done = True
            self._thumb_version = -1
            self.build_status.setText(f'当前保留 {self.session.count} 张；对准位置后点「区域拍照」重拍。')
        self.status_label.setText(acceptance.message)
        self._refresh_overview_thumb()
        self._update_buttons()

    def _update_buttons(self) -> 'None':
        busy = self._build_thread is not None and self._build_thread.isRunning()
        self.capture_button.setEnabled(self._running and not busy and self._preview is not None and self._preview.can_capture)
        self.undo_button.setEnabled(self._running and not busy and self.result is None and self.session.count >= 1)
        self.finish_button.setEnabled(self.session.count >= 2 and not busy and self.result is None)
        self.start_button.setEnabled(not busy)
        self.cancel_button.setEnabled(not busy)

    def finish_capture(self) -> 'None':
        if self.session.count < 2:
            QMessageBox.information(self, '关键帧不足', '至少拍摄 2 张关键帧。')
            return
        self._running = False
        self._timer.stop()
        self._stop_analyzer()
        self.start_button.setEnabled(False)
        self.capture_button.setEnabled(False)
        self.undo_button.setEnabled(False)
        self.finish_button.setEnabled(False)
        self.cancel_button.setEnabled(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self._sound('build_start')
        self.build_status.setText('正在拼接地图…')
        self._build_thread = SparseBuildThread(self.session, self)
        self._build_thread.progress.connect(self._on_build_progress)
        self._build_thread.finished_ok.connect(self._on_build_ok)
        self._build_thread.failed.connect(self._on_build_failed)
        self._build_thread.finished.connect(self._on_build_done)
        self._build_thread.start()

    def _on_build_progress(self, current: 'int', total: 'int', message: 'str') -> 'None':
        total = max(1, total)
        self.progress.setRange(0, total)
        self.progress.setValue(min(current, total))
        self.build_status.setText(message)

    def _on_build_ok(self, result: 'SparseCaptureResult') -> 'None':
        self.result = result
        self._sound('build_done')
        self.preview.set_data(result.overview, [], '增量总览已生成', True, show_legend=False)
        self._thumb_version = self.session.overview_version
        self._show_overview(result.overview)
        self.status_label.setText('稀疏关键帧地图与增量总览已生成')
        self.quality_label.setText('定位模式：稀疏关键帧默认 + 全图周期校验')
        self.red_guard_label.setText(f'红区记忆：{self.session.count} 张；面积/外形参数已写入稀疏地图')
        self.red_guard_label.setStyleSheet('color: #7C8FA5; font-size: 11px;')
        self.overlap_label.setText(f'边缘对齐 {self.session.seam_refined_count} 张 · {result.rectify_message or '板边未校正'}')
        self.metrics_label.setText(f'关键帧 {result.keyframe_count} 张 · 已逐张合并 · {'板边已拉正' if result.rectified else '保留原板边'}')
        structure = f'\n结构：{result.structural_map.describe()}' if result.structural_map is not None else '\n结构：未生成'
        if result.structural_match is not None:
            structure += f'\n结构复核：{result.structural_match.inliers} 内点 / 置信度 {result.structural_match.confidence:.0%}'
        if result.pose_graph_optimized:
            structure += f'\n位姿图：{result.pose_graph_edges} 边 / {result.loop_closures} 回环 / RMS {result.pose_rms_before:.3f}→{result.pose_rms_after:.3f}'
        self.result_label.setText(f'关键帧 {result.keyframe_count} 张 · 增量总览 {result.overview.shape[1]}×{result.overview.shape[0]} px · 收尾耗时 {result.build_seconds:.2f}s{structure}')
        self.result_bar.show()
        saved = self._autosave_overview(result)
        self.build_status.setText((f'整张图已自动保存：{saved.name}（拍照文件夹）\n' if saved is not None else '整张图自动保存失败，请手动导出。\n') + '可以进入核对：自动识别（可选）+ 人工核对；结构特征已一并保存。')
        self.cancel_button.setEnabled(True)
        if self.auto_continue.isChecked():
            QTimer.singleShot(300, self.accept)

    def _autosave_overview(self, result: 'SparseCaptureResult') -> 'Path | None':
        try:
            self.photo_dir.mkdir(parents=True, exist_ok=True)
            target = self.photo_dir / time.strftime('整板_%Y%m%d-%H%M%S.png')
            write_image(target, result.overview)
        except Exception:
            self.saved_overview_path = None
        self.saved_overview_path = target
        return target

    def _on_build_failed(self, message: 'str') -> 'None':
        self.build_status.setText('地图拼接失败')
        QMessageBox.warning(self, '地图拼接失败', message)
        self._running = True
        self._timer.start()
        self.start_button.setEnabled(True)
        self.finish_button.setEnabled(self.session.count >= 2)
        self.cancel_button.setEnabled(True)

    def _on_build_done(self) -> 'None':
        thread = self._build_thread
        if thread is not None:
            thread.deleteLater()
        self._build_thread = None
        self._update_buttons()

    def open_photos_folder(self) -> 'None':
        self.photo_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.photo_dir)))

    def export_overview(self) -> 'None':
        if self.result is None:
            QMessageBox.information(self, '尚未完成', '请先完成地图拼接。')
            return
        default_name = time.strftime('PCB_AR_整板_%Y%m%d-%H%M%S.png')
        path, _ = QFileDialog.getSaveFileName(self, '导出整张板图', default_name, 'PNG 图像 (*.png);;JPEG 图像 (*.jpg *.jpeg);;所有文件 (*)')
        if not path:
            return
        target = Path(path)
        if not target.suffix:
            target = target.with_suffix('.png')
        try:
            write_image(target, self.result.overview)
        except Exception as exc:
            QMessageBox.warning(self, '导出失败', str(exc))
        QMessageBox.information(self, '整张图已导出', f'已导出：\n{target}\n\n尺寸 {self.result.overview.shape[1]}×{self.result.overview.shape[0]} px')

    def accept(self) -> 'None':
        if self.result is None:
            QMessageBox.information(self, '尚未完成', '请先完成地图拼接。')
            return
        self._timer.stop()
        self._stop_analyzer()
        super().accept()

    def reject(self) -> 'None':
        if self._build_thread is not None and self._build_thread.isRunning():
            QMessageBox.information(self, '正在生成', '请等待地图生成完成后再关闭。')
            return
        self._timer.stop()
        self._stop_analyzer()
        super().reject()

    def closeEvent(self, event) -> 'None':
        if self._build_thread is not None and self._build_thread.isRunning():
            QMessageBox.information(self, '正在生成', '请等待地图生成完成后再关闭。')
            event.ignore()
            return
        self._timer.stop()
        self._stop_analyzer()
        super().closeEvent(event)



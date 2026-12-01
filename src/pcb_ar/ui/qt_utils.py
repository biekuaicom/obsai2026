'''Qt 与 NumPy/OpenCV 的轻量转换工具。'''

from __future__ import annotations
import re
import numpy as np
from PyQt6.QtCore import QPointF, QRectF
from PyQt6.QtGui import (QColor, QImage, QTransform)

def qimage_from_bgr(frame: 'np.ndarray') -> 'QImage':
    if frame.ndim == 2:
        frame = np.stack([frame, frame, frame], axis=-1)
    if frame.shape[2] == 4:
        frame = frame[:, :, :3]
    if frame.dtype != np.uint8 or not frame.flags.c_contiguous:
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
    h, w = frame.shape[:2]
    stride = int(frame.strides[0])
    image = QImage(frame.data, w, h, stride, QImage.Format.Format_BGR888)
    return image.copy()

def qtransform_from_affine(matrix: 'np.ndarray') -> 'QTransform':
    m = np.asarray(matrix, dtype=float)
    if m.shape == (3, 3):
        m = m[:2, :]
    if m.shape != (2, 3):
        raise ValueError(f'期望 2x3 矩阵，收到 {m.shape}')
    a, b, tx = m[0]
    c, d, ty = m[1]
    return QTransform(float(a), float(c), 0.0, float(b), float(d), 0.0, float(tx), float(ty), 1.0)

def qcolor(hex_color: 'str', alpha: 'int'=255) -> 'QColor':
    color = QColor(hex_color)
    color.setAlpha(max(0, min(255, int(alpha))))
    return color

def scene_rect_from_points(points: 'np.ndarray') -> 'QRectF':
    pts = np.asarray(points)
    x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
    x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
    return QRectF(x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1))

def natural_key(text: 'str'):
    return [int(part) if part.isdigit() else part.lower() for part in re.split('(\\d+)', text or '')]

def qpoint(value: 'tuple[float, float]') -> 'QPointF':
    return QPointF(float(value[0]), float(value[1]))

def fit_to_screen(widget, width: 'int', height: 'int', fraction: 'float'=0.92) -> 'None':
    '''按当前屏幕可用区域（已含系统缩放/任务栏）设定窗口大小并居中。

    期望尺寸超过可用区域的 fraction 时缩到 fraction；窗口始终完整落在屏幕内，
    高 DPI / 小屏上底部按钮不会被挤出屏幕。
    '''

    from PyQt6.QtGui import QGuiApplication
    screen = None
    parent = widget.parentWidget() if hasattr(widget, 'parentWidget') else None
    if parent is not None and parent.screen() is not None:
        screen = parent.screen()
    if screen is None:
        screen = widget.screen() or QGuiApplication.primaryScreen()
    if screen is None:
        widget.resize(width, height)
        return
    area = screen.availableGeometry()
    w = int(min(width, area.width() * fraction))
    h = int(min(height, area.height() * fraction))
    minimum = widget.minimumSize()
    widget.setMinimumSize(min(minimum.width(), w), min(minimum.height(), h))
    widget.resize(w, h)
    widget.move(area.x() + (area.width() - w) // 2, area.y() + (area.height() - h) // 2)

_STYLE_CHAR_PX = 14

def char_width(widget) -> 'int':
    '''一个汉字在该控件字体下的宽度（逻辑像素，系统缩放由 Qt 处理）。'''

    return max(_STYLE_CHAR_PX, widget.fontMetrics().horizontalAdvance('中'))

def compact_button(button, chars: 'int'=0) -> 'None':
    '''按钮宽度 = 文字宽度 + 内边距 + 约半个字的留白（4 字按钮约 6 字宽）；chars>0 时至少按 chars 个汉字宽。'''

    from PyQt6.QtWidgets import QSizePolicy
    fm = button.fontMetrics()
    cw = char_width(button)
    text = fm.horizontalAdvance(button.text()) * cw / max(1, fm.horizontalAdvance('中'))
    width = max(cw * chars, int(round(text))) + cw // 2 + 24
    button.setFixedWidth(width)
    button.setSizePolicy(QSizePolicy.Policy.Fixed, button.sizePolicy().verticalPolicy())


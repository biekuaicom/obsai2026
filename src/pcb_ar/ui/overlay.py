'''AR 标注覆盖层：旋转矩形框、引线、常驻像素大小的参数气泡。'''

from __future__ import annotations
import math
from typing import Callable
import numpy as np
from PyQt6.QtCore import (QObject, QPoint, QPointF, QRect, QRectF, Qt, QTimer, pyqtSignal)
from PyQt6.QtGui import (QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen, QPolygonF)
from PyQt6.QtWidgets import (QGraphicsItem, QGraphicsLineItem, QGraphicsObject, QGraphicsPolygonItem, QGraphicsRectItem, QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView)
from pcb_ar.core.geo import (BBox, matrix_scale, transform_bbox)
from pcb_ar.core.models import Component, Project
from pcb_ar.ui.qt_utils import qcolor, qtransform_from_affine
_EDGE_CURSORS = {'l': Qt.CursorShape.SizeHorCursor, 'r': Qt.CursorShape.SizeHorCursor, 't': Qt.CursorShape.SizeVerCursor, 'b': Qt.CursorShape.SizeVerCursor, 'lt': Qt.CursorShape.SizeFDiagCursor, 'rb': Qt.CursorShape.SizeFDiagCursor, 'rt': Qt.CursorShape.SizeBDiagCursor, 'lb': Qt.CursorShape.SizeBDiagCursor, 'move': Qt.CursorShape.SizeAllCursor}

class ComponentBoxItem(QGraphicsRectItem):
    '''元件框。防误调整：只有“已选中”的框能拖动/拉伸；点没选中的框只会选中它，不会改动它。'''

    HANDLE_PX = 6.0
    DRAG_START_PX = 4.0
    def __init__(self, component: 'Component', on_click: 'Callable[[str], None]', on_edit: 'Callable[[str], None]', on_geometry: 'Callable[[str, QRectF], None] | None'=None, units_per_px: 'Callable[[], float] | None'=None, can_edit: 'Callable[[], bool] | None'=None) -> 'None':
        super().__init__(QRectF(*component.bbox.as_list()))
        self.component_id = component.id
        self._color = QColor(component.status_color)
        self._selected = False
        self._hover = False
        self._flash = False
        self._on_click = on_click
        self._on_edit = on_edit
        self._on_geometry = on_geometry
        self._units_per_px = units_per_px or (lambda: 1.0)
        self._can_edit = can_edit or (lambda: True)
        self._drag = None
        self._dragged = False
        self._pad = 5.0
        self.setAcceptHoverEvents(True)
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setZValue(10)

    def _tol(self) -> 'float':
        return self.HANDLE_PX * max(0.0001, float(self._units_per_px()))

    def refresh_handles(self) -> 'None':
        pad = max(5.0, self._tol() * 1.5) if self._selected else 5.0
        if abs(pad - self._pad) > 0.001:
            self.prepareGeometryChange()
            self._pad = pad

    def boundingRect(self) -> 'QRectF':
        return self.rect().adjusted(-self._pad, -self._pad, self._pad, self._pad)

    def shape(self) -> 'QPainterPath':
        path = QPainterPath()
        if self._selected and self._can_edit():
            t = self._tol()
            path.addRect(self.rect().adjusted(-t, -t, t, t))
            return path
        path.addRect(self.rect())
        return path

    def hit_zone(self, pos: 'QPointF') -> 'str':
        '''pos（元件坐标）落在哪：l/r/t/b 边、lt/rt/lb/rb 角、move 框内，框外返回空串。'''

        r = self.rect()
        t = self._tol()
        if not r.adjusted(-t, -t, t, t).contains(pos):
            return ''
        tx = min(t, r.width() / 3.0)
        ty = min(t, r.height() / 3.0)
        horiz = 'l' if pos.x() <= r.left() + tx else 'r' if pos.x() >= r.right() - tx else ''
        vert = 't' if pos.y() <= r.top() + ty else 'b' if pos.y() >= r.bottom() - ty else ''
        return horiz + vert or 'move'

    @staticmethod
    def resized(rect: 'QRectF', zone: 'str', delta: 'QPointF', min_size: 'float'=1.0) -> 'QRectF':
        left, top, right, bottom = rect.left(), rect.top(), rect.right(), rect.bottom()
        if zone == 'move':
            return rect.translated(delta)
        if 'l' in zone:
            left = min(left + delta.x(), right - min_size)
        if 'r' in zone:
            right = max(right + delta.x(), left + min_size)
        if 't' in zone:
            top = min(top + delta.y(), bottom - min_size)
        if 'b' in zone:
            bottom = max(bottom + delta.y(), top + min_size)
        return QRectF(QPointF(left, top), QPointF(right, bottom))

    def paint(self, painter: 'QPainter', option, widget=None) -> 'None':
        color = QColor(self._color)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self._selected:
            glow = QColor(color)
            glow.setAlpha(70)
            pen = QPen(glow, 5.5)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect())
        pen = QPen(color, 2.7 if self._selected else 1.7)
        pen.setCosmetic(True)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        fill = QColor(color)
        fill.setAlpha(44 if self._hover or self._selected else 20)
        painter.setBrush(fill)
        painter.drawRect(self.rect())
        if self._flash:
            flash_fill = QColor(color)
            flash_fill.setAlpha(120)
            pen = QPen(QColor(255, 255, 255, 245), 4.0)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(flash_fill)
            painter.drawRect(self.rect())
        if self._selected:
            editable = self._can_edit()
            r = self.rect()
            half = (3.5 if editable else 2.5) * max(0.0001, float(self._units_per_px()))
            painter.setBrush(QColor('#0B1420') if editable else color)
            pen = QPen(color, 1.4)
            pen.setCosmetic(True)
            painter.setPen(pen)
            points = [(r.left(), r.top()), (r.center().x(), r.top()), (r.right(), r.top()), (r.right(), r.center().y()), (r.right(), r.bottom()), (r.center().x(), r.bottom()), (r.left(), r.bottom()), (r.left(), r.center().y())]
            if not editable:
                points = points[::2]
            for x, y in points:
                painter.drawRect(QRectF(x - half, y - half, half * 2, half * 2))

    def set_status_color(self, color: 'str') -> 'None':
        self._color = QColor(color)
        self.update()

    def set_selected(self, selected: 'bool') -> 'None':
        if self._selected != selected:
            self._selected = selected
            self._drag = None
            self.refresh_handles()
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.update()

    def set_flash(self, on: 'bool') -> 'None':
        if self._flash != on:
            self._flash = on
            self.update()

    def set_stale(self, stale: 'bool') -> 'None':
        if stale:
            self.setOpacity(0.55)
            return
        self.setOpacity(1.0)

    def hoverEnterEvent(self, event) -> 'None':
        self._hover = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> 'None':
        self._hover = False
        self.update()
        super().hoverLeaveEvent(event)

    def hoverMoveEvent(self, event) -> 'None':
        if self._selected and self._can_edit() and self._on_geometry is not None:
            zone = self.hit_zone(event.pos())
            self.setCursor(_EDGE_CURSORS.get(zone, Qt.CursorShape.PointingHandCursor))
        super().hoverMoveEvent(event)

    def mousePressEvent(self, event) -> 'None':
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        was_selected = self._selected
        self._on_click(self.component_id)
        self._drag = None
        self._dragged = False
        if was_selected and self._can_edit() and self._on_geometry is not None:
            zone = self.hit_zone(event.pos())
            if zone:
                self._drag = zone, QPointF(event.pos()), QRectF(self.rect())
        event.accept()

    def mouseMoveEvent(self, event) -> 'None':
        if self._drag is None:
            event.accept()
            return
        zone, start, original = self._drag
        delta = event.pos() - start
        if not self._dragged:
            screen = event.screenPos() - event.buttonDownScreenPos(Qt.MouseButton.LeftButton)
            if abs(screen.x()) + abs(screen.y()) < self.DRAG_START_PX:
                return
            self._dragged = True
        self.setRect(self.resized(original, zone, delta, min_size=max(1.0, self._tol() * 0.5)))
        event.accept()

    def mouseReleaseEvent(self, event) -> 'None':
        drag, dragged = self._drag, self._dragged
        self._drag = None
        self._dragged = False
        if drag is not None and dragged and self._on_geometry is not None:
            self._on_geometry(self.component_id, QRectF(self.rect()))
        event.accept()

    def cancel_drag(self, original: 'QRectF | None'=None) -> 'None':
        if self._drag is not None:
            self.setRect(self._drag[2] if original is None else original)
        self._drag = None
        self._dragged = False

    def mouseDoubleClickEvent(self, event) -> 'None':
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_edit(self.component_id)
        event.accept()


class LabelBubble(QGraphicsObject):
    '''固定屏幕尺寸的气泡。通过 ItemIgnoresTransformations 保证缩放后仍可读。'''

    ''
    ''
    ''
    ''
    ''
    ''
    ''
    ''
    def __init__(self, component: 'Component', on_click: 'Callable[[str], None]', on_edit: 'Callable[[str], None]') -> 'None':
        super().__init__()
        self.component_id = component.id
        self._component = component
        self._on_click = on_click
        self._on_edit = on_edit
        self._expanded = False
        self._selected = False
        self._hover = False
        self._stale = False
        self._compact_size = (170, 30)
        self._expanded_size = (238, 106)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setZValue(30)
        self._font_header = QFont('Microsoft YaHei UI', 9)
        self._font_header.setBold(True)
        self._font_body = QFont('Microsoft YaHei UI', 9)
        self._font_tiny = QFont('Microsoft YaHei UI', 8)
        self._measure()
        self._refresh_tooltip()

    def _measure(self) -> 'None':
        fm_h = QFontMetricsF(self._font_header)
        fm_b = QFontMetricsF(self._font_body)
        text = self._component.refdes
        value = self._component.primary_value
        width = 24 + fm_h.horizontalAdvance(text) + 7 + min(120.0, fm_b.horizontalAdvance(value)) + 18
        width = max(116.0, min(250.0, width))
        self._compact_size = int(round(width)), 30
        max_line = 0.0
        for name, val in self._component.display_lines(limit=3):
            max_line = max(max_line, fm_b.horizontalAdvance(f'{name}  {val}'))
        width = max(228.0, min(294.0, 18 + max_line + 18))
        self._expanded_size = int(round(width)), 104
        self.prepareGeometryChange()
        self.update()

    def size_for(self, expanded: 'bool') -> 'tuple[int, int]':
        if expanded:
            return self._expanded_size
        return self._compact_size

    @property
    def expanded(self) -> 'bool':
        return self._expanded

    def set_expanded(self, expanded: 'bool') -> 'None':
        if self._expanded != expanded:
            self._expanded = expanded
            self.prepareGeometryChange()
            self.update()

    def set_selected(self, selected: 'bool') -> 'None':
        self._selected = selected
        self.update()

    def set_stale(self, stale: 'bool') -> 'None':
        self._stale = stale
        self.update()

    def set_component(self, component: 'Component') -> 'None':
        self._component = component
        self._measure()
        self._refresh_tooltip()
        self.update()

    def _refresh_tooltip(self) -> 'None':
        comp = self._component
        lines = [f'{comp.refdes}  [{comp.status_label}]', f'类别：{comp.category}']
        for name, value in comp.display_lines(limit=3):
            lines.append(f'{name}：{value or '—'}')
        lines.append('单击选中，再次单击或双击快速修改 3 个核心参数')
        self.setToolTip('\n'.join(lines))

    def boundingRect(self) -> 'QRectF':
        width, height = self.size_for(self._expanded)
        return QRectF(-1, -1, width + 4, height + 6)

    def shape(self) -> 'QPainterPath':
        width, height = self.size_for(self._expanded)
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, width, height), 7, 7)
        return path

    def paint(self, painter: 'QPainter', option, widget=None) -> 'None':
        comp = self._component
        width, height = self.size_for(self._expanded)
        status = QColor(comp.status_color)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 95))
        painter.drawRoundedRect(QRectF(1.5, 2.5, width, height), 8, 8)
        bg = QColor(11, 20, 32, 244)
        painter.setBrush(bg)
        border = QColor(status)
        border.setAlpha(230 if self._selected or self._hover else 150)
        pen = QPen(border, 2.0 if self._selected else 1.1)
        painter.setPen(pen)
        painter.drawRoundedRect(QRectF(0, 0, width, height), 7, 7)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(status)
        painter.drawRoundedRect(QRectF(0.5, 7, 2.6, height - 14), 1.3, 1.3)
        painter.setBrush(status)
        painter.drawEllipse(QPointF(13, 15), 3.6, 3.6)
        header_font = QFont(self._font_header)
        body_font = QFont(self._font_body)
        tiny_font = QFont(self._font_tiny)
        fm_h = QFontMetricsF(header_font)
        fm_b = QFontMetricsF(body_font)
        painter.setFont(header_font)
        painter.setPen(QColor('#F1F7FD'))
        header_width = fm_h.horizontalAdvance(comp.refdes)
        painter.drawText(QPointF(23, 19), comp.refdes)
        if not self._expanded:
            painter.setFont(body_font)
            painter.setPen(QColor('#9FB2C5'))
            x = 23 + header_width + 7
            available = width - x - 10
            value = fm_b.elidedText(comp.primary_value or comp.category, Qt.TextElideMode.ElideRight, available)
            painter.drawText(QPointF(x, 19), value)
            if self._stale:
                painter.setFont(tiny_font)
                painter.setPen(QColor('#F5A524'))
                painter.drawText(QPointF(width - 28, 19), '跟丢')
            return
        pill_w, pill_h = 46.0, 17.0
        pill_rect = QRectF(width - pill_w - 8, 5, pill_w, pill_h)
        pill_bg = QColor(status)
        pill_bg.setAlpha(35)
        painter.setBrush(pill_bg)
        painter.setPen(QPen(QColor(status.red(), status.green(), status.blue(), 120), 0.8))
        painter.drawRoundedRect(pill_rect, 8, 8)
        painter.setFont(tiny_font)
        painter.setPen(status)
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, comp.status_label)
        painter.setPen(QPen(QColor(40, 58, 78, 180), 0.8))
        painter.drawLine(QPointF(11, 27.5), QPointF(width - 10, 27.5))
        lines = comp.display_lines(limit=3)
        while len(lines) < 3:
            lines.append((f'参数{len(lines) + 1}', ''))
        painter.setFont(body_font)
        for index, (name, value) in enumerate(lines[:3]):
            y = 43.5 + index * 18.3
            painter.setPen(QColor('#8294A8'))
            label = fm_b.elidedText(name or f'参数{index + 1}', Qt.TextElideMode.ElideRight, 52)
            painter.drawText(QPointF(13, y), label)
            painter.setPen(QColor('#DDE9F4') if value else QColor('#526274'))
            available = width - 75
            text = fm_b.elidedText(value or '—', Qt.TextElideMode.ElideRight, available)
            painter.drawText(QPointF(70, y), text)
        painter.setFont(tiny_font)
        painter.setPen(QColor('#526B84'))
        hint = '双击编辑 · 右侧栏查看全部字段'
        painter.drawText(QPointF(13, height - 8), fm_b.elidedText(hint, Qt.TextElideMode.ElideRight, width - 26))

    def hoverEnterEvent(self, event) -> 'None':
        self._hover = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> 'None':
        self._hover = False
        self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event) -> 'None':
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_click(self.component_id)
        event.accept()

    def mouseDoubleClickEvent(self, event) -> 'None':
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_edit(self.component_id)
        event.accept()


class AnnotationOverlay(QObject):
    selection_changed = pyqtSignal(str)
    edit_requested = pyqtSignal(str)
    geometry_edited = pyqtSignal(str, object)
    SELECTED_CLEARANCE = 26
    def __init__(self, scene: 'QGraphicsScene', view: 'QGraphicsView', parent=None) -> 'None':
        super().__init__(parent)
        self.scene = scene
        self.view = view
        self.project = None
        self.matrix = None
        self.state = 'searching'
        self._items = {}
        self._selected_id = ''
        self._labels_visible = True
        self._labels_all = False
        self._expanded_all = False
        self._overlay_visible = True
        self._interactive = True
        self._boxes_locked = False
        self._sample_items = []

    def set_project(self, project: 'Project | None') -> 'None':
        self._clear_items()
        self.project = project
        self._selected_id = ''
        if project is not None:
            self._build_items(project)
        self.emit_selection()
        self.refresh_geometry()

    def rebuild(self, project: 'Project | None'=None) -> 'None':
        if project is not None:
            self.project = project
        keep = self._selected_id
        self.set_project(self.project)
        if keep:
            if self.project is not None:
                if self.project.find_by_id(keep):
                    self.select(keep, emit=True)

    def _clear_items(self) -> 'None':
        for entry in self._items.values():
            for item in entry.values():
                if item.scene() is self.scene:
                    self.scene.removeItem(item)
        self._items.clear()

    def _build_items(self, project: 'Project') -> 'None':
        for comp in project.components:
            box = ComponentBoxItem(comp, self._on_box_clicked, self._request_edit, on_geometry=self._on_box_geometry, units_per_px=self.units_per_screen_px, can_edit=(lambda: not self._boxes_locked))
            box.setToolTip(f'{comp.refdes} · {comp.status_label}\n{comp.category}  {comp.primary_value}\n单击选中，双击编辑')
            bubble = LabelBubble(comp, self._on_bubble_clicked, self._request_edit)
            leader = QGraphicsLineItem()
            pen = QPen(QColor(comp.status_color), 1.1, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            pen.setDashPattern([4, 4])
            leader.setPen(pen)
            leader.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            leader.setZValue(20)
            self.scene.addItem(box)
            self.scene.addItem(leader)
            self.scene.addItem(bubble)
            self._items[comp.id] = {'box': box, 'bubble': bubble, 'leader': leader}
            if not comp.probe_rects:
                continue
            self._items[comp.id]['probes'] = [self._make_probe_item(r) for r in comp.probe_rects]
            continue
        self._apply_visibility()

    def _make_probe_item(self, rect: 'BBox') -> 'QGraphicsRectItem':
        '''红色检测框（表笔检测用）：只显示，不接收鼠标，点击穿透到黄框。'''

        item = QGraphicsRectItem(QRectF(rect.x, rect.y, rect.w, rect.h))
        pen = QPen(QColor('#FF3B30'), 2.0)
        pen.setCosmetic(True)
        item.setPen(pen)
        item.setBrush(QColor(255, 59, 48, 26))
        item.setZValue(18)
        item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.scene.addItem(item)
        return item

    def set_probe_samples(self, samples: 'list[dict] | None', tips: 'list | None'=None) -> 'None':
        '''画出表笔检测实际取样的位置（画面原图坐标，青色；压住时变绿）、每个红框的实时变化值，
        以及找到的表笔尖（品红色十字）。samples：ProbeFrame.samples；tips：ProbeFrame.tips；None = 清除。'''

        for item in self._sample_items:
            if item.scene() is self.scene:
                self.scene.removeItem(item)
        self._sample_items = []
        font = QFont()
        font.setPointSizeF(9.5)
        font.setBold(True)
        tip_pen = QPen(QColor('#FF2BD6'), 2.0)
        tip_pen.setCosmetic(True)
        for x, y in tips or []:
            for dx, dy in ((7.0, 0.0), (0.0, 7.0)):
                line = QGraphicsLineItem(x - dx, y - dy, x + dx, y + dy)
                line.setPen(tip_pen)
                line.setZValue(20)
                line.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                self.scene.addItem(line)
                self._sample_items.append(line)
        for info in samples or []:
            color = QColor('#34C759') if info.get('pressed') else QColor('#00E5FF')
            for name, quad, score, tip in zip('AB', info.get('quads', []), info.get('scores', []), info.get('tips', [False, False])):
                if tip:
                    name += '●'
                poly = QGraphicsPolygonItem(QPolygonF([QPointF(float(x), float(y)) for x, y in quad]))
                pen = QPen(color, 1.6, Qt.PenStyle.DashLine)
                pen.setCosmetic(True)
                poly.setPen(pen)
                poly.setZValue(19)
                poly.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                text = QGraphicsSimpleTextItem(f'{name} {score:.0f}')
                text.setFont(font)
                text.setBrush(color)
                text.setPen(QPen(QColor(0, 0, 0, 200), 0.6))
                text.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
                text.setPos(float(np.min(quad[:, 0])), float(np.max(quad[:, 1])) + 2.0)
                text.setZValue(19)
                text.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                for item in poly, text:
                    self.scene.addItem(item)
                    self._sample_items.append(item)
                continue
            continue

    def set_probe_rects(self, component_id: 'str', rects: 'list[BBox]') -> 'None':
        '''替换某个元件的红色检测框（板坐标，最多 2 个）。'''

        entry = self._items.get(component_id)
        if entry is None:
            return
        for old in entry.pop('probes', []):
            if old.scene() is self.scene:
                self.scene.removeItem(old)
        if rects:
            entry['probes'] = [self._make_probe_item(r) for r in rects]

    @property
    def selected_id(self) -> 'str':
        return self._selected_id

    def _on_box_clicked(self, component_id: 'str') -> 'None':
        self.select(component_id)

    def _on_box_geometry(self, component_id: 'str', rect: 'QRectF') -> 'None':
        rect = rect.normalized()
        self.geometry_edited.emit(component_id, BBox(rect.x(), rect.y(), rect.width(), rect.height()))

    def units_per_screen_px(self) -> 'float':
        '''1 个屏幕像素对应多少整板像素（框的坐标单位）。'''

        try:
            view_scale = float(self.view.transform().m11())
        except Exception:
            view_scale = 1.0
        board_scale = matrix_scale(self.matrix) if self.matrix is not None else 1.0
        return 1.0 / max(1e-6, view_scale * max(1e-6, board_scale))

    @property
    def boxes_locked(self) -> 'bool':
        return self._boxes_locked

    def set_boxes_locked(self, locked: 'bool') -> 'None':
        self._boxes_locked = bool(locked)
        entry = self._items.get(self._selected_id)
        if entry is not None:
            entry['box'].update()

    def cancel_drag(self) -> 'None':
        for entry in self._items.values():
            entry['box'].cancel_drag()

    def _on_bubble_clicked(self, component_id: 'str') -> 'None':
        if self._selected_id == component_id:
            self.edit_requested.emit(component_id)
            return
        self.select(component_id)

    def _request_edit(self, component_id: 'str') -> 'None':
        self.select(component_id)
        self.edit_requested.emit(component_id)

    def select(self, component_id: 'str', emit: 'bool'=True) -> 'None':
        if component_id and component_id not in self._items:
            component_id = ''
        if component_id == self._selected_id:
            if emit:
                self.selection_changed.emit(component_id)
            return
        if self._selected_id in self._items:
            self._items[self._selected_id]['box'].set_selected(False)
            self._items[self._selected_id]['bubble'].set_selected(False)
        self._selected_id = component_id
        if component_id in self._items:
            self._items[component_id]['box'].set_selected(True)
            self._items[component_id]['bubble'].set_selected(True)
            self.refresh_geometry()
        else:
            self.refresh_geometry()
        if emit:
            self.selection_changed.emit(component_id)

    def clear_selection(self, emit: 'bool'=True) -> 'None':
        self.select('', emit=emit)

    def flash_component(self, component_id: 'str', times: 'int'=2, period_ms: 'int'=140) -> 'bool':
        '''让元件框亮闪几下（表笔命中提示）。元件不存在返回 False。'''

        entry = self._items.get(component_id)
        if entry is None:
            return False
        box = entry['box']
        steps = max(1, int(times)) * 2
        state = {'n': 0}
        timer = QTimer(self)
        timer.setInterval(max(20, int(period_ms)))
        def tick() -> 'None':
            n = state['n']
            state['n'] = n + 1
            try:
                box.set_flash(n % 2 == 0 and n < steps)
            except RuntimeError:
                n = steps
            if n >= steps:
                timer.stop()
                timer.deleteLater()

        timer.timeout.connect(tick)
        tick()
        timer.start()
        return True

    def emit_selection(self) -> 'None':
        self.selection_changed.emit(self._selected_id)

    def set_interactive(self, interactive: 'bool') -> 'None':
        self._interactive = bool(interactive)
        buttons = Qt.MouseButton.LeftButton if interactive else Qt.MouseButton.NoButton
        for entry in self._items.values():
            entry['box'].setAcceptedMouseButtons(buttons)
            entry['bubble'].setAcceptedMouseButtons(buttons)

    def set_labels_visible(self, visible: 'bool') -> 'None':
        self._labels_visible = bool(visible)
        self.refresh_geometry()

    @property
    def labels_all(self) -> 'bool':
        return self._labels_all

    def set_labels_all(self, show_all: 'bool') -> 'None':
        self._labels_all = bool(show_all)
        self.refresh_geometry()

    def set_expanded_all(self, expanded: 'bool') -> 'None':
        self._expanded_all = bool(expanded)
        self.refresh_geometry()

    def set_overlay_visible(self, visible: 'bool') -> 'None':
        self._overlay_visible = bool(visible)
        self._apply_visibility()
        self.refresh_geometry()

    def update_pose(self, matrix: 'np.ndarray | None', state: 'str'='locked') -> 'None':
        self.matrix = None if matrix is None else np.asarray(matrix, dtype=np.float32)
        self.state = state
        self._apply_visibility()
        if self.matrix is None or self.project is None:
            self._hide_annotations()
            return
        try:
            qtransform = qtransform_from_affine(self.matrix)
        except ValueError:
            self._hide_annotations()
        stale = state in ('stale', 'lost')
        for comp in self.project.components:
            entry = self._items.get(comp.id)
            if entry is not None:
                entry['box'].setTransform(qtransform)
                for probe in entry.get('probes', []):
                    probe.setTransform(qtransform)
                entry['box'].set_stale(stale)
                entry['bubble'].set_stale(state == 'stale')
        self.refresh_geometry()

    def refresh_geometry(self) -> 'None':
        if self.project is None:
            return
        selected = self._items.get(self._selected_id)
        if selected is not None:
            selected['box'].refresh_handles()
        if not self._overlay_visible:
            self._hide_annotations()
            return
        if self.matrix is None:
            self._hide_annotations()
            return
        scene_rect = self.scene.sceneRect()
        if scene_rect.isEmpty():
            self._hide_annotations()
            return
        stale = self.state in ('stale', 'lost')
        for comp in self.project.components:
            entry = self._items.get(comp.id)
            if entry is not None:
                projected = transform_bbox(self.matrix, comp.bbox)
                intersects = projected.intersects(BBox(scene_rect.left() - 20, scene_rect.top() - 20, scene_rect.width() + 40, scene_rect.height() + 40))
                entry['box'].setVisible(intersects)
                if intersects:
                    continue
                entry['bubble'].setVisible(False)
                entry['leader'].setVisible(False)
        self._layout_labels()

    def _layout_labels(self) -> 'None':
        if self.project is None or self.matrix is None:
            return
        if not self._labels_visible:
            for entry in self._items.values():
                entry['bubble'].setVisible(False)
                entry['leader'].setVisible(False)
            return
        viewport = self.view.viewport().rect()
        if viewport.width() < 60 or viewport.height() < 60:
            return
        scene_rect = self.scene.sceneRect()
        visible_items = []
        for comp in self.project.components:
            entry = self._items.get(comp.id)
            if entry is None:
                continue
            if entry['box'].isVisible():
                if not self._labels_all and comp.id != self._selected_id:
                    pass
            entry['bubble'].setVisible(False)
            entry['leader'].setVisible(False)
            continue
            projected = transform_bbox(self.matrix, comp.bbox)
            if not projected.intersects(BBox(scene_rect.left() - 5, scene_rect.top() - 5, scene_rect.width() + 10, scene_rect.height() + 10)):
                continue
            top_left = self.view.mapFromScene(QPointF(projected.x, projected.y))
            bottom_right = self.view.mapFromScene(QPointF(projected.x2, projected.y2))
            box_screen = QRect(top_left, bottom_right).normalized()
            if not box_screen.intersects(viewport.adjusted(-30, -30, 30, 30)):
                continue
            if not viewport.adjusted(-8, -8, 8, 8).contains(box_screen.center()):
                continue
            visible_items.append((float(box_screen.y()), float(box_screen.x()), comp, entry, box_screen))
            continue
        visible_items.sort(key=(lambda item: (0 if item[2].id == self._selected_id else 1, item[0], item[1])))
        occupied = []
        selected_keepout = QRect()
        for _, _, comp, _entry, box_screen in visible_items:
            if comp.id == self._selected_id:
                selected_keepout = box_screen.adjusted(-self.SELECTED_CLEARANCE, -self.SELECTED_CLEARANCE, self.SELECTED_CLEARANCE, self.SELECTED_CLEARANCE)
        for _, _, comp, entry, box_screen in visible_items:
            bubble = entry['bubble']
            leader = entry['leader']
            selected = comp.id == self._selected_id
            expanded = self._expanded_all or selected
            bubble.set_expanded(expanded)
            width, height = bubble.size_for(expanded)
            gap = self.SELECTED_CLEARANCE if selected else 8
            own_keepout = box_screen.adjusted(-gap + 2, -gap + 2, gap - 2, gap - 2)
            candidates = self._candidate_positions(box_screen, width, height, viewport, gap)
            chosen = candidates[0][0]
            best_score = float('inf')
            for rect, distance in candidates:
                overlap = sum((self._intersection_area(rect, other) for other in occupied))
                covers_box = self._intersection_area(rect, own_keepout)
                if not selected and not selected_keepout.isNull():
                    covers_box += self._intersection_area(rect, selected_keepout)
                score = covers_box * 60.0 + overlap * 10.0 + distance * 0.02
                if score < best_score:
                    best_score = score
                    chosen = rect
            occupied.append(chosen.adjusted(-2, -2, 2, 2))
            bubble.setPos(self.view.mapToScene(chosen.topLeft()))
            bubble.setVisible(True)
            start_screen = self._nearest_point(box_screen, chosen.center())
            end_screen = self._nearest_point(chosen, start_screen)
            start = self.view.mapToScene(start_screen.toPoint())
            end = self.view.mapToScene(end_screen.toPoint())
            leader.setLine(start.x(), start.y(), end.x(), end.y())
            color = QColor(comp.status_color)
            color.setAlpha(160)
            pen = QPen(color, 1.1, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            pen.setDashPattern([4, 4])
            leader.setPen(pen)
            leader.setVisible(True)
            leader.setOpacity(0.55 if self.state == 'stale' else 1.0)
            continue

    @staticmethod
    def _nearest_point(rect: 'QRect', point: 'QPointF') -> 'QPointF':
        '''rect 边界上（含内部）离 point 最近的点。'''

        x = min(max(point.x(), rect.left()), rect.right())
        y = min(max(point.y(), rect.top()), rect.bottom())
        return QPointF(x, y)

    def _candidate_positions(self, box: 'QRect', width: 'int', height: 'int', viewport: 'QRect', gap: 'int'=8) -> 'list[tuple[QRect, float]]':
        raw = [QRect(box.left(), box.top() - height - gap, width, height), QRect(box.left(), box.bottom() + gap, width, height), QRect(box.right() - width, box.top() - height - gap, width, height), QRect(box.right() - width, box.bottom() + gap, width, height), QRect(box.right() + gap, box.center().y() - height // 2, width, height), QRect(box.left() - width - gap, box.center().y() - height // 2, width, height), QRect(box.right() + gap, box.top(), width, height), QRect(box.left() - width - gap, box.top(), width, height), QRect(box.right() + gap, box.bottom() - height, width, height), QRect(box.left() - width - gap, box.bottom() - height, width, height), QRect(box.right() + gap, box.top() - height - gap, width, height), QRect(box.left() - width - gap, box.bottom() + gap, width, height)]
        raw += [QRect(viewport.left(), viewport.top(), width, height), QRect(viewport.right() - width, viewport.top(), width, height), QRect(viewport.left(), viewport.bottom() - height, width, height), QRect(viewport.right() - width, viewport.bottom() - height, width, height)]
        results = []
        for rect in raw:
            clamped = self._clamp_rect(rect, viewport)
            center = clamped.center()
            dx = max(0, box.left() - center.x(), center.x() - box.right())
            dy = max(0, box.top() - center.y(), center.y() - box.bottom())
            distance = math.hypot(dx, dy)
            results.append((clamped, distance))
        return results

    @staticmethod
    def _clamp_rect(rect: 'QRect', viewport: 'QRect') -> 'QRect':
        x = min(max(rect.x(), viewport.left() + 5), viewport.right() - rect.width() - 5)
        y = min(max(rect.y(), viewport.top() + 5), viewport.bottom() - rect.height() - 5)
        return QRect(x, y, rect.width(), rect.height())

    @staticmethod
    def _intersection_area(a: 'QRect', b: 'QRect') -> 'int':
        inter = a.intersected(b)
        if inter.isEmpty():
            return 0
        return inter.width() * inter.height()

    def _apply_visibility(self) -> 'None':
        for entry in self._items.values():
            entry['box'].setVisible(self._overlay_visible)
            for probe in entry.get('probes', []):
                probe.setVisible(self._overlay_visible)
            if self._overlay_visible:
                continue
            entry['bubble'].setVisible(False)
            entry['leader'].setVisible(False)

    def _hide_annotations(self) -> 'None':
        for entry in self._items.values():
            entry['box'].setVisible(False)
            for probe in entry.get('probes', []):
                probe.setVisible(False)
            entry['bubble'].setVisible(False)
            entry['leader'].setVisible(False)

    def refresh_component(self, component_id: 'str') -> 'None':
        if self.project is None:
            return
        comp = self.project.find_by_id(component_id)
        entry = self._items.get(component_id)
        if comp is None or entry is None:
            return
        box = entry['box']
        bubble = entry['bubble']
        box.setRect(QRectF(*comp.bbox.as_list()))
        box.set_status_color(comp.status_color)
        box.setToolTip(f'{comp.refdes} · {comp.status_label}\n{comp.category}  {comp.primary_value}\n单击选中，双击编辑')
        bubble.set_component(comp)
        if comp.id == self._selected_id:
            box.set_selected(True)
            bubble.set_selected(True)
        self.refresh_geometry()

    def refresh_all_content(self) -> 'None':
        if self.project is None:
            return
        for comp in self.project.components:
            entry = self._items.get(comp.id)
            if entry is not None:
                entry['box'].setToolTip(f'{comp.refdes} · {comp.status_label}\n{comp.category}  {comp.primary_value}\n单击选中，双击编辑')
                entry['bubble'].set_component(comp)
        self.refresh_geometry()

    def bubble_screen_rect(self, component_id: 'str') -> 'QRect':
        entry = self._items.get(component_id)
        if entry is None or not entry['bubble'].isVisible():
            return QRect()
        bubble = entry['bubble']
        width, height = bubble.size_for(bubble.expanded)
        top_left = self.view.mapFromScene(bubble.pos())
        return QRect(top_left, QPoint(top_left.x() + width, top_left.y() + height))

    def selected_box_screen_rect(self) -> 'QRect':
        if not self._selected_id or self.project is None or self.matrix is None:
            return QRect()
        comp = self.project.find_by_id(self._selected_id)
        if comp is None:
            return QRect()
        projected = transform_bbox(self.matrix, comp.bbox)
        tl = self.view.mapFromScene(QPointF(projected.x, projected.y))
        br = self.view.mapFromScene(QPointF(projected.x2, projected.y2))
        return QRect(tl, br).normalized()


# WARNING: Decompyle incomplete

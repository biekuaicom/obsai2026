'''工具栏模式切换：AR模式 / 标注核对 / 保存工程，选中态用滑动高亮表示。'''

from __future__ import annotations
from PyQt6.QtCore import (QEasingCurve, QPropertyAnimation, QRect, QTimer, Qt)
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (QFrame, QHBoxLayout, QToolButton, QWidget)
from .theme import ACCENT, BORDER
_BUTTON_STYLE = '\nQToolButton {\n    background: transparent;\n    border: none;\n    border-radius: 6px;\n    padding: 5px 12px;\n    color: #9FB1C3;\n    font-weight: 600;\n}\nQToolButton:hover { color: #E8F0F7; }\nQToolButton[active="true"] { color: #04110D; }\nQToolButton:disabled { color: #47576A; }\n'

class ModeSwitch(QWidget):
    '''分段按钮：高亮块随当前模式滑动；点“保存工程”时高亮滑过去闪一下再回到当前模式。'''

    DURATION_MS = 220
    FLASH_MS = 650
    def __init__(self, ar_action: 'QAction', review_action: 'QAction', save_action: 'QAction', parent=None) -> 'None':
        super().__init__(parent)
        self.setObjectName('ModeSwitch')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(f'QWidget#ModeSwitch {{ background: #0A111B; border: 1px solid {BORDER}; border-radius: 8px; }}' + _BUTTON_STYLE)
        self._highlight = QFrame(self)
        self._highlight.setObjectName('ModeHighlight')
        self._highlight.setStyleSheet(f'QFrame#ModeHighlight {{ background: {ACCENT}; border-radius: 6px; }}')
        self._highlight.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._highlight.lower()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(2)
        self.buttons = {}
        for key, action in ('ar', ar_action), ('review', review_action), ('save', save_action):
            button = QToolButton(self)
            button.setDefaultAction(action)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            layout.addWidget(button)
            self.buttons[key] = button
        self._mode = 'review'
        self._shown = 'review'
        self._animation = QPropertyAnimation(self._highlight, b'geometry', self)
        self._animation.setDuration(self.DURATION_MS)
        self._animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect((lambda: self._move_to(self._mode, animate=True)))
        self._apply_active('review')

    @property
    def mode(self) -> 'str':
        return self._mode

    def set_mode(self, mode: 'str', *, animate: 'bool'=True) -> 'None':
        '''切换选中的模式（"ar" / "review"）。'''

        self._mode = 'ar' if mode == 'ar' else 'review'
        if not self._flash_timer.isActive():
            self._move_to(self._mode, animate=animate)

    def flash_save(self) -> 'None':
        '''保存成功：高亮滑到“保存工程”，片刻后回到当前模式。'''

        self._move_to('save', animate=True)
        self._flash_timer.start(self.FLASH_MS)

    def _target_rect(self, key: 'str') -> 'QRect':
        return self.buttons[key].geometry()

    def _move_to(self, key: 'str', *, animate: 'bool') -> 'None':
        self._apply_active(key)
        target = self._target_rect(key)
        self._animation.stop()
        if not animate or not self.isVisible() or self._highlight.geometry().isEmpty():
            self._highlight.setGeometry(target)
            return
        self._animation.setStartValue(self._highlight.geometry())
        self._animation.setEndValue(target)
        self._animation.start()

    def _apply_active(self, key: 'str') -> 'None':
        self._shown = key
        for name, button in self.buttons.items():
            active = 'true' if name == key else 'false'
            if button.property('active') != active:
                button.setProperty('active', active)
                button.style().unpolish(button)
                button.style().polish(button)

    def resizeEvent(self, event) -> 'None':
        super().resizeEvent(event)
        if self._animation.state() != QPropertyAnimation.State.Running:
            self._highlight.setGeometry(self._target_rect(self._shown))

    def showEvent(self, event) -> 'None':
        super().showEvent(event)
        QTimer.singleShot(0, (lambda: self._highlight.setGeometry(self._target_rect(self._shown))))



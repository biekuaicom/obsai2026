'''实时采集线程：采集 -> 降采样 -> 跟踪 -> 发回 UI。'''

from __future__ import annotations
import time
import traceback
from collections import deque
import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from pcb_ar.core.tracker import GlobalLocalTracker, TrackResult
from pcb_ar.core.video import FrameData, VideoSource

class LiveWorker(QThread):
    frame_ready = pyqtSignal(object, object)
    fatal_error = pyqtSignal(str)
    tracker_error = pyqtSignal(str)
    fps_updated = pyqtSignal(float)
    def __init__(self, source: 'VideoSource', tracker: 'GlobalLocalTracker | None'=None, max_width: 'int'=1600, parent=None) -> 'None':
        super().__init__(parent)
        self.source = source
        self.tracker = tracker
        self.max_width = max(640, int(max_width))
        self._running = True
        self._paused = False
        self._paused_source = False
        self._frame_times = deque(maxlen=20)
        self._last_frame = None
        self._backpressure = False
        self._ui_pending = False
        self._ui_pending_since = 0.0
        self._tracking_enabled = True
        self.dropped_frames = 0

    @property
    def source_description(self) -> 'str':
        try:
            return self.source.description
        except Exception:
            return '视频源'

    def is_paused(self) -> 'bool':
        return self._paused

    def set_paused(self, paused: 'bool') -> 'None':
        self._paused = bool(paused)

    def set_backpressure(self, enabled: 'bool') -> 'None':
        self._backpressure = bool(enabled)
        self._ui_pending = False

    def frame_consumed(self) -> 'None':
        self._ui_pending = False

    def set_tracking_enabled(self, enabled: 'bool') -> 'None':
        '''临时关闭定位（例如扫描建图对话框打开时），采集线程只负责送画面。'''

        self._tracking_enabled = bool(enabled)

    def stop(self) -> 'None':
        self._running = False
        self.requestInterruption()

    def run(self) -> 'None':
        failures = 0
        try:
            while self._running:
                while not self.isInterruptionRequested():
                    if self._paused:
                        if not self._paused_source and hasattr(self.source, 'pause'):
                            pass
            try:
                self.source.pause()
                self._paused_source = True
            except Exception:
                pass
            else:
                self.msleep(40)
                if self._paused_source and hasattr(self.source, 'resume'):
                    pass
        except Exception as exc:
            self.fatal_error.emit(f'采集线程异常：{exc}\n{traceback.format_exc(limit=3)}')
        try:
            self.source.release()
        except Exception:
            return


def _as_h(matrix: 'np.ndarray') -> 'np.ndarray':
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape == (2, 3):
        h = np.eye(3, dtype=np.float64)
        h[:2, :] = m
        return h
    return m


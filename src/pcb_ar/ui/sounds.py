'''操作提示音：内置默认音效（首次使用时合成 WAV），每个事件都可换成自己的音频文件。

播放用 Qt Multimedia（Qt 6 自带 FFmpeg 后端）：WAV、MP3、OGG、FLAC、M4A/AAC、WMA、OPUS 等主流格式都能播。
Qt Multimedia 不可用时退回 Windows 自带的 winsound（只支持 WAV）；再不行就静默，不影响任何功能。
'''

from __future__ import annotations
import logging
import math
import wave
from pathlib import Path
from typing import Callable
import numpy as np
from pcb_ar.paths import app_data_dir
logger = logging.getLogger(__name__)
SOUND_EVENTS: 'dict[str, str]' = {'angle_ok': '角度摆正（指示变绿）', 'angle_warn': '角度偏差（指示变黄）', 'angle_bad': '角度过大（指示变红）', 'capture_ok': '区域拍照成功', 'undo_ok': '撤销上张成功', 'build_start': '地图拼接开始', 'build_done': '地图拼接完成', 'restart': '重新开始', 'probe_hit': '表笔压住元件（AR模式）'}
AUDIO_SUFFIXES = ('.wav', '.mp3', '.ogg', '.oga', '.flac', '.m4a', '.aac', '.wma', '.opus', '.aiff', '.aif')
AUDIO_FILTER = '音频文件 (' + ' '.join((f'*{s}' for s in AUDIO_SUFFIXES)) + ');;所有文件 (*)'
_RATE = 44100
_DEFAULT_TONES: 'dict[str, list[tuple[tuple[float, ...], float]]]' = {'angle_ok': [((880.0,), 0.07), ((1318.5,), 0.12)], 'angle_warn': [((659.3,), 0.14)], 'angle_bad': [((330.0,), 0.09), ((), 0.04), ((330.0,), 0.12)], 'capture_ok': [((2000.0, 3000.0), 0.025), ((), 0.03), ((1046.5, 1568.0), 0.16)], 'undo_ok': [((784.0,), 0.08), ((523.3,), 0.13)], 'build_start': [((523.3,), 0.08), ((659.3,), 0.08), ((784.0,), 0.13)], 'build_done': [((523.3,), 0.09), ((659.3,), 0.09), ((784.0,), 0.09), ((1046.5, 1318.5, 1568.0), 0.32)], 'restart': [((523.3,), 0.06), ((), 0.04), ((523.3,), 0.06), ((784.0,), 0.1)], 'probe_hit': [((1760.0,), 0.09)]}

def default_sound_dir() -> 'Path':
    path = app_data_dir() / 'sounds'
    path.mkdir(parents=True, exist_ok=True)
    return path

def _synth(segments: 'list[tuple[tuple[float, ...], float]]') -> 'np.ndarray':
    parts = []
    for freqs, dur in segments:
        n = max(1, int(_RATE * dur))
        if not freqs:
            parts.append(np.zeros(n))
            continue
        t = np.arange(n) / _RATE
        wave_ = sum((np.sin(2 * math.pi * f * t) + 0.25 * np.sin(4 * math.pi * f * t) for f in freqs)) / len(freqs)
        attack = min(n, int(0.006 * _RATE))
        env = np.exp(-3.2 * t / max(dur, 0.001))
        env[:attack] = env[:attack] * np.linspace(0.0, 1.0, attack, endpoint=False)
        parts.append(wave_ * env)
    signal = np.concatenate(parts)
    signal = np.concatenate([signal, np.zeros(int(0.02 * _RATE))])
    return (np.clip(signal * 0.45, -1.0, 1.0) * 32767).astype(np.int16)

def default_sound_path(key: 'str') -> 'Path':
    '''内置默认音效文件（不存在时现场合成）。'''

    path = default_sound_dir() / f'default_{key}.wav'
    if not path.is_file():
        samples = _synth(_DEFAULT_TONES.get(key, [((880.0,), 0.1)]))
        tmp = path.with_suffix('.tmp')
        with wave.open(str(tmp), 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(_RATE)
            w.writeframes(samples.tobytes())
        tmp.replace(path)
    return path

def is_supported_audio(path: 'str | Path') -> 'bool':
    return Path(path).suffix.lower() in AUDIO_SUFFIXES

class SoundBoard:
    '''按事件播放提示音。设置保存在 AppConfig：sound_enabled / sound_volume / sound_files。'''

    def __init__(self, config, save: 'Callable[[], None] | None'=None) -> 'None':
        self.config = config
        self._save = save
        self._players = {}
        self._qt_ok = None

    @property
    def enabled(self) -> 'bool':
        return bool(getattr(self.config, 'sound_enabled', True))

    @property
    def volume(self) -> 'int':
        return int(max(0, min(100, getattr(self.config, 'sound_volume', 80))))

    def custom_file(self, key: 'str') -> 'str':
        files = getattr(self.config, 'sound_files', None) or {}
        return str(files.get(key, '') or '')

    def path_for(self, key: 'str') -> 'Path':
        custom = self.custom_file(key)
        if custom and Path(custom).is_file():
            return Path(custom)
        return default_sound_path(key)

    def apply_settings(self, enabled: 'bool', volume: 'int', files: 'dict[str, str]') -> 'None':
        self.config.sound_enabled = bool(enabled)
        self.config.sound_volume = int(max(0, min(100, volume)))
        self.config.sound_files = {k: v for k, v in files.items() if k in SOUND_EVENTS if v}
        self._players.clear()
        if self._save is not None:
            self._save()

    def play(self, key: 'str', *, force: 'bool'=False) -> 'None':
        if not force and not self.enabled:
            return
        try:
            path = self.path_for(key)
        except OSError:
            logger.exception('默认音效生成失败')
        else:
            self.play_file(path, key=key)

    def play_file(self, path: 'str | Path', *, key: 'str'='') -> 'None':
        path = Path(path)
        if not path.is_file():
            return
        if self._play_qt(path, key or str(path)):
            return
        if path.suffix.lower() == '.wav':
            try:
                import winsound
                winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
                return
            except Exception:
                pass

    def _play_qt(self, path: 'Path', slot: 'str') -> 'bool':
        if self._qt_ok is False:
            return False
        try:
            from PyQt6.QtCore import QUrl
            from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
        except Exception:
            self._qt_ok = False
            return False
        self._qt_ok = True
        try:
            entry = self._players.get(slot)
            if entry is None or entry[2] != str(path):
                player = QMediaPlayer()
                output = QAudioOutput()
                player.setAudioOutput(output)
                player.setSource(QUrl.fromLocalFile(str(path)))
                entry = player, output, str(path)
                self._players[slot] = entry
            player, output, _ = entry
            output.setVolume(self.volume / 100.0)
            player.stop()
            player.setPosition(0)
            player.play()
        except Exception:
            logger.exception('播放音效失败：%s', path)
            return False
        return True


def edit_sound_settings(board: 'SoundBoard', parent=None) -> 'bool':
    '''音效设置窗口：总开关、音量、每个事件的音频文件（浏览/试听/恢复默认）。'''

    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSlider, QVBoxLayout)
    dialog = QDialog(parent)
    dialog.setWindowTitle('音效设置')
    dialog.setMinimumWidth(640)
    root = QVBoxLayout(dialog)
    enabled = QCheckBox('启用操作提示音')
    enabled.setChecked(board.enabled)
    root.addWidget(enabled)
    vol_row = QHBoxLayout()
    vol_row.addWidget(QLabel('音量'))
    volume = QSlider(Qt.Orientation.Horizontal)
    volume.setRange(0, 100)
    volume.setValue(board.volume)
    vol_text = QLabel(f'{board.volume}%')
    volume.valueChanged.connect((lambda v: vol_text.setText(f'{v}%')))
    vol_row.addWidget(volume, 1)
    vol_row.addWidget(vol_text)
    root.addLayout(vol_row)
    hint = QLabel('每个事件可以换成自己喜欢的音效，支持 WAV、MP3、OGG、FLAC、M4A/AAC、WMA、OPUS 等；留空 = 内置默认音效。')
    hint.setWordWrap(True)
    hint.setObjectName('Muted')
    root.addWidget(hint)
    grid = QGridLayout()
    grid.setHorizontalSpacing(6)
    edits = {}
    def _preview(key: 'str') -> 'None':
        text = edits[key].text().strip()
        old = board.config.sound_volume
        board.config.sound_volume = volume.value()
        try:
            if text and Path(text).is_file():
                board.play_file(text, key=f'preview:{key}')
            else:
                board.play_file(default_sound_path(key), key=f'preview:{key}')
        finally:
            board.config.sound_volume = old

    def _browse(key: 'str') -> 'None':
        start = edits[key].text().strip() or str(Path.home() / 'Music')
        path, _ = QFileDialog.getOpenFileName(dialog, f'选择音效：{SOUND_EVENTS[key]}', start, AUDIO_FILTER)
        if path:
            edits[key].setText(str(Path(path)))

    for row, (key, label) in enumerate(SOUND_EVENTS.items()):
        grid.addWidget(QLabel(label), row, 0)
        edit = QLineEdit(board.custom_file(key))
        edit.setPlaceholderText('默认音效')
        edits[key] = edit
        grid.addWidget(edit, row, 1)
        browse = QPushButton('浏览…')
        browse.clicked.connect((lambda _c=False, k=key: _browse(k)))
        grid.addWidget(browse, row, 2)
        listen = QPushButton('试听')
        listen.clicked.connect((lambda _c=False, k=key: _preview(k)))
        grid.addWidget(listen, row, 3)
        reset = QPushButton('默认')
        reset.setToolTip('恢复内置默认音效')
        reset.clicked.connect((lambda _c=False, e=edit: e.clear()))
        grid.addWidget(reset, row, 4)
        continue
    grid.setColumnStretch(1, 1)
    root.addLayout(grid)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    root.addWidget(buttons)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return False
    files = {}
    for key, edit in edits.items():
        text = edit.text().strip().strip('"')
        if text:
            files[key] = text
    board.apply_settings(enabled.isChecked(), volume.value(), files)
    return True


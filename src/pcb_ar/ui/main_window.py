'''主窗口：工程、实时画面、AR 标注、核对与扫描建图入口。'''

from __future__ import annotations
import json
import logging
import os
import shutil
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from PyQt6.QtCore import (QByteArray, QPointF, QRectF, QSize, Qt, QThread, QTimer, QUrl, pyqtSignal)
from PyQt6.QtGui import (QAction, QColor, QDesktopServices, QKeySequence, QPen)
from PyQt6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QDockWidget, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit, QToolBar, QVBoxLayout, QWidget)
from pcb_ar import APP_NAME_CN, __version__
from pcb_ar.config import AppConfig
from pcb_ar.core.bom import (BomError, apply_bom, export_bom, load_bom)
from pcb_ar.core.detector import detect_component_candidates
from pcb_ar.core.geo import (BBox, invert_affine, transform_bbox, transform_point)
from pcb_ar.core.imageio import read_image, write_image
from pcb_ar.core.models import (STATUS_ISSUE, STATUS_PENDING, STATUS_VERIFIED, Component, Project, new_component, refdes_prefix, renumber_by_category)
from pcb_ar.core.navigation import nearest_in_direction
from pcb_ar.core.probe_detector import ProbeDetector, ProbeHit
from pcb_ar.core.project import ProjectError, ProjectStore
from pcb_ar.core.sparse_localizer import HybridTracker, SparseLocalizer
from pcb_ar.core.sparse_map import SparseMap, SparseMapError
from pcb_ar.core.synthetic import create_demo_project
from pcb_ar.core.tracker import (GlobalLocalTracker, TrackerConfig, TrackResult, pose_corner_error)
from pcb_ar.core.video import (CameraSource, FrameData, SyntheticMicroscopeSource, VideoFileSource)
from pcb_ar.paths import (builtin_project_dir, default_project_dir, demo_dir, set_project_dir)
from pcb_ar.ui.grid_stitch_dialog import GridStitchDialog
from pcb_ar.ui.guided_capture_dialog import GuidedCaptureDialog
from pcb_ar.ui.inline_editor import InlineParamEditor
from pcb_ar.ui.live import LiveWorker
from pcb_ar.ui.mode_switch import ModeSwitch
from pcb_ar.ui.overlay import AnnotationOverlay
from pcb_ar.ui.qt_utils import fit_to_screen, natural_key
from pcb_ar.ui.scan_dialog import VideoScanDialog
from pcb_ar.ui.live_ai import LiveAiAssist, LiveAiLayer
from pcb_ar.ui.sidebar import SidebarPanel
from pcb_ar.ui.sounds import SoundBoard, edit_sound_settings
from pcb_ar.ui.view import CanvasView
logger = logging.getLogger(__name__)

def _boxes_overlap(a: 'BBox', b: 'BBox') -> 'bool':
    return min(a.x + a.w, b.x + b.w) > max(a.x, b.x) and min(a.y + a.h, b.y + b.h) > max(a.y, b.y)

class MainWindow(QMainWindow):
    probe_hit = pyqtSignal(str, str)
    _probe_done = pyqtSignal(object, int)
    def __init__(self, config: 'AppConfig | None'=None, *, config_path: 'Path | None'=None, demo_base: 'Path | None'=None, initial_project: 'Path | None'=None, auto_bootstrap: 'bool'=True, parent=None) -> 'None':
        super().__init__(parent)
        self.config = config or AppConfig.load()
        self.config_path = config_path
        set_project_dir(self.config.project_dir or None)
        self.sounds = SoundBoard(self.config, save=(lambda: self._save_config()))
        self.demo_base = Path(demo_base) if demo_base else demo_dir()
        self.initial_project = Path(initial_project) if initial_project else None
        self.store = None
        self.project = None
        self.global_image = None
        self.tracker = None
        self.sparse_map = None
        self.sparse_localizer = None
        self.worker = None
        self.source = None
        self.last_frame = None
        self.last_frame_timestamp = 0.0
        self.last_result = None
        self._static_matrix = None
        self._dirty = False
        self._syncing_selection = False
        self._syncing_draw = False
        self._inline_open = False
        self._inline_component_id = ''
        self._fps = 0.0
        self._last_error_message = ''
        self._current_source_kind = ''
        self._closing = False
        self._capture_dialog_open = False
        self._ai_thread = None
        self._ai_dialog = None
        self._ai_project = None
        self._ai_zombies = set()
        self._live_ai = None
        self._ai_region = None
        self._box_undo = []
        self._work_mode = False
        self._work_lost_since = 0.0
        self._work_prev_lock = False
        self.probe_detector = ProbeDetector()
        self.probe_target = None
        self._probe_last_t = 0.0
        self._probe_csv = None
        self._probe_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='probe')
        self._probe_busy = False
        self._probe_gen = 0
        self._probe_reset_req = False
        self._probe_hit_text = ''
        self._probe_seen_t = -1000000000.0
        self._build_ui()
        self._build_actions()
        self._build_menu()
        self._build_toolbar()
        self._connect_signals()
        self._restore_window_state()
        self._update_actions()
        self._refresh_ai_status()
        if auto_bootstrap and self.config.live_ai:
            self.action_live_ai.setChecked(self._start_live_ai(interactive=False))
        if auto_bootstrap:
            QTimer.singleShot(30, self._bootstrap)

    def _build_ui(self) -> 'None':
        self.setWindowTitle(APP_NAME_CN)
        self.setMinimumSize(720, 480)
        host = QWidget()
        host.setObjectName('CentralHost')
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.canvas = CanvasView()
        self.live_ai_layer = LiveAiLayer()
        self.canvas.scene().addItem(self.live_ai_layer)
        layout.addWidget(self.canvas, 1)
        self._probe_label = QLabel(self.canvas)
        self._probe_label.setStyleSheet('background: rgba(10, 17, 27, 215); color: #FFD166; border: 1px solid #FFD166;border-radius: 6px; padding: 6px; font-family: Consolas; font-size: 12px;')
        self._probe_label.move(12, 12)
        self._probe_label.hide()
        self.setCentralWidget(host)
        self.sidebar = SidebarPanel()
        self.sidebar_dock = QDockWidget('元件核对', self)
        self.sidebar_dock.setObjectName('SidebarDock')
        self.sidebar_dock.setWidget(self.sidebar)
        self.sidebar_dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea)
        self.sidebar_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetFloatable | QDockWidget.DockWidgetFeature.DockWidgetClosable)
        self.sidebar_dock.setMinimumWidth(260)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.sidebar_dock)
        self.resizeDocks([self.sidebar_dock], [390], Qt.Orientation.Horizontal)
        self.overlay = AnnotationOverlay(self.canvas.scene(), self.canvas, self)
        self.inline_editor = InlineParamEditor(self.canvas.viewport())
        self.inline_editor.hide()
        self.source_status = QLabel('● 未连接')
        self.source_status.setStyleSheet('color: #8294A8; padding-left: 4px;')
        self.track_status = QLabel('等待图像输入')
        self.track_status.setStyleSheet('color: #8294A8;')
        self.fps_status = QLabel('— FPS')
        self.fps_status.setStyleSheet('color: #8294A8; padding: 0 8px;')
        self.zoom_status = QLabel('—')
        self.zoom_status.setStyleSheet('color: #8294A8; padding: 0 8px;')
        self.count_status = QLabel('—')
        self.count_status.setStyleSheet('color: #B8C8D8; padding: 0 8px;')
        self.work_status = QLabel('AR模式')
        self.work_status.setStyleSheet('color: #0B1118; background: #2DD4A7; border-radius: 4px; padding: 1px 8px; font-weight: 700;')
        self.work_status.setToolTip('实时 AR 检验识别成果中（标注框锁定）；F6 退出')
        self.work_status.hide()
        self.statusBar().addWidget(self.source_status)
        self.statusBar().addWidget(self.track_status, 1)
        self.statusBar().addPermanentWidget(self.work_status)
        self.statusBar().addPermanentWidget(self.fps_status)
        self.statusBar().addPermanentWidget(self.zoom_status)
        self.statusBar().addPermanentWidget(self.count_status)
        self.ai_status = QLabel('AI —')
        self.ai_status.setStyleSheet('color: #8294A8; padding: 0 8px;')
        self.ai_status.setCursor(Qt.CursorShape.PointingHandCursor)
        self.ai_status.mousePressEvent = lambda _e: self.show_ai_status()
        self.statusBar().addPermanentWidget(self.ai_status)
        self.path_status = QLabel('')
        self.path_status.setStyleSheet('color: #61758B; padding: 0 8px;')
        self.path_status.setCursor(Qt.CursorShape.PointingHandCursor)
        self.path_status.setMaximumWidth(420)
        self.path_status.mousePressEvent = lambda _e: self.open_project_folder()
        self.statusBar().addPermanentWidget(self.path_status)

    def _action(self, text: 'str', slot=None, shortcut: 'str | QKeySequence | None'=None, *, checkable: 'bool'=False, tip: 'str'='') -> 'QAction':
        action = QAction(text, self)
        if shortcut:
            action.setShortcut(shortcut)
        action.setCheckable(checkable)
        if slot is not None:
            action.triggered.connect(slot)
        if tip:
            action.setStatusTip(tip)
            action.setToolTip(tip)
        return action

    def _build_actions(self) -> 'None':
        self.action_new = self._action('新建工程', self.new_project, QKeySequence.StandardKey.New, tip='从一张完整板图创建工程')
        self.action_open = self._action('打开工程', self.open_project_dialog, QKeySequence.StandardKey.Open, tip='打开 .pcbproj.json 工程')
        self.action_save = self._action('保存工程', self.save_project, QKeySequence.StandardKey.Save)
        self.action_save_as = self._action('另存为…', self.save_project_as, 'Ctrl+Shift+S')
        self.action_close_project = self._action('关闭工程', self.close_project, 'Ctrl+W', tip='关闭当前工程（正在进行的 AI 识别会先停止）；下次启动不再自动打开它')
        self.action_open_project_dir = self._action('打开工程所在文件夹', self.open_project_folder, tip='在资源管理器中打开当前工程文件所在的文件夹')
        self.action_settings = self._action('设置（工程保存位置）…', self.edit_settings, tip='设置新工程和拍照文件夹的默认保存位置、启动时是否打开上次的工程')
        self.action_sounds = self._action('音效设置…', (lambda _checked=False: edit_sound_settings(self.sounds, self)), tip='扫描建图时的提示音：开关、音量、换成自己喜欢的音频文件（WAV/MP3/OGG/FLAC/M4A 等）')
        self.action_live_ai = self._action('实时 AR 使用 AI 辅助', self._toggle_live_ai, tip='开：对当前显微镜画面做元件/丝印识别并叠加显示（虚线框）；关：只用关键帧地图定位（更快）')
        self.action_live_ai.setCheckable(True)
        self.action_live_ai.setIconText('实时AI')
        self.action_probe_detect = self._action('AR模式：表笔定位元件', self._toggle_probe_detect, tip='板子不动时，两支万用表笔同时压在某个元件框的左右两端（或上下两端）→ 这个框闪两下并提示音')
        self.action_probe_detect.setCheckable(True)
        self.action_probe_detect.setChecked(bool(self.config.probe_detect))
        self.action_import_bom = self._action('导入 BOM / CSV…', self.import_bom)
        self.action_export_board = self._action('导出整张板图…', self.export_board_image, tip='把当前工程的总览图导出为 PNG/JPEG')
        self.action_open_photos = self._action('打开拍照文件夹', self.open_photos_folder, tip='在资源管理器中打开工程 assets/photos')
        self.action_export_photos = self._action('导出拍照文件夹…', self.export_photos_folder, tip='复制工程 assets/photos 下的全部局部照片')
        self.action_export_bom = self._action('导出 BOM / CSV…', self.export_bom)
        self.action_exit = self._action('退出', self.close, 'Alt+F4')
        self.action_work_mode = self._action('AR模式', self._toggle_work_mode, 'F6', checkable=True, tip='检验识别成果：保存工程后用显微镜实时画面（或用本工程整板图模拟）显示实际 AR 叠加效果；期间标注框锁定不会被误改。点「标注核对」或再按 F6 退出')
        self.action_review_mode = self._action('标注核对', self.enter_review_mode, tip='拍照建图完成后的编辑界面：调整 / 新增黄色标注框，核对参数（会退出 AR模式）')
        self.action_demo = self._action('演示', self.start_demo, 'Ctrl+D', tip='启动合成显微镜演示，不需要硬件')
        self.action_camera = self._action('摄像头…', self.start_camera, 'Ctrl+K', tip='连接 USB/HDMI 采集摄像头')
        self.action_video = self._action('视频文件…', self.open_video_file, tip='使用录制好的显微镜视频')
        self.action_pause = self._action('暂停', self.toggle_pause, 'F5', checkable=True, tip='暂停/继续实时采集')
        self.action_grid_stitch = self._action('照片文件夹网格拼接…', self.open_grid_stitch, tip='把已拍好的局部照片按行列/重叠重新拼成完整图')
        self.action_guided_scan = self._action('拍照建图…', self.open_guided_capture, 'Ctrl+M', tip='稳定拍照 + 红色重叠校验 + 稀疏关键帧地图（默认）')
        self.action_scan = self._action('全图扫描（独立备用）…', self.open_scan_dialog, 'Ctrl+Shift+M', tip='生成独立全图工程；轻量工程的全图增强会自动使用低分辨率总览并周期校验')
        self.action_detect = self._action('自动检测候选', self.auto_detect, 'Ctrl+G')
        self.action_ai = self._action('AI 识别（元件 + 丝印文字）…', self.run_ai_recognition, 'Ctrl+Shift+G', tip='YOLOv11 ONNX 模型识别元件，RapidOCR 识别丝印文字；结果为待核对标注')
        self.action_ai_enabled = self._action('启用 AI 识别', self._toggle_ai_enabled, checkable=True, tip='AI 总开关：关掉后不做 AI/OCR 识别（拼接、标注、核对照常使用）')
        self.action_ai_enabled.setChecked(bool(self.config.ai_enabled))
        self.action_rerecognize = self._action('重新识别此框（OCR / AI）…', self.rerecognize_selected, 'Ctrl+R', tip='按选中框现在的位置和大小重新识别：OCR 读丝印文字，或 AI 判断类型（二选一）')
        self.action_rerecognize_ocr = self._action('OCR 重新识别此框', (lambda: self._rerecognize_selected_mode('ocr')))
        self.action_rerecognize_ai = self._action('AI 重新识别此框', (lambda: self._rerecognize_selected_mode('ai')))
        self.action_ai_model = self._action('切换 AI 元件模型…', self.choose_ai_model)
        self.action_ai_model_reset = self._action('使用默认模型（models\\pcb_yolo11.onnx）', self.reset_ai_model, tip='清除手动选择的模型，改用程序目录 models 下的默认模型')
        self.action_ai_status = self._action('AI 状态：检测中…', self.show_ai_status)
        self.action_ai_stop = self._action('停止 AI 识别', self.stop_ai_recognition, tip='中途停止正在进行的 AI 识别（不写入结果）')
        self.action_ai_stop.setEnabled(False)
        self.action_ai_short = self._action('AI 识别', self.run_ai_recognition, tip='YOLOv11 元件 + 丝印文字识别（可选）')
        self.action_export_short = self._action('导出整图', self.export_board_image, tip='把当前工程的总览图导出为 PNG/JPEG')
        self.action_draw = self._action('框选新增', self._toggle_draw_action, 'Ctrl+Shift+A', checkable=True)
        self.action_verify = self._action('标记已核对', self.verify_selected, 'Ctrl+Return')
        self.action_issue = self._action('标记异常', self.mark_issue_selected, 'Ctrl+Shift+I')
        self.action_delete = self._action('删除元件', self.delete_selected, 'Ctrl+Shift+Delete')
        self.action_edit = self._action('快速编辑 3 参数', self.edit_selected, 'Ctrl+E')
        self.action_next = self._action('下一待核对', self.next_pending, 'Ctrl+Shift+N')
        self.action_locate = self._action('定位位号…', self.focus_locate, 'Ctrl+F', tip='输入位号（如 R12）后回车，画面跳到该元件并选中它；也可搜参数/备注')
        self.action_renumber = self._action('按类别重新编号…', self.renumber_components, tip='把程序给的位号按类别重排：电阻 R1、R2…，电容 C1、C2…；人工改过的、读自丝印的和已核对的不变')
        self.action_lock_boxes = self._action('锁定标注框（防误拖动）', self._toggle_lock_boxes, 'Ctrl+L', checkable=True, tip='锁定后鼠标不能拖动/拉伸任何框（方向键仍可在相邻元件间切换）')
        self.action_undo_box = self._action('撤销框调整', self.undo_box_edit, 'Ctrl+Z', tip='撤销最近一次拖动/拉伸/方向键微调')
        self.action_undo_box.setEnabled(False)
        self.action_export_dataset = self._action('导出训练数据集（YOLO 格式）…', self.export_training_dataset, tip='把整板图按 1024 分块、已核对的元件框写成 YOLO 标注，用于微调自己的模型（见 docs/19）')
        self.action_fit = self._action('适应窗口', self.canvas.fit_to_window, 'Ctrl+0')
        self.action_100 = self._action('100%', self.canvas.zoom_100, 'Ctrl+1')
        self.action_zoom_in = self._action('放大', (lambda: self.canvas.zoom_by(1.2)), 'Ctrl+=')
        self.action_zoom_out = self._action('缩小', (lambda: self.canvas.zoom_by(0.8333333333333334)), 'Ctrl+-')
        self.action_labels = self._action('显示全部标签', self._toggle_labels, 'F3', checkable=True, tip='关（默认）：只显示选中元件的位号/参数气泡，不挡电路板；开：全部元件都显示')
        self.action_labels.setChecked(False)
        self.action_labels.setIconText('全部标签')
        self.action_expand_labels = self._action('全部展开参数', self._toggle_expand_labels, 'F4', checkable=True)
        self.action_overlay = self._action('显示覆盖层', self._toggle_overlay, 'F2', checkable=True)
        self.action_overlay.setChecked(True)
        self.action_project_info = self._action('工程信息 / 比例标定…', self.edit_project_info)
        self.action_shortcuts = self._action('快捷键与流程', self.show_shortcuts, 'F1')
        self.action_about = self._action('关于', self.show_about)

    def _build_menu(self) -> 'None':
        menu = self.menuBar()
        file_menu = menu.addMenu('文件')
        file_menu.addAction(self.action_new)
        file_menu.addAction(self.action_open)
        self.recent_menu = file_menu.addMenu('最近的工程')
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        file_menu.addAction(self.action_close_project)
        file_menu.addSeparator()
        file_menu.addAction(self.action_save)
        file_menu.addAction(self.action_save_as)
        file_menu.addAction(self.action_open_project_dir)
        file_menu.addAction(self.action_settings)
        file_menu.addAction(self.action_sounds)
        file_menu.addSeparator()
        file_menu.addAction(self.action_grid_stitch)
        file_menu.addAction(self.action_import_bom)
        file_menu.addAction(self.action_export_board)
        file_menu.addAction(self.action_open_photos)
        file_menu.addAction(self.action_export_photos)
        file_menu.addAction(self.action_export_bom)
        file_menu.addSeparator()
        file_menu.addAction(self.action_exit)
        input_menu = menu.addMenu('输入')
        input_menu.addAction(self.action_work_mode)
        input_menu.addAction(self.action_review_mode)
        input_menu.addAction(self.action_probe_detect)
        input_menu.addSeparator()
        input_menu.addAction(self.action_demo)
        input_menu.addAction(self.action_camera)
        input_menu.addAction(self.action_video)
        input_menu.addSeparator()
        input_menu.addAction(self.action_guided_scan)
        input_menu.addAction(self.action_scan)
        mark_menu = menu.addMenu('标注与核对')
        mark_menu.addAction(self.action_detect)
        mark_menu.addAction(self.action_draw)
        mark_menu.addSeparator()
        mark_menu.addAction(self.action_edit)
        mark_menu.addAction(self.action_verify)
        mark_menu.addAction(self.action_issue)
        mark_menu.addAction(self.action_delete)
        mark_menu.addSeparator()
        mark_menu.addAction(self.action_next)
        mark_menu.addAction(self.action_locate)
        mark_menu.addAction(self.action_renumber)
        mark_menu.addSeparator()
        mark_menu.addAction(self.action_lock_boxes)
        mark_menu.addAction(self.action_undo_box)
        ai_menu = menu.addMenu('AI')
        ai_menu.addAction(self.action_ai_status)
        ai_menu.addAction(self.action_ai_enabled)
        ai_menu.addSeparator()
        ai_menu.addAction(self.action_ai)
        ai_menu.addAction(self.action_rerecognize)
        ai_menu.addAction(self.action_ai_stop)
        ai_menu.addSeparator()
        ai_menu.addAction(self.action_live_ai)
        ai_menu.addSeparator()
        ai_menu.addAction(self.action_ai_model)
        ai_menu.addAction(self.action_ai_model_reset)
        ai_menu.addSeparator()
        ai_menu.addAction(self.action_export_dataset)
        self.ai_menu = ai_menu
        view_menu = menu.addMenu('视图')
        view_menu.addAction(self.action_fit)
        view_menu.addAction(self.action_100)
        view_menu.addAction(self.action_zoom_in)
        view_menu.addAction(self.action_zoom_out)
        view_menu.addSeparator()
        view_menu.addAction(self.action_overlay)
        view_menu.addAction(self.action_labels)
        view_menu.addAction(self.action_expand_labels)
        view_menu.addSeparator()
        view_menu.addAction(self.sidebar_dock.toggleViewAction())
        project_menu = menu.addMenu('工程')
        project_menu.addAction(self.action_project_info)
        help_menu = menu.addMenu('帮助')
        help_menu.addAction(self.action_shortcuts)
        help_menu.addAction(self.action_about)

    def _build_toolbar(self) -> 'None':
        toolbar = QToolBar('主工具栏', self)
        toolbar.setObjectName('MainToolBar')
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        toolbar.setIconSize(QSize(18, 18))
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)
        self.mode_switch = ModeSwitch(self.action_work_mode, self.action_review_mode, self.action_save, toolbar)
        self.mode_switch_action = toolbar.addWidget(self.mode_switch)
        self.action_work_mode.toggled.connect((lambda checked: self.mode_switch.set_mode('ar' if checked else 'review')))
        toolbar.addSeparator()
        self.action_guided_scan.setIconText('拍照建图')
        toolbar.addAction(self.action_guided_scan)
        toolbar.addSeparator()
        toolbar.addAction(self.action_draw)
        toolbar.addAction(self.action_verify)
        toolbar.addSeparator()
        toolbar.addAction(self.action_export_short)
        toolbar.addSeparator()
        toolbar.addAction(self.action_fit)
        toolbar.addAction(self.action_labels)
        self.toolbar = toolbar

    def _connect_signals(self) -> 'None':
        self._probe_done.connect(self._on_probe_done)
        self.canvas.empty_clicked.connect(self._clear_selection)
        self.canvas.view_changed.connect(self._on_view_changed)
        self.canvas.box_drawn.connect(self._on_box_drawn)
        self.canvas.draw_mode_changed.connect(self._on_draw_mode_changed)
        self.canvas.region_drawn.connect(self._on_region_drawn)
        self.canvas.context_requested.connect(self._on_canvas_context)
        self.canvas.nav_key.connect(self._on_nav_key)
        self.canvas.escape_pressed.connect(self.overlay.cancel_drag)
        self.overlay.geometry_edited.connect(self._on_geometry_edited)
        self.sidebar.locate_requested.connect(self.locate_component)
        self.overlay.selection_changed.connect(self._on_overlay_selection)
        self.overlay.edit_requested.connect(self.open_inline_editor)
        self.sidebar.selection_requested.connect(self._on_sidebar_selection)
        self.sidebar.component_applied.connect(self._on_component_applied)
        self.sidebar.verify_requested.connect((lambda cid: self._set_status(cid, STATUS_VERIFIED)))
        self.sidebar.issue_requested.connect((lambda cid: self._set_status(cid, STATUS_ISSUE)))
        self.sidebar.delete_requested.connect(self.delete_component)
        self.sidebar.next_pending_requested.connect(self.next_pending)
        self.inline_editor.saved.connect(self._on_inline_saved)
        self.inline_editor.refdes_checker = self._refdes_problem
        self.inline_editor.code_suggester = lambda category, cid, current: self.project.code_for_category(category, cid, current) if self.project is not None else ''
        self.sidebar.rerecognize_requested.connect(self.rerecognize_component)
        self.inline_editor.dismissed.connect(self._on_inline_dismissed)

    def _bootstrap(self) -> 'None':
        if self.initial_project is not None:
            self._open_path(self.initial_project, autoplay=True)
            return
        skip = bool(QApplication.queryKeyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)
        if self.config.last_project and self.config.reopen_last_project and not skip:
            path = Path(self.config.last_project)
            if path.exists():
                if self._open_path(path, autoplay=True):
                    return
        self.load_demo(auto_start=True)

    def load_demo(self, auto_start: 'bool'=True) -> 'bool':
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.statusBar().showMessage('正在生成/载入演示工程…')
            QApplication.processEvents()
            store = create_demo_project(self.demo_base)
        except Exception as exc:
            logger.exception('载入演示失败')
            QMessageBox.critical(self, '演示工程失败', f'无法创建演示工程：\n{exc}')
            QApplication.restoreOverrideCursor()
            return False
        finally:
            QApplication.restoreOverrideCursor()
        return self._open_store(store, autoplay=auto_start, start_demo_source=auto_start)

    def _open_path(self, path: 'Path', autoplay: 'bool'=False) -> 'bool':
        try:
            store = ProjectStore.load(path)
        except ProjectError as exc:
            QMessageBox.warning(self, '打开工程失败', str(exc))
            return False
        is_demo = store.project.demo
        return self._open_store(store, autoplay=autoplay and is_demo, start_demo_source=autoplay and is_demo)

    def _open_store(self, store: 'ProjectStore', *, autoplay: 'bool'=False, start_demo_source: 'bool'=False) -> 'bool':
        try:
            image = store.load_image()
        except Exception as exc:
            QMessageBox.warning(self, '全局图读取失败', str(exc))
            return False
        self._abort_ai(wait_ms=0)
        self.stop_live(clear=True)
        self.store = store
        self.project = store.project
        self.global_image = image
        self.tracker = None
        self.sparse_map = None
        self.sparse_localizer = None
        sparse_path = store.sparse_map_path
        if sparse_path is not None:
            try:
                self.sparse_map = SparseMap.load(sparse_path)
                image_h, image_w = image.shape[:2]
                if (self.sparse_map.board_width, self.sparse_map.board_height) != (image_w, image_h):
                    raise SparseMapError(f'稀疏地图板尺寸与总览图不一致：稀疏 {self.sparse_map.board_width}×{self.sparse_map.board_height}，总览 {image_w}×{image_h}')
                self.project.map_mode = 'hybrid'
            except SparseMapError as exc:
                logger.exception('稀疏地图加载失败')
                self.sparse_map = None
                self.project.map_mode = 'full'
                QMessageBox.warning(self, '稀疏地图加载失败', f'工程仍可打开，但将回退到全图跟踪：\n{exc}')
        self.last_frame = None
        self.last_result = None
        self._dirty = False
        self._static_matrix = None
        self._inline_component_id = ''
        self.inline_editor.dismiss()
        self.overlay.set_project(self.project)
        self.sidebar.set_project(self.project)
        self._show_static_preview()
        self._update_title()
        self._update_counts()
        self._update_actions()
        self._remember_project(store.path)
        self.statusBar().showMessage(f'工程已载入：{store.project.name} · {self.project.count} 个元件', 5000)
        if start_demo_source:
            QTimer.singleShot(50, self.start_demo)
        return True

    def _show_static_preview(self) -> 'None':
        if self.global_image is None:
            self.canvas.clear_frame()
            return
        h, w = self.global_image.shape[:2]
        scale = min(1.0, 2200.0 / max(w, 1))
        if scale < 1.0:
            preview = cv2.resize(self.global_image, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        else:
            preview = self.global_image
        matrix = np.array([[scale, 0, 0], [0, scale, 0]], dtype=np.float32)
        self._static_matrix = matrix
        self.canvas.set_frame(preview)
        self.overlay.update_pose(matrix, 'static')
        self.canvas.fit_to_window()
        self._set_source_status('静态全局图', '#4DA8FF')
        self._set_track_status('等待实时画面 · 可先核对静态标注', '#8294A8')
        self.last_frame = None
        self.last_frame_timestamp = 0.0
        self._current_source_kind = 'static'

    def _push_anchor_boxes(self) -> 'None':
        '''元件框交给稀疏定位器，实时画面里和黑色本体四边形绑定。'''

        localizer = getattr(self, 'sparse_localizer', None)
        if localizer is None or self.project is None:
            return
        comps = self.project.components
        localizer.set_anchor_boxes([c.id for c in comps], [[c.bbox.x, c.bbox.y, c.bbox.w, c.bbox.h] for c in comps])

    def _ensure_tracker(self) -> 'bool':
        if self.global_image is None:
            return False
        if self.tracker is not None:
            self._push_anchor_boxes()
            return True
        try:
            cfg = TrackerConfig(global_match_width=self.config.global_match_width, global_features=self.config.tracker_global_features, live_features=self.config.tracker_live_features, ratio=self.config.tracker_ratio, min_matches=self.config.tracker_min_matches, min_inliers=self.config.tracker_min_inliers, ransac_px=self.config.tracker_ransac_px, smoothing=self.config.tracker_smoothing, max_lost_frames=self.config.tracker_max_lost_frames)
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            sparse_localizer = None
            if self.sparse_map is not None and self.project is not None and self.project.map_mode != 'full':
                pass
            try:
                sparse_localizer = SparseLocalizer(self.sparse_map)
                self.sparse_localizer = sparse_localizer
                self._push_anchor_boxes()
            except Exception:
                logger.exception('稀疏定位器初始化失败，将使用全图')
                self.sparse_localizer = None
            else:
                full_tracker = None
                need_full = sparse_localizer is None or self.project is not None and self.project.map_mode in ('hybrid', 'full')
                if need_full:
                    pass
        except Exception as exc:
            logger.exception('初始化跟踪器失败')
            QMessageBox.warning(self, '跟踪器初始化失败', str(exc))
            self.tracker = None
            self.sparse_localizer = None
            try:
                pass
            finally:
                QApplication.restoreOverrideCursor()
            return False
        if sparse_localizer is not None and full_tracker is not None:
            self.tracker = HybridTracker(sparse_localizer, full_tracker, full_interval=10, consensus_px=24.0)
            logger.info('使用稀疏定位 + 全图增强跟踪')
        elif sparse_localizer is not None:
            self.tracker = sparse_localizer
            logger.info('使用纯稀疏关键帧定位')
        elif full_tracker is not None:
            self.tracker = full_tracker
            logger.info('使用全图跟踪')
        else:
            raise RuntimeError('无法建立任何跟踪器')
        QApplication.restoreOverrideCursor()
        return True

    def _start_worker(self, source, kind: 'str') -> 'bool':
        self.stop_live(clear=False)
        tracker = None
        if self.project is not None and self.global_image is not None:
            if not self._ensure_tracker():
                tracker = None
            else:
                tracker = self.tracker
        self.source = source
        worker = LiveWorker(source, tracker=tracker, max_width=self.config.max_display_width, parent=self)
        worker.frame_ready.connect((lambda d, r, w=worker: self._on_frame_signal(w, d, r)))
        worker.set_backpressure(True)
        worker.fatal_error.connect(self._on_live_error)
        worker.tracker_error.connect(self._on_tracker_error)
        worker.fps_updated.connect(self._on_fps)
        worker.finished.connect((lambda w=worker: self._on_worker_finished(w)))
        self.worker = worker
        self._current_source_kind = kind
        worker.start()
        self.action_pause.setEnabled(True)
        self.action_pause.setChecked(False)
        self.action_pause.setText('暂停')
        self._update_actions()
        self._set_source_status(f'● {worker.source_description}', '#2DD4A7')
        self._set_track_status('正在初始化跟踪…' if tracker is not None else '实时画面（未载入工程，无标注）', '#F5A524')
        self.statusBar().showMessage('实时输入已启动', 2500)
        return True

    def start_demo(self) -> 'None':
        if self.project is None or self.global_image is None:
            if not self.load_demo(auto_start=False):
                return
        try:
            source = SyntheticMicroscopeSource(self.global_image, size=(1600, 1000), fps=20.0, seed=11)
        except Exception as exc:
            QMessageBox.warning(self, '演示启动失败', str(exc))
        self._start_worker(source, 'demo')
        self._set_source_status('● 模拟显微镜演示', '#2DD4A7')
        self.statusBar().showMessage('演示模式：画面模拟显微镜平移/旋转，标注应同步吸附在元件上。', 6000)

    def _toggle_work_mode(self, checked: 'bool') -> 'None':
        if checked:
            if not self._enter_work_mode():
                self.action_work_mode.setChecked(False)
                return
            return
        self._exit_work_mode()

    def enter_review_mode(self) -> 'None':
        '''标注核对：拍照建图完成后的编辑界面（可调整 / 新增黄色框）；在 AR模式里点它就退出 AR模式。'''

        if self._work_mode:
            self._exit_work_mode()
            return
        self.action_work_mode.setChecked(False)
        self.mode_switch.set_mode('review')
        self.statusBar().showMessage('标注核对：拖动 / 拉伸框，框选新增（Ctrl+Shift+A），点击框核对参数。', 4000)

    def _enter_work_mode(self, source: 'str'='') -> 'bool':
        '''检验识别成果：（保存后）用实时画面显示实际的 AR 叠加效果，期间框锁定、不能新增。'''

        if self.project is None or self.global_image is None:
            QMessageBox.information(self, 'AR模式', '请先打开（或新建）一个工程：文件 → 打开工程（Ctrl+O）。')
            return False
        if self._dirty:
            box = QMessageBox(self)
            box.setWindowTitle('AR模式')
            box.setIcon(QMessageBox.Icon.Question)
            box.setText('工程有未保存的修改（识别结果 / 核对）。先保存再进入 AR模式吗？')
            save_button = box.addButton('保存并进入', QMessageBox.ButtonRole.AcceptRole)
            box.addButton('不保存，直接进入', QMessageBox.ButtonRole.DestructiveRole)
            cancel_button = box.addButton(QMessageBox.StandardButton.Cancel)
            box.setDefaultButton(save_button)
            box.exec()
            if box.clickedButton() is cancel_button:
                return False
            if box.clickedButton() is save_button and not self.save_project():
                return False
        ai_text, ai_possible = self._work_ai_status()
        want_ai = self._live_ai is not None
        running = self.worker is not None and self.worker.isRunning()
        running_kind = self._current_source_kind if running else ''
        if not source:
            from PyQt6.QtWidgets import QCheckBox
            box = QMessageBox(self)
            box.setWindowTitle('AR模式 · 选择画面来源')
            box.setIcon(QMessageBox.Icon.Question)
            box.setText(f'用哪种画面检验 AR 效果？\n· 显微镜摄像头：实际工作画面，标注应吸附在元件上\n· 模拟显微镜：用本工程整板图模拟平移/旋转，不需要硬件\n· 视频文件：用录好的显微镜视频\n\n定位只靠扫描建图时保存的关键帧（纹理特征 + 板面基元码 + 黑色元件四边形），不需要 AI 模型；所有已标注的框（黄 = 待核对，绿 = 已核对）都会显示。\n{ai_text}')
            buttons = {}
            if running_kind in ('camera', 'video', 'demo'):
                names = {'camera': '摄像头', 'video': '视频', 'demo': '模拟画面'}
                buttons['current'] = box.addButton(f'继续用当前{names[running_kind]}', QMessageBox.ButtonRole.AcceptRole)
            buttons['camera'] = box.addButton('显微镜摄像头', QMessageBox.ButtonRole.AcceptRole)
            buttons['simulate'] = box.addButton('模拟显微镜', QMessageBox.ButtonRole.AcceptRole)
            buttons['video'] = box.addButton('视频文件…', QMessageBox.ButtonRole.AcceptRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.setDefaultButton(buttons.get('current') or buttons.get(self.config.work_source, buttons['camera']))
            ai_box = QCheckBox('同时开启实时 AI 识别（只作画面提示，不写入工程）')
            ai_box.setEnabled(ai_possible)
            ai_box.setChecked(ai_possible and (want_ai or bool(self.config.live_ai)))
            box.setCheckBox(ai_box)
            box.exec()
            source = next((key for key, button in buttons.items() if button is box.clickedButton()), '')
            if not source:
                return False
            want_ai = ai_box.isChecked()
        self.inline_editor.dismiss()
        self._inline_open = False
        if self.action_draw.isChecked():
            self.action_draw.setChecked(False)
            self._toggle_draw_action(False)
        if self.tracker is not None and hasattr(self.tracker, 'reset'):
            self.tracker.reset()
        if source == 'current' and not running:
            source = {'camera': 'camera', 'video': 'video'}.get(running_kind, 'simulate')
        if source == 'current':
            if self.worker is not None and self.worker.tracker is None and self._ensure_tracker():
                self.worker.tracker = self.tracker
            self._set_track_status('AR模式：正在定位…', '#F5A524')
        elif source == 'camera':
            index, ok = QInputDialog.getInt(self, 'AR模式', '摄像头索引：', int(self.config.camera_index), 0, 16, 1)
            if not ok or not self._start_camera_index(index):
                return False
            self._save_config(work_source='camera', camera_index=index)
        elif source == 'simulate':
            self.start_demo()
            if self.worker is None:
                return False
            self._save_config(work_source='simulate')
        else:
            self.open_video_file()
            if self.worker is None:
                return False
            self._save_config(work_source='video')
        self._work_mode = True
        self.action_work_mode.setChecked(True)
        self._work_prev_lock = self.action_lock_boxes.isChecked()
        if not self._work_prev_lock:
            self.action_lock_boxes.setChecked(True)
            self._toggle_lock_boxes(True)
        self.action_draw.setEnabled(False)
        self.work_status.show()
        if want_ai and ai_possible:
            if self._start_live_ai(interactive=False):
                self.action_live_ai.setChecked(True)
        elif not want_ai and self._live_ai is not None:
            self._stop_live_ai()
            self.action_live_ai.setChecked(False)
        self._work_lost_since = 0.0
        self._reset_probe()
        self._update_actions()
        self.statusBar().showMessage('AR模式（只查看）：标注框随画面锁定显示，单击框查看参数，F3 显示全部标签，F6 退出。' + ('　板子不动时两支表笔压住元件两端会闪框提示。' if self.config.probe_detect else '') + ('' if ai_possible else f'　{ai_text}'), 10000)
        return True

    def _update_work_badge(self, result: 'TrackResult') -> 'None':
        state = result.state
        styles = {'locked': ('AR模式 · 已定位', '#2DD4A7'), 'stale': ('AR模式 · 暂失', '#F5A524')}
        text, color = styles.get(state, ('AR模式 · 未定位', '#FF5C7A'))
        if self.work_status.text() != text:
            self.work_status.setText(text)
            self.work_status.setStyleSheet(f'color: #0B1118; background: {color}; border-radius: 4px; padding: 1px 8px; font-weight: 700;')
        now = time.monotonic()
        if state == 'locked':
            self._work_lost_since = 0.0
            return
        if not self._work_lost_since:
            self._work_lost_since = now
            return
        if now - self._work_lost_since > 3.0:
            self._work_lost_since = now + 7.0
            self.statusBar().showMessage(f'定位不上（{result.message}）：请把显微镜对准扫描建图时拍过的区域，放大倍率、焦距、光照尽量与扫描时一致，画面里要有丝印/焊盘/元件。', 8000)

    def _work_ai_status(self) -> 'tuple[str, bool]':
        '''AR模式里 AI 的可用情况：(给用户看的说明, 能否开启实时 AI)。'''

        from pcb_ar.core.recognition import ai_runtime_status, find_default_model
        if not self.config.ai_enabled:
            return ('AI 识别已关闭（AI 菜单可打开），只用扫描地图定位。', False)
        ort_ok, ocr_ok = ai_runtime_status()
        model = find_default_model(self.config.ai_model_path or None) if ort_ok else None
        if model is None:
            if ort_ok and ocr_ok:
                return ('未找到 AI 元件模型：只用扫描地图定位；实时 AI 只能提示丝印文字。', True)
            return ('未找到 AI 模型，只用扫描地图定位。', False)
        return f'AI 模型：{Path(str(model)).name}（可选开启实时 AI 提示）。', bool(ocr_ok)

    def _exit_work_mode(self, *, stop: 'bool'=True) -> 'None':
        if not self._work_mode:
            self.action_work_mode.setChecked(False)
            return
        self._work_mode = False
        self._reset_probe()
        self.action_work_mode.setChecked(False)
        self.work_status.hide()
        self.work_status.setText('AR模式')
        if stop and self.worker is not None:
            self.stop_live(clear=True)
        if not self._work_prev_lock:
            if self.action_lock_boxes.isChecked():
                self.action_lock_boxes.setChecked(False)
                self._toggle_lock_boxes(False)
        self._update_actions()
        self.statusBar().showMessage('已退出 AR模式，回到标注 / 核对。', 4000)

    def start_camera(self) -> 'None':
        index, ok = QInputDialog.getInt(self, '打开摄像头', '摄像头索引：', int(self.config.camera_index), 0, 16, 1)
        if not ok:
            return
        if self._start_camera_index(index):
            self._save_config(camera_index=index)

    def _start_camera_index(self, index: 'int') -> 'bool':
        self.stop_live(clear=False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            source = CameraSource(index=index)
        except Exception as exc:
            QMessageBox.warning(self, '摄像头打开失败', f'{exc}\n\n请确认摄像头未被其他程序占用；必要时在设备管理器检查驱动。')
            QApplication.restoreOverrideCursor()
            return False
        finally:
            QApplication.restoreOverrideCursor()
        return self._start_worker(source, 'camera')

    def open_video_file(self) -> 'None':
        path, _ = QFileDialog.getOpenFileName(self, '打开显微镜视频', '', '视频 (*.mp4 *.avi *.mkv *.mov *.wmv);;所有文件 (*)')
        if not path:
            return
        try:
            source = VideoFileSource(path, loop=True)
        except Exception as exc:
            QMessageBox.warning(self, '视频打开失败', str(exc))
        self._start_worker(source, 'video')

    def stop_live(self, clear: 'bool'=False) -> 'None':
        worker = self.worker
        self.worker = None
        self.source = None
        if worker is not None:
            try:
                worker.stop()
                if worker.wait(3500):
                    worker.deleteLater()
                else:
                    logger.warning('采集线程未在超时内退出，结束后再释放')
                    self._ai_zombies.add(worker)
                    worker.finished.connect((lambda w=worker: (self._ai_zombies.discard(w), w.deleteLater())))
            except RuntimeError:
                pass
        self.action_pause.setEnabled(False)
        self.action_pause.setChecked(False)
        self.action_pause.setText('暂停')
        self.last_result = None
        self.live_ai_layer.clear()
        self._update_actions()
        if clear and self.project is not None:
            self._show_static_preview()
            return
        if clear:
            self.canvas.clear_frame()
            self.overlay.update_pose(None, 'lost')
            self._set_source_status('● 未连接', '#8294A8')
            self._set_track_status('等待图像输入', '#8294A8')

    def toggle_pause(self) -> 'None':
        if self.worker is None:
            self.action_pause.setChecked(False)
            return
        paused = not self.worker.is_paused()
        self.worker.set_paused(paused)
        self.action_pause.setChecked(paused)
        self.action_pause.setText('继续' if paused else '暂停')
        self._set_track_status('已暂停采集' if paused else '继续采集…', '#F5A524' if paused else '#2DD4A7')

    def _on_frame_signal(self, worker: 'LiveWorker', data, result) -> 'None':
        '''采集线程送来一帧：处理完后通知线程可以送下一帧（背压）。'''

        try:
            if worker is not self.worker:
                try:
                    worker.frame_consumed()
                except RuntimeError:
                    pass
                return
            if self._capture_dialog_open:
                if isinstance(data, FrameData):
                    self.last_frame = data.image
                    self.last_frame_timestamp = data.timestamp
                try:
                    worker.frame_consumed()
                except RuntimeError:
                    pass
                return
            self._on_frame(data, result)
        finally:
            try:
                worker.frame_consumed()
            except RuntimeError:
                pass

    def _on_frame(self, data: 'FrameData', result: 'TrackResult | None') -> 'None':
        if not isinstance(data, FrameData):
            return
        self.last_frame = data.image
        self.last_frame_timestamp = data.timestamp
        self.canvas.set_frame(data.image)
        pose = result.matrix if result is not None and result.state in ('locked', 'stale') else None
        if self._live_ai is not None:
            locked = result.matrix if result is not None and result.state == 'locked' else None
            self._live_ai.submit(data.image, locked)
            self.live_ai_layer.update_pose(pose)
        if self.project is None:
            self.overlay.update_pose(None, 'lost')
            self._set_track_status('实时画面（未载入工程）', '#8294A8')
            return
        if result is None:
            self.overlay.update_pose(None, 'lost')
            self._set_track_status('未启用跟踪', '#F5A524')
            return
        self.last_result = result
        self.overlay.update_pose(result.matrix, result.state)
        if self._work_mode and self.config.probe_detect:
            self._update_probe(data, pose)
        diagnostics = result.diagnostics or {}
        source = str(diagnostics.get('source', ''))
        source_label = {'sparse': '稀疏定位', 'full': '全图增强', 'full-cache': '全图缓存', 'none': '无定位'}.get(source, '定位')
        method = str(diagnostics.get('method', ''))
        if source == 'sparse' and method in ('codes', 'quads'):
            source_label = '基元码定位' if method == 'codes' else '元件四边形定位'
        if self._work_mode:
            self._update_work_badge(result)
        if result.state == 'locked':
            text = f'{source_label} · {result.inliers} 内点 / {result.matches} 匹配 · 置信度 {result.confidence:.0%} · {result.latency_ms:.0f} ms'
            if source == 'sparse':
                if (result.diagnostics or {}).get('full_checked'):
                    text += ' · 全图校验通过'
            bound = int(diagnostics.get('quad_bound', 0) or 0)
            if source == 'sparse' and bound:
                text += f' · {bound} 个框有元件本体支撑'
            color = '#2DD4A7'
            if data.truth_matrix is not None and result.matrix is not None:
                h, w = data.image.shape[:2]
                err = pose_corner_error(data.truth_matrix, result.matrix, w, h)
                text += f' · 演示误差 {err:.1f}px'
                self.track_status.setToolTip(f'与合成真值四角平均误差：{err:.2f} 像素')
            self._set_track_status(text, color)
        elif result.state == 'stale':
            self._set_track_status(f'{source_label}暂失：{result.message} · 保持上一位置', '#F5A524')
        else:
            self._set_track_status(f'{source_label}未锁定：{result.message}', '#FF5C7A')
        if self._inline_open:
            self._position_inline_editor()

    def _on_fps(self, fps: 'float') -> 'None':
        self._fps = fps
        camera_fps = float(getattr(self.source, 'capture_fps', 0.0) or 0.0)
        if camera_fps > 0:
            self.fps_status.setText(f'相机 {camera_fps:.0f} / 显示 {fps:.1f} FPS')
            return
        self.fps_status.setText(f'{fps:.1f} FPS')

    def _on_live_error(self, message: 'str') -> 'None':
        logger.error('实时输入错误：%s', message)
        if message == self._last_error_message:
            return
        self._last_error_message = message
        self._set_track_status('实时输入中断', '#FF5C7A')
        self.statusBar().showMessage(message.splitlines()[0], 8000)
        if not self._closing:
            QMessageBox.warning(self, '实时输入中断', message.split('\n\n')[0])

    def _on_tracker_error(self, message: 'str') -> 'None':
        logger.error('跟踪错误：%s', message)
        self.last_result = None
        self.overlay.update_pose(None, 'lost')
        self._set_track_status(message.splitlines()[0], '#FF5C7A')

    def _on_worker_finished(self, worker: 'LiveWorker') -> 'None':
        if worker is self.worker:
            self.worker = None
            self.source = None
            self.action_pause.setEnabled(False)
            self.action_pause.setChecked(False)
            self.action_pause.setText('暂停')
            self._set_source_status('● 输入已停止', '#8294A8')
            if self._work_mode:
                self._exit_work_mode(stop=False)
            self._update_actions()

    def _select_component(self, component_id: 'str', *, from_overlay: 'bool'=False) -> 'None':
        if self.project is None:
            self.overlay.clear_selection(emit=False)
            self.sidebar.clear_selection()
            return
        comp = self.project.find_by_id(component_id) if component_id else None
        if comp is None:
            self.overlay.clear_selection(emit=False)
            self.sidebar.clear_selection()
            self.inline_editor.dismiss()
            self._update_actions()
            return
        if self._inline_open and self._inline_component_id != comp.id:
            self.inline_editor.dismiss()
            self._inline_open = False
            self._inline_component_id = ''
        if self._syncing_selection:
            return
        self._syncing_selection = True
        try:
            self.overlay.select(comp.id, emit=False)
            self.sidebar.select_component(comp.id, emit=False)
        finally:
            self._syncing_selection = False
        if not from_overlay:
            self._ensure_selected_visible()
        self._update_actions()
        self._position_inline_editor()

    def _clear_selection(self) -> 'None':
        if self._syncing_selection:
            return
        self._syncing_selection = True
        try:
            self.overlay.clear_selection(emit=False)
            self.sidebar.clear_selection()
        finally:
            self._syncing_selection = False
        self.inline_editor.dismiss()
        self._update_actions()

    def _on_overlay_selection(self, component_id: 'str') -> 'None':
        if self._syncing_selection:
            return
        if self._inline_open and component_id != self._inline_component_id:
            self.inline_editor.dismiss()
            self._inline_open = False
            self._inline_component_id = ''
        self._syncing_selection = True
        try:
            if component_id:
                self.sidebar.select_component(component_id, emit=False)
            else:
                self.sidebar.clear_selection()
        finally:
            self._syncing_selection = False
        if not component_id:
            self.inline_editor.dismiss()
        self._update_actions()

    def _on_sidebar_selection(self, component_id: 'str') -> 'None':
        if self._syncing_selection:
            return
        self._select_component(component_id)
        self._ensure_selected_visible()

    def _ensure_selected_visible(self) -> 'None':
        if self.project is None or not self.overlay.selected_id:
            return
        if self._current_source_kind in ('camera', 'video', 'demo'):
            matrix = self.last_result.matrix if self.last_result is not None else None
        else:
            matrix = self._static_matrix
        if matrix is None:
            return
        comp = self.project.find_by_id(self.overlay.selected_id)
        if comp is None:
            return
        projected = transform_bbox(matrix, comp.bbox)
        rect = QRectF(self.canvas.mapToScene(self.canvas.viewport().rect().topLeft()), self.canvas.mapToScene(self.canvas.viewport().rect().bottomRight()))
        if not (rect.contains(QPointF(projected.x, projected.y)) and rect.contains(QPointF(projected.x2, projected.y2))):
            self.canvas.ensure_scene_rect_visible(QRectF(projected.x, projected.y, projected.w, projected.h))

    def _update_actions(self) -> 'None':
        has_project = self.project is not None
        has_selection = bool(self.overlay.selected_id) if hasattr(self, 'overlay') else False
        has_live = self.worker is not None and self.worker.isRunning()
        for action in self.action_save, self.action_save_as, self.action_import_bom, self.action_export_board, self.action_open_photos, self.action_export_photos, self.action_export_bom, self.action_detect, self.action_ai, self.action_ai_short, self.action_export_short, self.action_draw, self.action_next, self.action_project_info, self.action_close_project, self.action_open_project_dir:
            action.setEnabled(has_project)
        ai_running = getattr(self, '_ai_thread', None) is not None
        ai_on = bool(self.config.ai_enabled)
        self.action_ai.setEnabled(has_project and not ai_running and ai_on)
        self.action_ai_short.setEnabled(has_project and not ai_running and ai_on)
        self.action_ai_stop.setEnabled(ai_running)
        for action in self.action_rerecognize, self.action_rerecognize_ocr, self.action_rerecognize_ai:
            action.setEnabled(has_project and has_selection and not ai_running and ai_on)
        self.action_live_ai.setEnabled(ai_on)
        self.sidebar.set_rerecognize_enabled(ai_on)
        self._update_path_status()
        self.action_scan.setEnabled(has_live)
        self.action_guided_scan.setEnabled(has_live)
        for action in self.action_edit, self.action_verify, self.action_issue, self.action_delete:
            action.setEnabled(has_project and has_selection)
        self.action_pause.setEnabled(has_live)
        self.action_labels.setEnabled(has_project)
        self.action_expand_labels.setEnabled(has_project)
        self.action_overlay.setEnabled(has_project)
        work = bool(getattr(self, '_work_mode', False))
        self.action_draw.setEnabled(has_project and not work)
        if work:
            for action in self.action_edit, self.action_verify, self.action_issue, self.action_delete, self.action_rerecognize, self.action_rerecognize_ocr, self.action_rerecognize_ai, self.action_renumber, self.action_undo_box, self.action_lock_boxes, self.action_detect, self.action_ai, self.action_ai_short, self.action_import_bom:
                action.setEnabled(False)
        else:
            self.action_lock_boxes.setEnabled(True)
            self.action_renumber.setEnabled(True)
            self.action_undo_box.setEnabled(bool(getattr(self, '_box_undo', [])))
        self.sidebar.set_read_only(work)

    def edit_selected(self) -> 'None':
        if self.overlay.selected_id:
            self.open_inline_editor(self.overlay.selected_id)

    @staticmethod
    def _component_summary(comp) -> 'list[str]':
        lines = [f'状态：{comp.status_label}']
        lines += [f'{name}：{value or '—'}' for name, value in comp.display_lines()]
        lines += [f'{key}：{value}' for key, value in list(comp.extended.items())[:6]]
        if comp.notes:
            lines.append(f'备注：{comp.notes[:40]}')
        return lines

    def _work_readonly(self) -> 'bool':
        '''AR模式只查看：拦下所有修改操作，并提示怎样回到编辑。'''

        if not self._work_mode:
            return False
        self.statusBar().showMessage('AR模式只查看参数，不能修改；按 F6 退出 AR模式后再编辑。', 3500)
        return True

    def open_inline_editor(self, component_id: 'str') -> 'None':
        if self.project is None:
            return
        comp = self.project.find_by_id(component_id)
        if comp is None:
            return
        if self.overlay.selected_id != component_id:
            self._select_component(component_id)
        if self._work_readonly():
            return
        self.inline_editor.open_for(comp)
        self._inline_component_id = component_id
        self._inline_open = True
        self._position_inline_editor()
        self.inline_editor.raise_()

    def _position_inline_editor(self) -> 'None':
        if not self._inline_open or not self.inline_editor.isVisible():
            return
        cid = self.overlay.selected_id
        if not cid:
            return
        box = self.overlay.selected_box_screen_rect()
        anchor = self.overlay.bubble_screen_rect(cid)
        if anchor.isNull():
            anchor = box
        if anchor.isNull():
            return
        margin = self.overlay.SELECTED_CLEARANCE
        avoid = box.adjusted(-margin, -margin, margin, margin) if not box.isNull() else None
        self.inline_editor.position_near(anchor, self.canvas.viewport().rect(), avoid)

    def _refdes_problem(self, refdes: 'str', component_id: 'str') -> 'str':
        '''位号不可用时返回说明（重复时附上同类的下一个可用号），可用返回空串。'''

        if self.project is None:
            return ''
        error = self.project.check_refdes(refdes, component_id)
        if error and '已被' in error:
            error = f'已有 {refdes}，位号不能重复；可用 {self.project.next_refdes(refdes_prefix(refdes) or 'X')}'
        return error

    def _on_inline_saved(self, values: 'list', status: 'str') -> 'None':
        if self.project is None:
            self.inline_editor.hide()
            self._inline_open = False
            return
        cid = self._inline_component_id or self.overlay.selected_id
        comp = self.project.find_by_id(cid)
        if comp is None or self._work_mode:
            self.inline_editor.hide()
            self._inline_open = False
            self._inline_component_id = ''
            return
        refdes = self.inline_editor.refdes_text()
        if refdes and refdes != comp.refdes:
            error = self.project.check_refdes(refdes, comp.id)
            if error:
                if '已被' in error:
                    QMessageBox.warning(self, '位号重复', error)
                    return
                QMessageBox.warning(self, '位号无效', error)
                return
            origin = 'auto' if refdes == self.project.code_for_category(self.inline_editor.category_text(), comp.id) else 'manual'
            self.project.rename_component(comp.id, refdes, origin=origin)
        category = self.inline_editor.category_text()
        if category:
            comp.category = category
        comp.set_core_values(values)
        comp.set_status(status)
        comp.touch()
        self.project.touch()
        self._mark_dirty()
        self.overlay.refresh_component(cid)
        self.sidebar.refresh_component(cid)
        self.inline_editor.hide()
        self._inline_open = False
        self._inline_component_id = ''
        self._update_counts()
        self.statusBar().showMessage(f'{comp.refdes} 已更新', 2500)

    def _on_inline_dismissed(self) -> 'None':
        self._inline_open = False
        self._inline_component_id = ''

    def _set_status(self, component_id: 'str', status: 'str') -> 'None':
        if self.project is None or self._work_readonly():
            return
        comp = self.project.find_by_id(component_id)
        if comp is None:
            return
        comp.set_status(status)
        self.project.touch()
        self._mark_dirty()
        self.overlay.refresh_component(component_id)
        self.sidebar.refresh_component(component_id)
        self._update_counts()
        label = '已核对' if status == STATUS_VERIFIED else '已标记异常'
        self.statusBar().showMessage(f'{comp.refdes} {label}', 2000)

    def verify_selected(self) -> 'None':
        if self.overlay.selected_id:
            self._set_status(self.overlay.selected_id, STATUS_VERIFIED)

    def mark_issue_selected(self) -> 'None':
        if self.overlay.selected_id:
            self._set_status(self.overlay.selected_id, STATUS_ISSUE)

    def delete_selected(self) -> 'None':
        if self.overlay.selected_id:
            self.delete_component(self.overlay.selected_id)

    def delete_component(self, component_id: 'str') -> 'None':
        if self.project is None or self._work_readonly():
            return
        comp = self.project.find_by_id(component_id)
        if comp is None:
            return
        answer = QMessageBox.question(self, '删除元件', f'确定删除 {comp.refdes} 及其全部参数吗？', QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.inline_editor.dismiss()
        self._inline_open = False
        self.project.remove_component(component_id)
        self._mark_dirty()
        self.overlay.rebuild(self.project)
        self.sidebar.refresh_project()
        self._clear_selection()
        self._update_counts()
        self.statusBar().showMessage(f'已删除 {comp.refdes}', 2500)

    def next_pending(self) -> 'None':
        if self.project is None:
            return
        ordered = sorted(self.project.components, key=(lambda c: natural_key(c.refdes)))
        pending = [c for c in ordered if c.status == STATUS_PENDING]
        if not pending:
            QMessageBox.information(self, '核对完成', '当前工程没有待核对元件。')
            return
        current = self.overlay.selected_id
        index = next((i for i, c in enumerate(pending) if c.id == current), -1)
        target = pending[(index + 1) % len(pending)]
        self._select_component(target.id)
        self._ensure_selected_visible()

    def _on_component_applied(self, component_id: 'str') -> 'None':
        if self.project is None:
            return
        self.project.touch()
        self._mark_dirty()
        self.overlay.refresh_component(component_id)
        self._update_counts()
        self.statusBar().showMessage('元件参数已应用', 2500)

    def _toggle_draw_action(self, checked: 'bool') -> 'None':
        if self._syncing_draw:
            return
        if checked:
            if self.project is None:
                self.action_draw.setChecked(False)
                return
            if self.last_result is None and self._static_matrix is None:
                QMessageBox.information(self, '暂无可绘制画面', '请先打开工程或启动实时输入。')
                self.action_draw.setChecked(False)
                return
            self.inline_editor.dismiss()
            self.overlay.set_interactive(False)
            self.canvas.set_draw_mode(True)
            self.statusBar().showMessage('在画面上拖拽绘制元件框，松开后自动创建待核对元件。', 0)
            return
        self.overlay.set_interactive(True)
        self.canvas.set_draw_mode(False)
        self.statusBar().clearMessage()

    def _on_draw_mode_changed(self, enabled: 'bool') -> 'None':
        self._syncing_draw = True
        self.action_draw.setChecked(enabled)
        self._syncing_draw = False
        if not enabled:
            self.overlay.set_interactive(True)
            self.statusBar().clearMessage()

    def _current_matrix(self) -> 'np.ndarray | None':
        '''整板坐标 -> 当前画面坐标的变换；实时模式下未锁定时为 None。'''

        if self._current_source_kind in ('camera', 'video', 'demo'):
            if self.last_result is not None:
                return self.last_result.matrix
            return
        return self._static_matrix

    def _frame_rect_to_board(self, rect: 'QRectF', *, quiet: 'bool'=False) -> 'BBox | None':
        if self.project is None:
            return
        matrix = self._current_matrix()
        if matrix is None:
            if not quiet:
                live = self._current_source_kind in ('camera', 'video', 'demo')
                QMessageBox.information(self, '跟踪未锁定' if live else '无法创建', '实时画面当前未与全局图配准，暂时无法把框转换到全局坐标。\n请让视野包含更多丝印/焊盘，等待跟踪锁定后再画框。' if live else '当前没有可用的画面坐标变换。')
            return
        inverse = invert_affine(matrix)
        pts = np.float32([[rect.left(), rect.top()], [rect.right(), rect.top()], [rect.right(), rect.bottom()], [rect.left(), rect.bottom()]]).reshape(-1, 1, 2)
        mapped = cv2.transform(pts, inverse).reshape(-1, 2)
        x1, y1 = float(mapped[:, 0].min()), float(mapped[:, 1].min())
        x2, y2 = float(mapped[:, 0].max()), float(mapped[:, 1].max())
        width = self.project.width or (self.global_image.shape[1] if self.global_image is not None else 0)
        height = self.project.height or (self.global_image.shape[0] if self.global_image is not None else 0)
        bbox = BBox(x1, y1, x2 - x1, y2 - y1)
        if width and height:
            bbox = bbox.clipped(width, height)
        if bbox.w < 2 or bbox.h < 2:
            if not quiet:
                QMessageBox.information(self, '框太小', '请在画面上拖出更大的区域。')
            return
        return bbox

    def _guess_for_box(self, bbox: 'BBox'):
        if self.global_image is None:
            return
        from pcb_ar.core.part_guess import guess_part
        try:
            return guess_part(self.global_image, bbox, margin=0.15)
        except Exception:
            logger.exception('外观判断失败')

    def _create_box_component(self, bbox: 'BBox', *, note: 'str'='人工框选', guess=None) -> 'Component | None':
        '''按框新建一个待核对元件：外观看得出类别就按类别编号（R/C/Q/U），否则 X。'''

        if self.project is None:
            return
        category, prefix = '候选元件', 'X'
        if guess is not None:
            category, prefix = guess.category, guess.prefix
            note = f'{note} · 外观：{guess.reason}（建议，请核对）'
        comp = new_component(self.project.next_refdes(prefix), bbox, category=category, note=note, source='manual', code_origin='auto')
        self.project.add_component(comp)
        self._mark_dirty()
        self.overlay.rebuild(self.project)
        self.sidebar.refresh_project()
        self._select_component(comp.id)
        self._update_counts()
        self.statusBar().showMessage(f'已创建 {comp.refdes}（{category}），位号可在右侧栏修改，方向键可切换到相邻元件。', 6000)
        return comp

    def _on_box_drawn(self, rect: 'QRectF') -> 'None':
        if self._work_readonly():
            return
        bbox = self._frame_rect_to_board(rect)
        if bbox is None:
            return
        self._create_box_component(bbox, guess=self._guess_for_box(bbox))

    def _on_region_drawn(self, rect: 'QRectF', global_pos) -> 'None':
        from PyQt6.QtWidgets import QMenu
        try:
            if self.project is None or self._work_readonly():
                self.canvas.clear_region()
                return
        finally:
            self.canvas.clear_region()
        try:
            bbox = self._frame_rect_to_board(rect)
            if bbox is None:
                self.canvas.clear_region()
                return
        finally:
            self.canvas.clear_region()
        try:
            guess = self._guess_for_box(bbox)
            menu = QMenu(self)
            selected = self.project.find_by_id(self.overlay.selected_id) if self.overlay.selected_id else None
            acts = {}
            if selected is not None:
                if _boxes_overlap(bbox, selected.bbox):
                    n = len(selected.probe_rects)
                    if n < 2:
                        acts['add'] = menu.addAction(f'添加红色检测框（{selected.refdes}，第 {n + 1}/2 个）')
                    for i in range(n):
                        acts['replace', i] = menu.addAction(f'替换 {selected.refdes} 的第 {i + 1} 个红框')
                    if n:
                        acts['clear'] = menu.addAction(f'清除 {selected.refdes} 的全部红框')
                    menu.addSeparator()
            if guess is not None:
                add_text = f'新增元件 {self.project.next_refdes(guess.prefix)}（外观像{guess.category}）'
            else:
                add_text = f'新增元件 {self.project.next_refdes('X')}（类别待定）'
            act_add = menu.addAction(add_text)
            act_ai = menu.addAction('AI 识别此区域（补充漏掉的文字/元件）')
            from pcb_ar.core.recognition import ai_runtime_status
            ort_ok, ocr_ok = ai_runtime_status()
            act_ai.setEnabled(self.config.ai_enabled and ort_ok and (ocr_ok or self._region_model() is not None) and self._ai_thread is None)
            if not self.config.ai_enabled:
                act_ai.setText('AI 识别此区域（AI 已关闭，可在 AI 菜单打开）')
            elif not ort_ok:
                act_ai.setText('AI 识别此区域（AI 模块不可用）')
            elif self._ai_thread is not None:
                act_ai.setText('AI 识别此区域（正在识别中，请稍候）')
            menu.addSeparator()
            menu.addAction('取消')
            chosen = menu.exec(global_pos)
            if chosen is act_add:
                self._create_box_component(bbox, guess=guess)
            elif chosen is act_ai:
                self.run_region_recognition(bbox)
            elif chosen is not None and chosen is acts.get('add'):
                self._set_probe_rects(selected.id, selected.probe_rects + [bbox])
            elif chosen is not None and chosen is acts.get('clear'):
                self._set_probe_rects(selected.id, [])
            elif chosen is not None:
                if any((chosen is v for k, v in acts.items() if isinstance(k, tuple))):
                    idx = next((k[1] for k, v in acts.items() if isinstance(k, tuple) if v is chosen))
                    rects = list(selected.probe_rects)
                    rects[idx] = bbox
                    self._set_probe_rects(selected.id, rects)
        finally:
            self.canvas.clear_region()

    def _set_probe_rects(self, component_id: 'str', rects: 'list[BBox]') -> 'None':
        comp = self.project.find_by_id(component_id) if self.project is not None else None
        if comp is None:
            return
        comp.probe_rects = [BBox.from_sequence(r) for r in rects][:2]
        self.overlay.set_probe_rects(component_id, comp.probe_rects)
        self._set_dirty(True)
        self._reset_probe()
        n = len(comp.probe_rects)
        if n == 0:
            self.statusBar().showMessage(f'已清除 {comp.refdes} 的红色检测框。', 4000)
            return
        if n == 1:
            self.statusBar().showMessage(f'{comp.refdes} 已有 1 个红框，再画一个压在另一端即可。', 6000)
            return
        self.statusBar().showMessage(f'{comp.refdes} 的两个红框已设置：两端都压住即可检测。', 6000)

    def _region_model(self):
        from pcb_ar.core.recognition import find_default_model
        return find_default_model(self.config.ai_model_path or None)

    def _component_at(self, scene_pos: 'QPointF') -> 'str':
        for item in self.canvas.items(self.canvas.mapFromScene(scene_pos)):
            cid = getattr(item, 'component_id', '')
            if not cid:
                continue
            return cid
        return ''

    def _on_canvas_context(self, scene_pos: 'QPointF', global_pos) -> 'None':
        from PyQt6.QtWidgets import QMenu
        if self.project is None:
            return
        menu = QMenu(self)
        cid = self._component_at(scene_pos)
        if cid:
            self._select_component(cid, from_overlay=True)
            comp = self.project.find_by_id(cid)
            title = menu.addAction(f'{comp.refdes} · {comp.category}' if comp else '元件')
            title.setEnabled(False)
        if self._work_mode:
            if cid:
                if comp is not None:
                    for line in self._component_summary(comp):
                        menu.addAction(line).setEnabled(False)
                    menu.addSeparator()
            menu.addAction(self.action_locate)
            menu.addAction(self.action_work_mode)
            menu.exec(global_pos)
            return
        if cid:
            menu.addAction(self.action_edit)
            menu.addAction(self.action_rerecognize_ocr)
            menu.addAction(self.action_rerecognize_ai)
            menu.addAction(self.action_verify)
            menu.addAction(self.action_issue)
            menu.addAction(self.action_delete)
            menu.addSeparator()
        menu.addAction(self.action_locate)
        menu.addAction(self.action_renumber)
        menu.addAction(self.action_lock_boxes)
        menu.addAction(self.action_undo_box)
        menu.addSeparator()
        hint = menu.addAction('提示：按住右键拖动可框选区域（新增元件 / AI 识别该区域）')
        hint.setEnabled(False)
        menu.exec(global_pos)

    def _display_centers(self) -> 'dict[str, tuple[float, float]]':
        matrix = self._current_matrix()
        if self.project is None or matrix is None:
            return {}
        return {c.id: transform_point(matrix, c.bbox.center) for c in self.project.components}

    def _on_nav_key(self, direction: 'str', modifiers) -> 'None':
        if self.project is None or not self.project.components:
            return
        mods = Qt.KeyboardModifier(modifiers) if not isinstance(modifiers, Qt.KeyboardModifier) else modifiers
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        selected = self.overlay.selected_id
        if (shift or ctrl) and selected:
            self._nudge_selected(direction, resize=ctrl, big=shift and ctrl)
            return
        centers = self._display_centers()
        if not centers:
            return
        if not selected or selected not in centers:
            view_center = self.canvas.mapToScene(self.canvas.viewport().rect().center())
            target = min(centers, key=(lambda cid: (centers[cid][0] - view_center.x()) ** 2 + (centers[cid][1] - view_center.y()) ** 2))
        else:
            target = nearest_in_direction(centers, selected, direction)
            if not target:
                names = {'left': '左', 'right': '右', 'up': '上', 'down': '下'}
                self.statusBar().showMessage(f'{names.get(direction, '')}边没有其它元件了。', 2000)
                return
        self._select_component(target)
        self._ensure_selected_visible()
        comp = self.project.find_by_id(target)
        if comp is not None:
            self.statusBar().showMessage(f'{comp.refdes} · {comp.category}　方向键：切换相邻元件 · Shift+方向键：移动框 · Ctrl+方向键：调整宽高 · Ctrl+Z：撤销', 4000)

    def _nudge_selected(self, direction: 'str', *, resize: 'bool', big: 'bool'=False) -> 'None':
        if self.project is None or self.overlay.boxes_locked:
            if self.overlay.boxes_locked:
                self.statusBar().showMessage('标注框已锁定（Ctrl+L 解锁）。', 2500)
            return
        comp = self.project.find_by_id(self.overlay.selected_id)
        matrix = self._current_matrix()
        if comp is None or matrix is None:
            return
        step_px = 5.0 if big else 1.0
        units = self.overlay.units_per_screen_px()
        step = max(1.0, units) * step_px
        vec = {'left': (-1, 0), 'right': (1, 0), 'up': (0, -1), 'down': (0, 1)}[direction]
        inv = invert_affine(matrix)[:, :2]
        bx = float(inv[(0, 0)] * vec[0] + inv[(0, 1)] * vec[1])
        by = float(inv[(1, 0)] * vec[0] + inv[(1, 1)] * vec[1])
        norm = max(1e-6, (bx * bx + by * by) ** 0.5)
        bx, by = bx / norm * step, by / norm * step
        b = comp.bbox
        if resize:
            if abs(bx) >= abs(by):
                new = BBox(b.x, b.y, max(1.0, b.w + bx), b.h)
            else:
                new = BBox(b.x, b.y, b.w, max(1.0, b.h + by))
        else:
            new = BBox(b.x + bx, b.y + by, b.w, b.h)
        self._apply_box_geometry(comp.id, new, merge_key=('nudge', comp.id))

    def _on_geometry_edited(self, component_id: 'str', bbox: 'BBox') -> 'None':
        if self.overlay.boxes_locked:
            self.overlay.refresh_component(component_id)
            return
        self._apply_box_geometry(component_id, bbox)
        self.statusBar().showMessage('框已调整（Ctrl+Z 撤销）。', 3000)

    def _apply_box_geometry(self, component_id: 'str', bbox: 'BBox', merge_key=None) -> 'None':
        if self.project is None:
            return
        comp = self.project.find_by_id(component_id)
        if comp is None:
            return
        w = self.project.width or (self.global_image.shape[1] if self.global_image is not None else 0)
        h = self.project.height or (self.global_image.shape[0] if self.global_image is not None else 0)
        if w and h:
            bbox = bbox.clipped(w, h)
        if bbox.w < 1 or bbox.h < 1:
            self.overlay.refresh_component(component_id)
            return
        now = time.monotonic()
        last_key, last_time = getattr(self, '_undo_merge', (None, 0.0))
        if merge_key is None or not merge_key == last_key or not now - last_time < 1.2:
            self._box_undo.append((component_id, comp.bbox))
            del self._box_undo[:-50]
        self._undo_merge = merge_key, now
        comp.bbox = bbox
        comp.touch()
        self.project.touch()
        self._mark_dirty()
        self.overlay.refresh_component(component_id)
        self.sidebar.refresh_component(component_id)
        self.action_undo_box.setEnabled(True)

    def undo_box_edit(self, *_args) -> 'None':
        if self.project is None or self._work_readonly():
            return
        while self._box_undo:
            component_id, bbox = self._box_undo.pop()
            comp = self.project.find_by_id(component_id)
            if comp is None:
                continue
            comp.bbox = bbox
            comp.touch()
            self._undo_merge = (None, 0.0)
            self._mark_dirty()
            self.overlay.refresh_component(component_id)
            self.sidebar.refresh_component(component_id)
            self._select_component(component_id)
            self.statusBar().showMessage(f'已撤销 {comp.refdes} 的框调整。', 3000)
        self.action_undo_box.setEnabled(bool(self._box_undo))

    def _toggle_lock_boxes(self, checked: 'bool') -> 'None':
        self.overlay.set_boxes_locked(bool(checked))
        if checked:
            self.statusBar().showMessage('标注框已锁定：鼠标不会改动任何框。', 3000)
            return
        self.statusBar().showMessage('标注框已解锁：只有选中的框可以拖动/拉伸。', 3000)

    def focus_locate(self, *_args) -> 'None':
        if self.project is None:
            return
        self.sidebar_dock.show()
        self.sidebar_dock.raise_()
        self.sidebar.search_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.sidebar.search_edit.selectAll()
        self.statusBar().showMessage('输入位号（如 R12）后回车定位；列表会同时筛选匹配项。', 4000)

    def locate_component(self, component_id: 'str') -> 'None':
        if self.project is None:
            return
        comp = self.project.find_by_id(component_id)
        if comp is None:
            return
        self._select_component(comp.id)
        matrix = self._current_matrix()
        if matrix is not None:
            projected = transform_bbox(matrix, comp.bbox)
            self.canvas.center_on_rect(QRectF(projected.x, projected.y, projected.w, projected.h))
            self.overlay.refresh_geometry()
            self._position_inline_editor()
        elif self._current_source_kind in ('camera', 'video', 'demo'):
            self.statusBar().showMessage(f'已选中 {comp.refdes}；实时画面里看不到它（或尚未锁定），请移动板子/镜头找到它。', 5000)
            return
        self.canvas.setFocus()
        self.statusBar().showMessage(f'已定位 {comp.refdes} · {comp.category}', 4000)

    def renumber_components(self, *_args) -> 'None':
        if self.project is None:
            return
        box = QMessageBox(self)
        box.setWindowTitle('按类别重新编号')
        box.setIcon(QMessageBox.Icon.Question)
        box.setText('把程序给的位号按类别重新编码：电阻 R1、R2…，电容 C1、C2…，芯片 U1…，认不出类别的为 X1…，丝印文字为 TXT1…（从左上到右下逐行编号）。\n\n人工改过的位号、读自板上丝印的位号保持不变；新编号自动跳过它们，整个工程位号不重复。')
        only_pending = box.addButton('只改未核对的', QMessageBox.ButtonRole.AcceptRole)
        with_verified = box.addButton('连已核对的一起改', QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        clicked = box.clickedButton()
        if clicked not in (only_pending, with_verified):
            return
        changes = renumber_by_category(self.project, include_verified=clicked is with_verified)
        if not changes:
            QMessageBox.information(self, '按类别重新编号', '没有需要重新编号的元件。')
            return
        self._mark_dirty()
        self.overlay.rebuild(self.project)
        self.sidebar.refresh_project()
        self._update_counts()
        sample = '、'.join((f'{a}→{b}' for a, b in changes[:8]))
        more = f' 等 {len(changes)} 个' if len(changes) > 8 else ''
        self.statusBar().showMessage(f'已重新编号 {len(changes)} 个元件：{sample}{more}', 8000)

    def export_training_dataset(self, *_args) -> 'None':
        if self.project is None or self.global_image is None:
            return
        from pcb_ar.core.dataset_export import export_yolo_dataset
        base = Path(self.store.path).parent if self.store is not None else default_project_dir()
        start = str(base / f'{self.project.name or 'board'}_yolo_dataset')
        folder = QFileDialog.getExistingDirectory(self, '选择数据集输出文件夹（会新建 images/ labels/）', start)
        if not folder:
            return
        verified = sum((1 for c in self.project.components if c.status == STATUS_VERIFIED))
        only_verified = True
        if verified == 0:
            answer = QMessageBox.question(self, '导出训练数据集', '工程里还没有“已核对”的元件。是否把所有元件框（含未核对的）都当作标注导出？\n未核对的框可能有错，建议先核对再导出。', QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
            only_verified = False
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            report = export_yolo_dataset(self.project, self.global_image, Path(folder), only_verified=only_verified)
        except Exception as exc:
            QMessageBox.warning(self, '导出失败', str(exc))
            try:
                pass
            finally:
                QApplication.restoreOverrideCursor()
            return
        QApplication.restoreOverrideCursor()
        QMessageBox.information(self, '导出训练数据集', f'已导出 {report['tiles']} 张分块图（训练 {report['train']} / 验证 {report['val']}），{report['boxes']} 个标注框，{len(report['classes'])} 个类别：{', '.join(report['classes'])}\n\n数据集配置：{report['yaml']}\n训练方法见 docs/19_AI元件识别_模型选型与微调指南.md：\npython scripts/train_pcb_yolo.py --data "{report['yaml']}" --weights 你的起点模型.pt')

    def auto_detect(self) -> 'None':
        if self.project is None or self.global_image is None:
            return
        answer = QMessageBox.question(self, '自动检测候选', '将在全局图上检测元件候选框，并追加到现有标注中。\n自动结果仅作为起点，必须人工核对/修正。是否继续？', QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes)
        if answer != QMessageBox.StandardButton.Yes:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.statusBar().showMessage('正在检测候选元件…')
        QApplication.processEvents()
        try:
            detections = detect_component_candidates(self.global_image)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, '检测失败', str(exc))
            try:
                pass
            finally:
                QApplication.restoreOverrideCursor()
            return
        QApplication.restoreOverrideCursor()
        if not detections:
            QMessageBox.information(self, '未检测到候选', '当前全局图未检测到符合尺寸的元件候选。\n可尝试使用框选新增，或训练 YOLO 模型替换传统检测器。')
            return
        created = 0
        for detection in detections:
            refdes = self.project.next_refdes('X')
            comp = new_component(refdes, detection.bbox, category='候选元件', value='', package='', note=f'自动候选 · 置信度 {detection.confidence:.2f}', source='auto')
            self.project.add_component(comp)
            created += 1
        self.project.touch()
        self._mark_dirty()
        self.overlay.rebuild(self.project)
        self.sidebar.refresh_project()
        self._update_counts()
        self.statusBar().showMessage(f'已追加 {created} 个候选元件，请逐一核对。', 6000)
        QMessageBox.information(self, '检测完成', f'已创建 {created} 个候选元件。\n请在右侧栏修正位号、参数与框位置后标记核对。')

    def choose_ai_model(self) -> 'bool':
        start = self.config.ai_model_path or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(self, '选择 YOLO 元件模型（YOLO11 / YOLO26）', start, 'YOLO 模型 (*.onnx *.pt);;ONNX 模型 (*.onnx);;PyTorch 权重 (*.pt)')
        if not path:
            return False
        if Path(path).suffix.lower() == '.pt':
            from pcb_ar.core.recognition import PT_CONVERT_HINT
            converted = Path(path).with_suffix('.onnx')
            if not converted.is_file():
                QMessageBox.information(self, '需要先转换成 ONNX', f'选择的是 PyTorch 权重：{Path(path).name}\n\n{PT_CONVERT_HINT}')
                return False
            path = str(converted)
        try:
            from pcb_ar.core.recognition import OnnxYoloDetector
            detector = OnnxYoloDetector(path)
        except Exception as exc:
            QMessageBox.warning(self, '模型不可用', str(exc))
            return False
        self._save_config(ai_model_path=path)
        self.statusBar().showMessage(f'AI 元件模型：{detector.description}', 8000)
        self._refresh_ai_status()
        return True

    def reset_ai_model(self) -> 'None':
        self._save_config(ai_model_path='')
        self._refresh_ai_status()
        self.statusBar().showMessage(self._ai_status_text()[1], 8000)

    def _ai_status_text(self) -> 'tuple[str, str, str]':
        '''(短标签, 一句话说明, 颜色)。'''

        from pcb_ar.core.recognition import (ai_runtime_status, find_default_model, unconverted_pt_models)
        if not self.config.ai_enabled:
            return ('AI：已关闭', 'AI 识别已关闭（AI 菜单 → 启用 AI 识别）；拼接、标注与人工核对不受影响。', '#8294A8')
        ort_ok, ocr_ok = ai_runtime_status()
        if not ort_ok:
            return ('AI：不可用', 'AI 识别模块（onnxruntime）不可用；拼接、标注与人工核对不受影响。', '#8294A8')
        model = find_default_model(self.config.ai_model_path or None)
        ocr = '丝印文字识别可用' if ocr_ok else '丝印文字识别不可用（缺 rapidocr）'
        if model is None:
            pts = unconverted_pt_models()
            if pts:
                return 'AI：模型需转换', f'models 里的 {pts[0].name} 是 PyTorch 格式，需先转成 .onnx 才能使用；{ocr}。', '#E8B04A'
            return 'AI：无模型', f'AI 模块已就绪，但未加载元件识别模型（.onnx）；{ocr}。', '#E8B04A'
        return f'AI：{model.stem}', f'AI 元件模型：{model}；{ocr}。', '#2DD4A7'

    def _refresh_ai_status(self) -> 'None':
        short, detail, color = self._ai_status_text()
        self.ai_status.setText(short)
        self.ai_status.setToolTip(detail + '\n点击查看详情 / 切换模型')
        self.ai_status.setStyleSheet(f'color: {color}; padding: 0 8px;')
        self.action_ai_status.setText(f'状态：{detail}')
        from pcb_ar.core.recognition import ai_runtime_status
        ort_ok = ai_runtime_status()[0]
        self.action_ai_model.setEnabled(ort_ok)
        self.action_ai_model_reset.setEnabled(ort_ok and bool(self.config.ai_model_path))

    def show_ai_status(self) -> 'None':
        from pcb_ar.core.recognition import ai_runtime_status
        _short, detail, _color = self._ai_status_text()
        ort_ok = ai_runtime_status()[0]
        box = QMessageBox(self)
        box.setWindowTitle('AI 状态')
        box.setIcon(QMessageBox.Icon.Information)
        extra = '\n\n模型可放在程序目录 models\\pcb_yolo11.onnx，或用“切换模型”选择任意 YOLOv11 导出的 .onnx。' if ort_ok else '\n\n需要 AI 识别时请使用带 AI 的发布包。'
        box.setText(detail + extra)
        switch = box.addButton('切换模型…', QMessageBox.ButtonRole.ActionRole) if ort_ok else None
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        if switch is not None:
            if box.clickedButton() is switch:
                self.choose_ai_model()

    def run_ai_recognition(self) -> 'None':
        if self.project is None or self.global_image is None:
            return
        if getattr(self, '_ai_thread', None) is not None:
            return
        from pcb_ar.core.recognition import (PT_CONVERT_HINT, find_default_model, unconverted_pt_models)
        if not self._ai_ready(interactive=True):
            return
        model = find_default_model(self.config.ai_model_path or None)
        if model is None:
            box = QMessageBox(self)
            box.setWindowTitle('AI 识别')
            box.setIcon(QMessageBox.Icon.Question)
            pts = unconverted_pt_models()
            pt_note = f'\n\nmodels 文件夹里有 {pts[0].name}，但它是 PyTorch 格式。\n' + PT_CONVERT_HINT if pts else ''
            box.setText('没有找到元件识别模型（YOLO11 / YOLO26 导出的 .onnx）。\n可以选择模型文件，或者这次只识别丝印文字。\n把任意 .onnx 模型放进程序目录的 models 文件夹即可自动使用。' + pt_note)
            pick = box.addButton('选择模型…', QMessageBox.ButtonRole.AcceptRole)
            text_only = box.addButton('仅识别文字', QMessageBox.ButtonRole.ActionRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            clicked = box.clickedButton()
            if clicked is pick:
                if not self.choose_ai_model():
                    return
                model = find_default_model(self.config.ai_model_path)
            elif clicked is not text_only:
                return
        else:
            answer = QMessageBox.question(self, 'AI 识别', f'将用模型 {model.name} 识别元件，并识别丝印文字，结果追加为待核对标注。\n上一次 AI 识别留下且未核对的结果会先删除。是否继续？', QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes)
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._start_ai_thread(model)

    def run_region_recognition(self, region: 'BBox') -> 'None':
        '''右键框选区域后“AI 识别此区域”：只识别这一块，补充漏掉的，不删除已有结果。'''

        if self.project is None or self.global_image is None or self._ai_thread is not None:
            return
        if not self._ai_ready(interactive=True):
            return
        self._start_ai_thread(self._region_model(), region=region)

    def rerecognize_selected(self) -> 'None':
        if self.overlay.selected_id:
            self.rerecognize_component(self.overlay.selected_id)

    def _rerecognize_selected_mode(self, mode: 'str') -> 'None':
        if self.overlay.selected_id:
            self.rerecognize_component(self.overlay.selected_id, mode)

    def rerecognize_component(self, component_id: 'str', mode: 'str'='') -> 'None':
        '''对一个已有的框（按它现在的位置和大小，改没改过都行）重新识别：OCR 或 AI 二选一。'''

        if self.project is None or self.global_image is None or self._work_readonly():
            return
        comp = self.project.find_by_id(component_id)
        if comp is None:
            return
        if self._ai_thread is not None:
            self.statusBar().showMessage('正在识别中，请等这一次结束（或在 AI 菜单里停止）再重新识别。', 5000)
            return
        if not self._ai_ready(interactive=True):
            return
        from pcb_ar.core.recognition import ai_runtime_status
        ocr_ok = ai_runtime_status()[1]
        model = self._region_model()
        if mode not in ('ocr', 'ai'):
            box = QMessageBox(self)
            box.setWindowTitle('重新识别')
            box.setIcon(QMessageBox.Icon.Question)
            box.setText(f'重新识别 {comp.refdes}（按框现在的位置和大小）：\n· OCR：读框里的丝印文字（位号 R12、印字 103…），改位号/参数\n· AI：用元件模型和外观判断类型（电阻、电容、三极管、芯片…）')
            ocr_button = box.addButton('OCR 文字识别', QMessageBox.ButtonRole.AcceptRole)
            ai_button = box.addButton('AI 元件识别', QMessageBox.ButtonRole.AcceptRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            ocr_button.setEnabled(ocr_ok)
            box.exec()
            clicked = box.clickedButton()
            if clicked is ocr_button:
                mode = 'ocr'
            elif clicked is ai_button:
                mode = 'ai'
            else:
                return
        if mode == 'ocr' and not ocr_ok:
            QMessageBox.information(self, '重新识别', '丝印文字识别（RapidOCR）不可用。')
            return
        if mode == 'ai' and model is None:
            from pcb_ar.core.recognition import RecognitionResult
            from pcb_ar.ui.recognition_job import apply_to_component
            message = apply_to_component(self.project, comp.id, RecognitionResult(), 'ai', self.global_image)
            self._mark_dirty()
            self.overlay.refresh_component(comp.id)
            self.sidebar.refresh_component(comp.id)
            self._update_counts()
            self.statusBar().showMessage(message + '（没有元件模型，只按外观判断）', 10000)
            return
        self._start_ai_thread(model if mode == 'ai' else None, region=BBox(comp.bbox.x, comp.bbox.y, comp.bbox.w, comp.bbox.h), do_text=mode == 'ocr', target_id=comp.id, mode=mode)

    def _ai_ready(self, *, interactive: 'bool') -> 'bool':
        '''AI 总开关打开、且 AI 模块可用。'''

        from pcb_ar.core.recognition import ai_runtime_status
        if not self.config.ai_enabled:
            if interactive:
                answer = QMessageBox.question(self, 'AI 识别已关闭', 'AI 识别目前是关闭的（AI 菜单 → 启用 AI 识别）。现在打开吗？', QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes)
                if answer == QMessageBox.StandardButton.Yes:
                    self.action_ai_enabled.setChecked(True)
                    self._toggle_ai_enabled(True)
                    return ai_runtime_status()[0]
            return False
        if not ai_runtime_status()[0]:
            if interactive:
                QMessageBox.information(self, 'AI 识别', 'AI 识别模块（onnxruntime / rapidocr）不可用。')
            return False
        return True

    def _toggle_ai_enabled(self, checked: 'bool') -> 'None':
        self._save_config(ai_enabled=bool(checked))
        if not checked:
            self._stop_live_ai()
            self.action_live_ai.setChecked(False)
        self._refresh_ai_status()
        self._update_actions()
        if checked:
            self.statusBar().showMessage('AI 识别已启用。', 5000)
            return
        self.statusBar().showMessage('AI 识别已关闭：不做 AI/OCR 识别，拼接、标注、核对照常使用。', 5000)

    def _start_ai_thread(self, model, region: 'BBox | None'=None, *, do_text: 'bool'=True, target_id: 'str'='', mode: 'str'='') -> 'None':
        from PyQt6.QtWidgets import QProgressDialog
        from pcb_ar.ui.recognition_job import RecognitionThread
        dialog = QProgressDialog('正在准备 AI 识别…', '停止', 0, 0, self)
        if target_id:
            title = 'OCR 重新识别' if mode == 'ocr' else 'AI 重新识别'
        else:
            title = 'AI 识别此区域' if region is not None else 'AI 识别（可继续操作主窗口）'
        dialog.setWindowTitle(title)
        dialog.setWindowModality(Qt.WindowModality.NonModal)
        dialog.setMinimumDuration(0 if region is None else 400)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        thread = RecognitionThread(self.global_image.copy() if region is None else self.global_image, model, do_text=do_text, detector_scale=float(self.config.ai_detector_scale or 1.0), region=region, margin=1.0 if target_id and mode == 'ai' else 0.25, target_id=target_id, mode=mode)
        self._ai_thread = thread
        self._ai_dialog = dialog
        self._ai_project = self.project
        def _progress(done: 'int', total: 'int', text: 'str') -> 'None':
            if self._ai_thread is not thread:
                return
            dialog.setMaximum(max(1, total))
            dialog.setValue(min(done, total))
            dialog.setLabelText(text)
            self.statusBar().showMessage(f'AI 识别：{text}（AI 菜单可停止）', 3000)

        thread.progress.connect(_progress)
        thread.finished_ok.connect((lambda result, t=thread: self._on_ai_done(result, t)))
        thread.failed.connect((lambda message, t=thread: self._on_ai_failed(message, t)))
        thread.finished.connect((lambda t=thread: self._on_ai_thread_finished(t)))
        dialog.canceled.connect(self.stop_ai_recognition)
        self._update_actions()
        thread.start()
        dialog.show()

    PROBE_INTERVAL_S = 0.1
    PROBE_WARN_INTERVAL_S = 3.0
    _probe_warn_t = -1000000000.0
    _probe_debug_t = -1000000000.0
    def _toggle_probe_detect(self, checked: 'bool') -> 'None':
        self._save_config(probe_detect=bool(checked))
        self._reset_probe()
        if checked:
            self.statusBar().showMessage('AR模式表笔定位已开启：板子不动时，两支表笔压在元件框两端会闪框提示。', 5000)
            return
        self.statusBar().showMessage('AR模式表笔定位已关闭。', 5000)

    def _clear_probe_hit_ui(self) -> 'None':
        """表笔离开后立刻清掉状态栏“表笔：…”和当前命中，避免离开后还长时间显示检测到。"""
        bar = self.statusBar()
        current = bar.currentMessage() if bar is not None else ''
        if current and (current == self._probe_hit_text or current.startswith('表笔：')):
            bar.clearMessage()
        self._probe_hit_text = ''
        self.probe_target = None

    def _reset_probe(self) -> 'None':
        self._probe_label.hide()
        self._probe_gen += 1
        self._probe_reset_req = True
        self._clear_probe_hit_ui()
        self._probe_seen_t = -1000000000.0
        self._probe_last_t = 0.0
        self.overlay.set_probe_samples(None)

    def _log_probe_scores(self, frame) -> 'None':
        '''每次检测把每个元件两个红框的数据追加到 logs\\probe_scores.csv，便于按实测数据调参数。'''

        if not self.config.probe_log_csv or not frame.samples:
            return
        try:
            if self._probe_csv is None:
                from pcb_ar.paths import log_dir
                path = log_dir() / 'probe_scores.csv'
                new = not path.exists()
                self._probe_csv = open(path, 'a', encoding='utf-8-sig', newline='')
                if new:
                    self._probe_csv.write('time,component,A,B,tipA,tipB,nccA,nccB,pressed,hit,tips,offset_x,offset_y,match,shift,cost_ms\n')
            stamp = time.strftime('%Y-%m-%d %H:%M:%S') + f'.{int(time.time() * 1000) % 1000:03d}'
            hit_id = frame.hit.component_id if frame.hit is not None else ''
            def ncc(v):
                if v is None:
                    return ''
                return f'{v:.3f}'

            for s in frame.samples:
                comp = self.project.find_by_id(s['cid']) if self.project is not None else None
                name = comp.refdes if comp is not None else s['cid']
                a, b = s['scores']
                ta, tb = s['tips']
                na, nb = s['ncc']
                ox, oy = s['offset']
                self._probe_csv.write(''.join([f'{stamp}', ',', f'{name}', ',', f'{a:.1f}', ',', f'{b:.1f}', ',', f'{int(ta)}', ',', f'{int(tb)}', ',', f'{ncc(na)}', ',', f'{ncc(nb)}', ',', f'{int(s['pressed'])}', ',', f'{int(hit_id == s['cid'])}', ',', f'{len(frame.tips)}', ',', f'{ox:.1f}', ',', f'{oy:.1f}', ',', f'{s['match']:.2f}', ',', f'{frame.shift:.2f}', ',', f'{frame.cost_ms:.1f}', '\n']))
                continue
            self._probe_csv.flush()
            return
        except OSError:
            logger.exception('写入表笔分数记录失败')
            self.config.probe_log_csv = False

    def _update_probe(self, data: 'FrameData', pose: 'np.ndarray | None') -> 'None':
        '''把这一帧交给后台线程做表笔检测（上一帧还没算完就跳过），结果回到界面线程由 _on_probe_done 显示。'''

        if self.project is None:
            self._probe_label.hide()
            self._clear_probe_hit_ui()
            return
        now = time.monotonic()
        # 上一帧还在跑时会跳过检测。命中提示必须按墙上时钟过期，不能一直挂着。
        grace = float(getattr(self.probe_detector.config, 'release_grace_s', 0.3))
        if self._probe_hit_text and now - self._probe_seen_t >= grace:
            self._clear_probe_hit_ui()
        if self._probe_busy or now - self._probe_last_t < self.PROBE_INTERVAL_S:
            return
        self._probe_last_t = now
        boxes = [(c.id, c.bbox) for c in self.project.components]
        regions = {c.id: list(c.probe_rects) for c in self.project.components if len(c.probe_rects) == 2}
        mm = self.project.mm_per_px
        board = self.global_image
        detector = self.probe_detector
        gen = self._probe_gen
        image = data.image
        pose = None if pose is None else np.array(pose, dtype=np.float64)
        def job() -> 'None':
            try:
                if self._probe_reset_req:
                    self._probe_reset_req = False
                    detector.reset()
                result = detector.update(image, pose, boxes, now, mm_per_px=mm, regions=regions, board_image=board)
            except Exception as exc:
                logger.exception('表笔检测出错')
                self._probe_reset_req = True
                result = exc
            try:
                self._probe_done.emit(result, gen)
            except RuntimeError:
                return

        self._probe_busy = True
        try:
            self._probe_pool.submit(job)
        except RuntimeError:
            self._probe_busy = False

    def _on_probe_done(self, frame, gen: 'int') -> 'None':
        self._probe_busy = False
        if gen != self._probe_gen or self.project is None or not self._work_mode:
            return
        self._probe_label.show()
        if isinstance(frame, Exception):
            self.overlay.set_probe_samples(None)
            self._probe_label.setText('表笔检测出错，详见日志 logs\\app.log')
            self._probe_label.adjustSize()
            return
        now = time.monotonic()
        self.overlay.set_probe_samples(frame.samples, frame.tips)
        self._log_probe_scores(frame)
        def refdes(cid: 'str') -> 'str':
            comp = self.project.find_by_id(cid)
            if comp is not None:
                return comp.refdes
            return cid

        message = frame.message
        if frame.candidate is not None:
            message = message.replace(frame.candidate[0], refdes(frame.candidate[0]))
        lines = [f'表笔检测：{frame.state}  {message}  抖动补偿 {frame.shift:.1f}px  笔尖 {len(frame.tips)}  耗时 {frame.cost_ms:.0f}ms']
        if frame.debug:
            for part in frame.debug.split(' | '):
                cid, sep, rest = part.partition(':')
                comp = self.project.find_by_id(cid) if sep else None
                lines.append('  ' + (f'{comp.refdes}:{rest}' if comp is not None else part))
        self._probe_label.setText('\n'.join(lines))
        self._probe_label.adjustSize()
        if frame.warning and now - self._probe_warn_t >= self.PROBE_WARN_INTERVAL_S:
            self._probe_warn_t = now
            warning = frame.warning
            for s in frame.samples:
                warning = warning.replace(s['cid'], refdes(s['cid']))
            self.statusBar().showMessage(warning, 4000)
            self._probe_hit_text = ''
        hit = frame.hit
        present = hit is not None or frame.candidate is not None
        if present:
            self._probe_seen_t = now
        else:
            # 这一帧已经没有笔尖落在两端：立刻清掉“表笔：…”显示，不等 6 秒超时。
            self._clear_probe_hit_ui()
        if hit is None:
            return
        comp = self.project.find_by_id(hit.component_id)
        if comp is None:
            return
        self.probe_target = hit
        self.overlay.flash_component(hit.component_id, times=2)
        where = '左右两端' if hit.axis == 'lr' else '上下两端'
        text = f'表笔：{comp.refdes}（{where}）  {comp.category} {comp.primary_value}'.rstrip()
        self._probe_hit_text = text
        # 超时 0：由离开/过期逻辑主动清除，不再固定挂 6 秒。
        self.statusBar().showMessage(text, 0)
        if hit.repeat:
            return
        self.sounds.play('probe_hit')
        logger.info('表笔命中 %s（%s）', comp.refdes, where)
        self.probe_hit.emit(hit.component_id, hit.axis)

    def _toggle_live_ai(self, checked: 'bool') -> 'None':
        if checked:
            if not self._start_live_ai(interactive=True):
                self.action_live_ai.setChecked(False)
                return
        else:
            self._stop_live_ai()
            self.statusBar().showMessage('实时 AI 辅助已关闭：只用关键帧地图定位。', 4000)
        self._save_config(live_ai=self._live_ai is not None)

    def _start_live_ai(self, *, interactive: 'bool') -> 'bool':
        if self._live_ai is not None:
            return True
        from pcb_ar.core.recognition import ai_runtime_status, find_default_model
        if not self.config.ai_enabled:
            if interactive:
                QMessageBox.information(self, '实时 AI 辅助', 'AI 识别已关闭，请先在 AI 菜单里勾选“启用 AI 识别”。')
            return False
        if not ai_runtime_status()[1]:
            if interactive:
                QMessageBox.information(self, '实时 AI 辅助', '当前版本未包含 AI 识别模块（onnxruntime / rapidocr），实时 AR 只用关键帧地图定位。')
            return False
        model = find_default_model(self.config.ai_model_path or None)
        thread = LiveAiAssist(model, detector_scale=float(self.config.ai_detector_scale or 1.0))
        thread.result_ready.connect((lambda r, t=thread: self._on_live_ai_result(r, t)))
        thread.failed.connect((lambda m, t=thread: self._on_live_ai_failed(m, t)))
        thread.finished.connect((lambda t=thread: (self._ai_zombies.discard(t), t.deleteLater())))
        self._live_ai = thread
        thread.start(QThread.Priority.LowPriority)
        self.statusBar().showMessage('实时 AI 辅助已开启：' + ('元件 + 丝印文字' if model is not None else '仅丝印文字（没有元件模型）') + '；青色虚线 = 元件，黄色虚线 = 文字，仅作提示不写入工程。', 6000)
        return True

    def _stop_live_ai(self) -> 'None':
        thread = self._live_ai
        self._live_ai = None
        self.live_ai_layer.clear()
        if thread is not None:
            thread.stop()
            if not thread.isFinished():
                self._ai_zombies.add(thread)

    def _on_live_ai_result(self, result, thread) -> 'None':
        if thread is not self._live_ai:
            return
        pose = None
        if self.last_result is not None and self.last_result.state in ('locked', 'stale'):
            pose = self.last_result.matrix
        self.live_ai_layer.set_result(result, pose)
        n_obj = sum((1 for it in result.items if it.kind == 'object'))
        n_txt = len(result.items) - n_obj
        anchor = '已随地图锁定' if result.matrix is not None else '画面坐标'
        self.statusBar().showMessage(f'实时 AI（{result.engines}）：元件 {n_obj} · 文字 {n_txt} · {result.elapsed_ms:.0f} ms · {anchor}', 3000)

    def _on_live_ai_failed(self, message: 'str', thread) -> 'None':
        if thread is not self._live_ai:
            return
        self._stop_live_ai()
        self.action_live_ai.setChecked(False)
        self._save_config(live_ai=False)
        QMessageBox.warning(self, '实时 AI 辅助', message)

    def stop_ai_recognition(self) -> 'None':
        '''中途停止 AI 识别：立即放开界面，后台线程在当前分块结束后自行退出，结果丢弃。'''

        if self._ai_thread is None:
            return
        self._abort_ai(wait_ms=0)
        self.statusBar().showMessage('AI 识别已停止。', 5000)

    def _abort_ai(self, wait_ms: 'int'=0) -> 'bool':
        '''取消 AI 线程并与界面脱钩；返回线程是否已经结束。'''

        thread = self._ai_thread
        dialog = self._ai_dialog
        self._ai_thread = None
        self._ai_dialog = None
        self._ai_project = None
        if dialog is not None:
            try:
                dialog.canceled.disconnect()
            except (TypeError, RuntimeError):
                pass
            dialog.close()
            dialog.deleteLater()
        done = True
        if thread is not None:
            thread.cancel()
            self._ai_zombies.add(thread)
            if wait_ms > 0:
                thread.wait(wait_ms)
            done = thread.isFinished()
        self._update_actions()
        return done

    def _on_ai_thread_finished(self, thread) -> 'None':
        self._ai_zombies.discard(thread)
        if self._ai_thread is thread:
            dialog = self._ai_dialog
            self._ai_thread = None
            self._ai_dialog = None
            if dialog is not None:
                dialog.close()
                dialog.deleteLater()
        thread.deleteLater()
        self._update_actions()

    def _on_ai_failed(self, message: 'str', thread=None) -> 'None':
        if thread is not None and thread is not self._ai_thread:
            return
        if message:
            QMessageBox.warning(self, 'AI 识别失败', message)
            return
        self.statusBar().showMessage('AI 识别已取消。', 5000)

    def _on_ai_done(self, result, thread=None) -> 'None':
        if thread is not None and thread is not self._ai_thread:
            return
        if self.project is None or self.project is not self._ai_project:
            return
        from pcb_ar.ui.recognition_job import apply_recognition
        region = getattr(thread, 'region', None) if thread is not None else None
        target_id = getattr(thread, 'target_id', '') if thread is not None else ''
        if target_id:
            from pcb_ar.ui.recognition_job import apply_to_component
            message = apply_to_component(self.project, target_id, result, getattr(thread, 'mode', 'ai'), self.global_image)
            self._mark_dirty()
            self.overlay.rebuild(self.project)
            self.sidebar.refresh_project()
            if self.project.find_by_id(target_id) is not None:
                self._select_component(target_id)
            self._update_counts()
            self.statusBar().showMessage(message, 10000)
            return
        if region is not None:
            before = {c.id for c in self.project.components}
            n_obj, n_txt, _removed = apply_recognition(self.project, result, replace_pending=False, skip_overlap=0.3)
            self._mark_dirty()
            self.overlay.rebuild(self.project)
            self.sidebar.refresh_project()
            self._update_counts()
            added = [c for c in self.project.components if c.id not in before]
            if added:
                self._select_component(added[0].id)
                self.statusBar().showMessage(f'区域识别：新增 {len(added)} 个（' + '、'.join((c.refdes for c in added[:8])) + ('…' if len(added) > 8 else '') + '），均为待核对。', 8000)
                return
            self.statusBar().showMessage('区域识别没有找到新的元件/文字（与已有框重叠的已跳过）。可右键框选后选“新增元件”手工添加。', 8000)
            return
        n_obj, n_txt, removed = apply_recognition(self.project, result)
        self._mark_dirty()
        self.overlay.rebuild(self.project)
        self.sidebar.refresh_project()
        self._update_counts()
        lines = [f'元件 {n_obj} 个，丝印文字 {n_txt} 处，用时 {result.elapsed_sec:.0f} 秒。']
        if result.model_name:
            lines.append(f'模型：{result.model_name}')
        else:
            lines.append('未使用元件模型（只识别了文字）。')
        if result.mirrored_text:
            lines.append('画面是左右镜像的，文字已按镜像方向识别。')
        if removed:
            lines.append(f'已删除上一次未核对的 AI 结果 {removed} 个。')
        lines.append('识别结果都是“待核对”，请逐一确认或修正。')
        self.statusBar().showMessage(lines[0], 8000)
        QMessageBox.information(self, 'AI 识别完成', '\n'.join(lines))

    def new_project(self) -> 'None':
        if not self._maybe_save():
            return
        image_path, _ = QFileDialog.getOpenFileName(self, '选择完整电路板图（建议正视、无畸变）', '', '图像 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)')
        if not image_path:
            return
        try:
            image = read_image(image_path)
        except Exception as exc:
            QMessageBox.warning(self, '读取图像失败', str(exc))
        default_name = Path(image_path).stem
        name, ok = QInputDialog.getText(self, '工程名称', '名称：', text=default_name)
        if not ok or not name.strip():
            return
        default_path = default_project_dir() / f'{name.strip()}.pcbproj.json'
        save_path, _ = QFileDialog.getSaveFileName(self, '保存工程', str(default_path), 'PCB AR 工程 (*.pcbproj.json)')
        if not save_path:
            return
        try:
            store = ProjectStore.create(save_path, name.strip(), image, mm_per_px=0.0)
        except Exception as exc:
            QMessageBox.warning(self, '创建工程失败', str(exc))
        self._open_store(store)
        self.statusBar().showMessage('工程已创建，可启动摄像头或自动检测候选。', 5000)

    def open_project_dialog(self) -> 'None':
        if not self._maybe_save():
            return
        path, _ = QFileDialog.getOpenFileName(self, '打开工程', str(default_project_dir()), 'PCB AR 工程 (*.pcbproj.json *.json)')
        if path:
            self._open_path(Path(path), autoplay=False)

    def save_project(self) -> 'bool':
        if self.store is None:
            return self.save_project_as()
        try:
            self.store.save()
        except Exception as exc:
            QMessageBox.warning(self, '保存失败', str(exc))
            return False
        self._set_dirty(False)
        self._remember_project(self.store.path)
        self.statusBar().showMessage(f'工程已保存：{self.store.path}', 4000)
        self.mode_switch.flash_save()
        return True

    def save_project_as(self) -> 'bool':
        if self.project is None or self.store is None:
            return False
        stem = self.project.name.replace('/', '_').replace('\\', '_') or 'pcb_project'
        default_path = default_project_dir() / f'{stem}.pcbproj.json'
        path, _ = QFileDialog.getSaveFileName(self, '工程另存为', str(default_path), 'PCB AR 工程 (*.pcbproj.json)')
        if not path:
            return False
        try:
            self.store.save_as(path)
        except Exception as exc:
            QMessageBox.warning(self, '另存失败', str(exc))
            return False
        self._set_dirty(False)
        self._remember_project(self.store.path)
        self._update_title()
        self.statusBar().showMessage(f'工程已另存：{self.store.path}', 4000)
        return True

    def _maybe_save(self) -> 'bool':
        if not self._dirty or self.project is None:
            return True
        answer = QMessageBox.question(self, '保存修改', '当前工程有未保存的修改，是否先保存？', QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Save)
        if answer == QMessageBox.StandardButton.Cancel:
            return False
        if answer == QMessageBox.StandardButton.Save:
            return self.save_project()
        return True

    def close_project(self) -> 'bool':
        '''关闭当前工程：停掉 AI 识别与采集，回到空白界面；下次启动不再自动打开它。'''

        if self.project is None:
            return True
        if not self._maybe_save():
            return False
        self._abort_ai(wait_ms=0)
        self._exit_work_mode(stop=False)
        self.stop_live(clear=False)
        self.inline_editor.dismiss()
        self._inline_open = False
        self._inline_component_id = ''
        self.store = None
        self.project = None
        self.global_image = None
        self.tracker = None
        self.sparse_map = None
        self.sparse_localizer = None
        self.last_frame = None
        self.last_result = None
        self._static_matrix = None
        self._dirty = False
        self.overlay.set_project(None)
        self.sidebar.set_project(None)
        self.canvas.clear_frame()
        self._set_source_status('● 未连接', '#8294A8')
        self._set_track_status('没有打开的工程：文件 → 新建/打开/最近的工程', '#8294A8')
        self._update_title()
        self._update_counts()
        self._update_actions()
        self._save_config(last_project='')
        return True

    def _remember_project(self, path: 'Path | str') -> 'None':
        path_s = str(Path(path))
        updates = {'last_project': path_s}
        if self.project is None or not self.project.demo:
            recent = [p for p in self.config.recent_projects if os.path.normcase(p) != os.path.normcase(path_s)]
            updates['recent_projects'] = [path_s, *recent][:10]
        self._save_config(**updates)
        self._update_path_status()

    def _fill_recent_menu(self) -> 'None':
        menu = self.recent_menu
        menu.clear()
        entries = [p for p in self.config.recent_projects if p]
        if not entries:
            empty = menu.addAction('（无）')
            empty.setEnabled(False)
            return
        for p in entries:
            action = menu.addAction(p)
            action.setEnabled(Path(p).exists())
            action.triggered.connect((lambda _checked=False, path=p: self._open_recent(path)))
        menu.addSeparator()
        menu.addAction('清空列表', (lambda: self._save_config(recent_projects=[])))

    def _open_recent(self, path: 'str') -> 'None':
        if self.store is not None and os.path.normcase(str(self.store.path)) == os.path.normcase(path):
            return
        if not self._maybe_save():
            return
        self._open_path(Path(path), autoplay=False)

    def open_project_folder(self) -> 'None':
        if self.store is None:
            return
        folder = Path(self.store.path).parent
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _update_path_status(self) -> 'None':
        label = getattr(self, 'path_status', None)
        if label is None:
            return
        if self.store is None:
            label.setText('')
            label.setToolTip('')
            return
        full = str(self.store.path)
        text = full if len(full) <= 60 else '…' + full[-58:]
        label.setText(f'工程：{text}')
        label.setToolTip(f'工程文件：{full}\n点击打开所在文件夹')

    def edit_settings(self) -> 'None':
        from PyQt6.QtWidgets import QCheckBox, QPushButton
        dialog = QDialog(self)
        dialog.setWindowTitle('设置')
        dialog.setMinimumWidth(560)
        form = QFormLayout(dialog)
        dir_edit = QLineEdit(self.config.project_dir or '')
        dir_edit.setPlaceholderText(f'默认：{builtin_project_dir()}')
        browse = QPushButton('浏览…')
        def _browse() -> 'None':
            start = dir_edit.text().strip() or str(default_project_dir())
            chosen = QFileDialog.getExistingDirectory(dialog, '选择工程保存位置', start)
            if chosen:
                dir_edit.setText(str(Path(chosen)))

        browse.clicked.connect(_browse)
        row = QHBoxLayout()
        row.addWidget(dir_edit, 1)
        row.addWidget(browse)
        form.addRow('工程保存位置：', row)
        hint = QLabel('新工程、另存为、导出的默认位置；拍照建图的拍照文件夹放在其下的 captures 子目录。')
        hint.setWordWrap(True)
        hint.setStyleSheet('color: #8294A8;')
        form.addRow('', hint)
        reopen = QCheckBox('启动时自动打开上次的工程（启动时按住 Shift 可临时跳过）')
        reopen.setChecked(bool(self.config.reopen_last_project))
        form.addRow('', reopen)
        current = QLabel(str(self.store.path) if self.store is not None else '（没有打开的工程）')
        current.setWordWrap(True)
        current.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow('当前工程文件：', current)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        chosen = dir_edit.text().strip()
        if chosen:
            try:
                Path(chosen).mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                QMessageBox.warning(self, '设置', f'无法使用这个文件夹：\n{chosen}\n{exc}')
        set_project_dir(chosen or None)
        self._save_config(project_dir=chosen, reopen_last_project=reopen.isChecked())
        self.statusBar().showMessage(f'工程保存位置：{default_project_dir()}', 5000)

    def _mark_dirty(self, dirty: 'bool'=True) -> 'None':
        self._set_dirty(dirty)

    def _set_dirty(self, dirty: 'bool') -> 'None':
        self._dirty = dirty
        self._update_title()

    def _update_title(self) -> 'None':
        name = self.project.name if self.project else '无工程'
        marker = ' *' if self._dirty else ''
        mode = ' · 演示' if self.project is not None and self.project.demo else ''
        if self.project is not None and self.project.map_mode in ('hybrid', 'sparse'):
            mode += ' · 轻量/增强'
        self.setWindowTitle(f'{APP_NAME_CN} — {name}{marker}{mode}')

    def _update_counts(self) -> 'None':
        if self.project is None:
            self.count_status.setText('—')
            return
        counts = self.project.status_counts()
        self.count_status.setText(f'已核对 {counts.get(STATUS_VERIFIED, 0)}/{self.project.count} · 待核对 {counts.get(STATUS_PENDING, 0)}')

    def edit_project_info(self) -> 'None':
        if self.project is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('工程信息 / 比例标定')
        dialog.setMinimumWidth(440)
        form = QFormLayout(dialog)
        name_edit = QLineEdit(self.project.name)
        form.addRow('工程名称', name_edit)
        mm_spin = QDoubleSpinBox()
        mm_spin.setRange(0.0, 10.0)
        mm_spin.setDecimals(6)
        mm_spin.setSingleStep(0.001)
        mm_spin.setSuffix(' mm/px')
        mm_spin.setValue(float(self.project.mm_per_px or 0.0))
        form.addRow('物理比例', mm_spin)
        notes = QPlainTextEdit(self.project.notes)
        notes.setMaximumHeight(120)
        form.addRow('工程备注', notes)
        if self.store is not None:
            path_label = QLabel(f'<a href="open">{self.store.path}</a>')
            path_label.setWordWrap(True)
            path_label.setToolTip('点击打开所在文件夹')
            path_label.linkActivated.connect((lambda _link: self.open_project_folder()))
            form.addRow('工程文件', path_label)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        new_name = name_edit.text().strip()
        if new_name:
            self.project.name = new_name
        self.project.mm_per_px = float(mm_spin.value())
        self.project.notes = notes.toPlainText().strip()
        self.project.touch()
        self._mark_dirty()
        self.sidebar.set_project(self.project)
        self.overlay.refresh_all_content()
        self._update_title()
        self.statusBar().showMessage('工程信息已更新', 3000)

    def import_bom(self) -> 'None':
        if self.project is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, '导入 BOM / 元件清单', '', 'CSV 文件 (*.csv *.txt);;所有文件 (*)')
        if not path:
            return
        try:
            rows = load_bom(path)
            report = apply_bom(self.project, rows)
        except (BomError, Exception) as exc:
            QMessageBox.warning(self, 'BOM 导入失败', str(exc))
        if report.updated:
            self._mark_dirty()
            self.overlay.refresh_all_content()
            self.sidebar.refresh_project()
            self._update_counts()
        message = report.summary
        if report.unmatched:
            message += '\n\n未匹配位号：\n' + '、'.join(report.unmatched[:25])
        if report.missing:
            message += '\n\nBOM 缺少的已标注元件：\n' + '、'.join(report.missing[:25])
        QMessageBox.information(self, 'BOM 导入结果', message)

    def export_board_image(self) -> 'None':
        if self.project is None or self.global_image is None:
            QMessageBox.information(self, '没有整张图', '请先打开或生成一个工程。')
            return
        default_path = default_project_dir() / f'{self.project.name}_整板.png'
        path, _ = QFileDialog.getSaveFileName(self, '导出整张板图', str(default_path), 'PNG 图像 (*.png);;JPEG 图像 (*.jpg *.jpeg);;所有文件 (*)')
        if not path:
            return
        target = Path(path)
        if not target.suffix:
            target = target.with_suffix('.png')
        try:
            self._write_board_image(target)
            return
        except Exception as exc:
            QMessageBox.warning(self, '导出失败', str(exc))

    def _write_board_image(self, target: 'str | Path') -> 'Path':
        if self.global_image is None:
            raise ValueError('没有可导出的整张图')
        target = Path(target)
        write_image(target, self.global_image)
        self.statusBar().showMessage(f'整张板图已导出：{target}', 5000)
        return target

    def open_grid_stitch(self) -> 'None':
        GridStitchDialog(self).exec()

    def open_photos_folder(self) -> 'None':
        if self.store is None:
            return
        folder = self.store.assets_dir / 'photos'
        if not folder.exists():
            QMessageBox.information(self, '没有照片', '当前工程还没有保存局部照片。')
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def export_photos_folder(self) -> 'None':
        if self.project is None or self.store is None:
            return
        source = self.store.assets_dir / 'photos'
        if not (source.exists() and any(source.iterdir())):
            QMessageBox.information(self, '没有照片', '当前工程没有保存局部照片。')
            return
        parent = QFileDialog.getExistingDirectory(self, '选择导出文件夹')
        if not parent:
            return
        destination = Path(parent) / f'{self.project.name}_photos'
        if destination.exists():
            destination = Path(parent) / f'{self.project.name}_photos_{datetime.now().strftime('%Y%m%d-%H%M%S')}'
        try:
            shutil.copytree(source, destination)
        except OSError as exc:
            QMessageBox.warning(self, '导出失败', str(exc))
        QMessageBox.information(self, '拍照文件夹已导出', f'已复制到：\n{destination}')

    def export_bom(self) -> 'None':
        if self.project is None:
            return
        default_path = default_project_dir() / f'{self.project.name}_BOM.csv'
        path, _ = QFileDialog.getSaveFileName(self, '导出 BOM', str(default_path), 'CSV 文件 (*.csv)')
        if not path:
            return
        try:
            export_bom(self.project, path)
        except Exception as exc:
            QMessageBox.warning(self, '导出失败', str(exc))
        self.statusBar().showMessage(f'BOM 已导出：{path}', 4000)

    def _require_live(self, purpose: 'str') -> 'bool':
        if self.worker is None or not self.worker.isRunning():
            QMessageBox.information(self, '需要实时画面', f'{purpose}需要连续画面。\n请先在「输入」菜单选择演示、摄像头或视频文件。')
            return False
        if self.worker.is_paused():
            self.worker.set_paused(False)
            self.action_pause.setChecked(False)
            self.action_pause.setText('暂停')
        return True

    def open_guided_capture(self) -> 'None':
        if not self._require_live('拍照建图'):
            return
        if not self._maybe_save():
            return
        dialog = GuidedCaptureDialog(self._scan_frame_provider, self, sounds=self.sounds)
        worker = self.worker
        self._capture_dialog_open = True
        if worker is not None:
            worker.set_tracking_enabled(False)
        try:
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
        finally:
            self._capture_dialog_open = False
            if worker is not None:
                try:
                    worker.set_tracking_enabled(True)
                except RuntimeError:
                    pass
            if accepted:
                if dialog.result is not None:
                    self._create_project_from_guided_capture(dialog.result, photo_dir=dialog.photo_dir, automatic=dialog.auto_continue.isChecked())

    def _create_project_from_guided_capture(self, result, photo_dir: 'Path | None'=None, automatic: 'bool'=False) -> 'None':
        if not self._maybe_save():
            return
        default_name = '轻量工程 ' + datetime.now().strftime('%Y%m%d-%H%M%S')
        if automatic:
            name = default_name
            base = Path(photo_dir) if photo_dir is not None else default_project_dir()
            path = str(base / f'{name}.pcbproj.json')
        else:
            name, ok = QInputDialog.getText(self, '拍照建图新工程', '工程名称：', text=default_name)
            if not ok or not name.strip():
                return
            default_path = default_project_dir() / f'{name.strip()}.pcbproj.json'
            path, _ = QFileDialog.getSaveFileName(self, '保存轻量工程', str(default_path), 'PCB AR 工程 (*.pcbproj.json)')
            if not path:
                return
        try:
            store = ProjectStore.create(path, name.strip(), result.overview, mm_per_px=0.0)
            manifest = result.sparse_map.save(store.assets_dir)
            try:
                relative = manifest.relative_to(store.path.parent).as_posix()
            except ValueError:
                relative = str(manifest)
            else:
                store.project.sparse_map = relative
                if result.structural_map is not None:
                    structural_path = result.structural_map.save(store.assets_dir / 'structural_map.json')
        except Exception as exc:
            QMessageBox.warning(self, '创建轻量工程失败', str(exc))
        store.project.map_mode = 'hybrid'
        structure_text = f'；结构基元：{result.structural_map.describe()}' if result.structural_map is not None else ''
        if result.structural_match is not None:
            structure_text += f'；结构复核：{result.structural_match.inliers} 内点 / 置信度 {result.structural_match.confidence:.0%}'
        if result.pose_graph_optimized:
            structure_text += f'；位姿图：{result.pose_graph_edges} 边 / {result.loop_closures} 回环 / RMS {result.pose_rms_before:.3f}→{result.pose_rms_after:.3f}'
        photos_dir = store.assets_dir / 'photos'
        photos_dir.mkdir(parents=True, exist_ok=True)
        for i, jpeg in enumerate(result.photos):
            (photos_dir / f'kf_{i:03d}.jpg').write_bytes(jpeg)
        element_total = 0
        if result.element_sets:
            manifest_path = store.assets_dir / 'elements_manifest.json'
        structure_text += f'；局部照片：{len(result.photos)} 张'
        store.project.notes = f'由轻量引导捕获生成：{result.keyframe_count} 个关键帧{structure_text}。稀疏关键帧定位为默认，低分辨率总览用于全图增强/人工查看。建议先标定 mm/px 并人工核对。'
        store.save()
        self._open_store(store)
        self._offer_recognition_after_capture(result, store)

    def _offer_recognition_after_capture(self, result, store) -> 'None':
        '''整板已在核对界面打开；询问下一步识别方式（没有 AI 时直接人工核对也完全可用）。'''

        from pcb_ar.core.recognition import ai_runtime_status, find_default_model
        ai_ok = ai_runtime_status()[0]
        model = find_default_model(self.config.ai_model_path or None) if ai_ok else None
        if not ai_ok:
            ai_line = 'AI 识别：本版本未包含 AI 模块，可直接人工核对或用传统候选检测。'
        elif model is None:
            ai_line = 'AI 识别：未加载元件模型（仍可仅识别丝印文字）。'
        else:
            ai_line = f'AI 识别：模型 {model.name}'
        box = QMessageBox(self)
        box.setWindowTitle('整板已进入核对')
        box.setIcon(QMessageBox.Icon.Information)
        box.setText(f'已建立整板工程（{result.keyframe_count} 个关键帧），现在可以人工核对/编辑。\n工程：{store.path}\n{ai_line}\n\n下一步：')
        ai_button = box.addButton('AI 识别', QMessageBox.ButtonRole.AcceptRole) if ai_ok else None
        detect_button = box.addButton('传统候选检测', QMessageBox.ButtonRole.ActionRole)
        box.addButton('直接人工核对', QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if ai_button is not None and clicked is ai_button:
            self.run_ai_recognition()
            return
        if clicked is detect_button:
            self.auto_detect()

    def open_scan_dialog(self) -> 'None':
        if not self._require_live('全图扫描（独立备用）'):
            return
        dialog = VideoScanDialog(self._scan_frame_provider, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            if dialog.result_image is not None:
                self._create_project_from_scan(dialog.result_image)

    def _scan_frame_provider(self) -> 'tuple[np.ndarray | None, float]':
        return self.last_frame, self.last_frame_timestamp

    def _create_project_from_scan(self, image: 'np.ndarray') -> 'None':
        if not self._maybe_save():
            return
        default_name = '扫描工程 ' + datetime.now().strftime('%Y%m%d-%H%M')
        name, ok = QInputDialog.getText(self, '新扫描工程', '工程名称：', text=default_name)
        if not ok or not name.strip():
            return
        default_path = default_project_dir() / f'{name.strip()}.pcbproj.json'
        path, _ = QFileDialog.getSaveFileName(self, '保存扫描工程', str(default_path), 'PCB AR 工程 (*.pcbproj.json)')
        if not path:
            return
        try:
            store = ProjectStore.create(path, name.strip(), image, mm_per_px=0.0)
            store.project.map_mode = 'full'
            store.project.notes = '由全图视频扫描生成。建议先标定 mm/px 并人工核对。'
            store.save()
        except Exception as exc:
            QMessageBox.warning(self, '创建扫描工程失败', str(exc))
        self._open_store(store)
        answer = QMessageBox.question(self, '扫描工程已创建', '是否立即对全局图运行自动候选检测，开始人工核对？', QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes)
        if answer == QMessageBox.StandardButton.Yes:
            self.auto_detect()

    def _toggle_labels(self, checked: 'bool') -> 'None':
        self.config.labels_all = bool(checked)
        self.overlay.set_labels_all(checked)
        if checked:
            self.statusBar().showMessage('显示全部元件的位号气泡。', 4000)
            return
        self.statusBar().showMessage('只显示选中元件的位号气泡（单击黄色框查看）。', 4000)

    def _toggle_expand_labels(self, checked: 'bool') -> 'None':
        self.config.expanded_labels = bool(checked)
        self.overlay.set_expanded_all(checked)
        if self._inline_open:
            self._position_inline_editor()

    def _toggle_overlay(self, checked: 'bool') -> 'None':
        self.overlay.set_overlay_visible(checked)
        if not checked:
            self.inline_editor.dismiss()
            self._inline_open = False

    def _on_view_changed(self, scale: 'float') -> 'None':
        self.zoom_status.setText(f'{scale * 100:.0f}%')
        self.overlay.refresh_geometry()
        if self._inline_open:
            self._position_inline_editor()

    def _set_source_status(self, text: 'str', color: 'str') -> 'None':
        self.source_status.setText(text)
        self.source_status.setStyleSheet(f'color: {color}; padding-left: 4px;')

    def _set_track_status(self, text: 'str', color: 'str') -> 'None':
        self.track_status.setText(text)
        self.track_status.setStyleSheet(f'color: {color};')

    def show_shortcuts(self) -> 'None':
        QMessageBox.information(self, '快捷键与推荐流程', '<b>推荐流程</b><br>1. 输入 → 演示/摄像头/视频文件，接入显微镜画面；<br>2. 「拍照建图」：稳定拍照 + 红色覆盖 + 重叠校验；<br>   需要时再用「全图扫描（独立备用）」生成整图；<br>3. 「标注核对」：调整 / 框选新增黄色框，点击气泡或右侧栏核对参数；<br>4. 「保存工程」，再用「AR模式」检验实时叠加效果，导出 BOM。<br><br><b>快捷键</b><br>Ctrl+O 打开 · Ctrl+S 保存 · Ctrl+D 演示 · Ctrl+M 拍照建图 · F6 AR模式<br>Ctrl+Shift+M 全图扫描（独立备用）<br>Ctrl+G 自动检测 · Ctrl+Shift+A 框选新增 · Ctrl+E 快速编辑<br>F3 标签 · F4 全部展开 · Ctrl+Enter 标记已核对 · Ctrl+Shift+N 下一待核对<br>Ctrl+Shift+Delete 删除<br>滚轮缩放 · 空白处左键拖动平移 · 双击气泡修改 3 个核心参数')

    def show_about(self) -> 'None':
        QMessageBox.about(self, '关于', f'<b>{APP_NAME_CN}</b><br>版本 {__version__}<br><br>面向显微镜/正上方相机的 PCB 元件 AR 标注与人工核对工具。<br>默认：轻量关键帧捕获 + 稀疏定位；增强：低分辨率全图周期校验。<br>技术栈：PyQt6 · OpenCV · NumPy<br><br>所有工程数据保存在本地；扫描建图与跟踪均在本机完成。')

    def _save_config(self, **updates) -> 'None':
        for key, value in updates.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
        try:
            self.config.save(self.config_path)
            return
        except Exception:
            logger.exception('保存应用配置失败')

    def _restore_window_state(self) -> 'None':
        restored = False
        if self.config.window_geometry:
            try:
                restored = bool(self.restoreGeometry(QByteArray.fromBase64(self.config.window_geometry.encode('ascii'))))
            except Exception:
                restored = False
        if not restored:
            fit_to_screen(self, 1420, 900)
        else:
            self._clamp_to_screen()
        if self.config.window_state:
            try:
                self.restoreState(QByteArray.fromBase64(self.config.window_state.encode('ascii')))
                return
            except Exception:
                pass

    def _clamp_to_screen(self) -> 'None':
        '''上次保存的窗口位置/大小可能来自更大的屏幕或更低的缩放：缩回当前屏幕可用区域内。'''

        if self.isMaximized() or self.isFullScreen():
            return
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return
        area = screen.availableGeometry()
        frame = self.frameGeometry()
        extra_w = max(0, frame.width() - self.width())
        extra_h = max(0, frame.height() - self.height())
        w = min(self.width(), area.width() - extra_w)
        h = min(self.height(), area.height() - extra_h)
        if (w, h) != (self.width(), self.height()):
            self.resize(w, h)
        x = min(max(frame.x(), area.x()), area.right() - w - extra_w + 1)
        y = min(max(frame.y(), area.y()), area.bottom() - h - extra_h + 1)
        self.move(max(area.x(), x), max(area.y(), y))

    def closeEvent(self, event) -> 'None':
        if not self._maybe_save():
            event.ignore()
            return
        self._closing = True
        self._save_config(window_geometry=bytes(self.saveGeometry().toBase64()).decode('ascii'), window_state=bytes(self.saveState().toBase64()).decode('ascii'), labels_all=self.action_labels.isChecked(), expanded_labels=self.action_expand_labels.isChecked())
        self.stop_live(clear=False)
        self._abort_ai(wait_ms=0)
        self._stop_live_ai()
        self._probe_gen += 1
        self._probe_pool.shutdown(wait=False, cancel_futures=True)
        pending = [t for t in self._ai_zombies if not t.isFinished()]
        for thread in pending:
            thread.wait(8000 if isinstance(thread, LiveWorker) else 2500)
        super().closeEvent(event)
        if any((not t.isFinished() for t in pending)):
            logger.warning('AI 线程未及时结束，强制退出进程')
            logging.shutdown()
            os._exit(0)

    def resizeEvent(self, event) -> 'None':
        super().resizeEvent(event)
        if self._inline_open:
            self._position_inline_editor()

    def showEvent(self, event) -> 'None':
        super().showEvent(event)
        if not getattr(self, '_shown_once', False):
            self._shown_once = True
            self.action_labels.setChecked(self.config.labels_all)
            self.action_expand_labels.setChecked(self.config.expanded_labels)
            self.overlay.set_labels_all(self.config.labels_all)
            self.overlay.set_expanded_all(self.config.expanded_labels)


# WARNING: Decompyle incomplete

"""Main Beam Eye Tracker PySide6 application window.

Preserves the dark Polish UI theme and tab architecture while routing all
camera and tracker access through ``CameraWorker``, persisting ``AppSettings``
via ``SettingsStore``, and exposing Etap 2/3 3D tracking, mount compensation,
5/9-point calibration + VOR, multi-monitor gaze overlay, OpenTrack UDP +
FreeTrack 2.0 SHM outputs, Win32 global hotkeys, performance profiles, and
system tray integration.
"""

from __future__ import annotations

import os
import time
from typing import Optional

from PySide6.QtCore import QEvent, Qt, QTimer, Slot
from PySide6.QtGui import (
    QAction,
    QColor,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSystemTrayIcon,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.config.i18n import tr
from app.config.mechanics_loader import MechanicsConfig, load_mechanics
from app.config.profiles import (
    BUILTIN_GAME_PROFILES,
    apply_game_profile,
    delete_custom_profile,
    get_custom_profile_name,
    list_builtin_profiles,
    save_custom_profile,
)
from app.config.settings_store import (
    SIXDOF_AXES,
    VALID_LANGUAGES,
    VALID_PERFORMANCE_PROFILES,
    VALID_TRACKER_BACKENDS,
    AppSettings,
    SettingsStore,
    default_hotkeys,
)
from app.core.calibration_math import apply_gaze_calibration
from app.core.models import CalibrationProfile, Pose6DoF
from app.core.privacy import SmartBlurController
from app.outputs.freetrack_shm import FreeTrackBroadcaster
from app.outputs.opentrack_udp import OpenTrackBroadcaster
from app.system.global_hotkeys import GlobalHotkeyManager
from app.system.mouse_warp import MouseGazeWarper
from app.tracking.camera_worker import CameraWorker, tracker_display_label
from app.ui.calibration_wizard import (
    CalibrationWizard,
    calibration_accuracy_pct,
    calibration_model_label,
    calibration_quality_label,
)
from app.ui.curve_editor import ResponseCurveEditorWidget
from app.ui.gaze_overlay import GazeOverlayWindow
from app.ui.smart_blur_overlay import SmartBlurOverlayWindow
from app.ui.widgets import HeadOrientationGizmo, VideoPreviewWidget


def _create_tray_icon() -> QIcon:
    """Render a crisp dark/violet/turquoise eye icon programmatically (no .ico dependency)."""
    size = 64
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing)

    # Dark circular backdrop with purple accent ring
    painter.setPen(QPen(QColor(120, 90, 230), 4))
    painter.setBrush(QColor(18, 19, 22))
    painter.drawEllipse(4, 4, size - 8, size - 8)

    # Turquoise iris ring
    painter.setPen(QPen(QColor(45, 212, 191), 3))
    painter.setBrush(QColor(45, 212, 191, 60))
    painter.drawEllipse(17, 17, size - 34, size - 34)

    # Dark pupil + white specular highlight
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(15, 23, 42))
    painter.drawEllipse(25, 25, 14, 14)
    painter.setBrush(QColor(255, 255, 255, 230))
    painter.drawEllipse(34, 24, 5, 5)

    painter.end()
    return QIcon(pix)


class BeamEyeTrackerApp(QMainWindow):
    """Main desktop application window for Beam Eye Tracker."""

    def __init__(
        self,
        screenshot_path: Optional[str] = None,
        video_path: Optional[str] = None,
        sim_mode: bool = False,
        settings_path: Optional[str] = None,
        tracker_backend: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.screenshot_path: Optional[str] = screenshot_path
        self.video_path: Optional[str] = video_path
        self.force_sim_mode: bool = bool(sim_mode)
        self._persist_allowed: bool = (
            screenshot_path is None or settings_path is not None
        )
        self._closed: bool = False
        self._really_quit: bool = False
        self._tray_notified: bool = False

        self.setWindowTitle("Beam Eye Tracker (Full Unlocked Edition)")
        self.resize(1120, 740)
        self._app_icon: QIcon = _create_tray_icon()
        self.setWindowIcon(self._app_icon)

        # Load decompiled mechanics constants and user settings
        self.mechanics: MechanicsConfig = load_mechanics()
        self.settings_store: SettingsStore = SettingsStore(
            path=settings_path,
            mechanics=self.mechanics,
        )
        self.settings: AppSettings = self.settings_store.load()

        # Optional CLI --tracker override
        if tracker_backend is not None:
            cleaned_backend = str(tracker_backend).strip().lower()
            if cleaned_backend in VALID_TRACKER_BACKENDS:
                self.settings.tracker_backend = cleaned_backend

        # Core Services (no cv2.VideoCapture on GUI thread!)
        self.broadcaster: OpenTrackBroadcaster = OpenTrackBroadcaster(
            host=self.settings.udp_host,
            port=self.settings.udp_port,
            enabled=self.settings.udp_enabled,
        )
        self.freetrack_broadcaster: FreeTrackBroadcaster = FreeTrackBroadcaster(
            enabled=self.settings.freetrack_enabled,
        )
        self.hotkey_manager: GlobalHotkeyManager = GlobalHotkeyManager(
            enabled=(self.screenshot_path is None),
            parent=self,
        )
        self.camera_worker: CameraWorker = CameraWorker(
            settings=self.settings,
            mechanics=self.mechanics,
            video_path=self.video_path,
            sim_mode=self.force_sim_mode,
        )
        self.gaze_overlay: GazeOverlayWindow = GazeOverlayWindow(
            screen_index=self.settings.overlay_screen_index,
            calibration_profile=self.settings.calibration,
            smoothing=self.settings.smoothing,
        )
        self.smart_blur_controller: SmartBlurController = SmartBlurController(
            enabled=(
                self.settings.smart_blur_enabled and self.screenshot_path is None
            ),
            away_delay_sec=self.settings.smart_blur_delay_sec,
            dim_intensity=self.settings.smart_blur_dim_intensity,
            away_yaw_deg=self.settings.smart_blur_away_yaw_deg,
        )
        self.smart_blur_overlay: SmartBlurOverlayWindow = SmartBlurOverlayWindow(
            screen_index=self.settings.overlay_screen_index,
            banner_text=tr("smart_blur_banner", self.settings.language),
        )
        self.mouse_warper: MouseGazeWarper = MouseGazeWarper(
            enabled=(
                self.settings.mouse_warp_enabled and self.screenshot_path is None
            ),
            min_warp_distance_px=float(self.settings.mouse_warp_min_distance_px),
            cooldown_sec=self.settings.mouse_warp_cooldown_sec,
        )

        # Runtime UI State
        self.is_tracking_paused: bool = False
        self.current_raw_pose: Pose6DoF = Pose6DoF()
        self.current_pose: Pose6DoF = Pose6DoF()
        self.active_tracker_backend: str = (
            "sim" if self.force_sim_mode else self.settings.tracker_backend
        )
        self.active_tracker_label: str = tracker_display_label(
            self.active_tracker_backend
        )
        self.last_processing_ms: float = 0.0
        self._last_ft_res: tuple[int, int] = (0, 0)
        self._screenshot_timer: Optional[QTimer] = None
        self._tray_hide_timer: QTimer = QTimer(self)
        self._tray_hide_timer.setSingleShot(True)
        self._tray_hide_timer.timeout.connect(self._hide_to_tray)
        self._local_shortcuts: dict[str, QShortcut] = {}
        self._hotkey_edits: dict[str, QKeySequenceEdit] = {}
        self._hotkey_status_labels: dict[str, QLabel] = {}
        self._axis_controls: dict[
            str, tuple[QCheckBox, QDoubleSpinBox, QCheckBox]
        ] = {}
        self.tray_icon: Optional[QSystemTrayIcon] = None
        self.tray_profiles_menu: Optional[QMenu] = None
        self.act_tray_show: Optional[QAction] = None
        self.act_tray_rec6: Optional[QAction] = None
        self.act_tray_rec_gaze: Optional[QAction] = None
        self.act_tray_pause: Optional[QAction] = None
        self.act_tray_overlay: Optional[QAction] = None
        self.act_tray_quit: Optional[QAction] = None

        self.apply_theme()
        self.init_ui()
        self.setup_hotkeys()
        self.setup_tray()
        self.retranslate_ui()
        self._sync_calibration_badges()
        self._refresh_tracker_badge()

        # Sync gaze overlay appearance and startup visibility (hidden in headless --screenshot mode)
        self.gaze_overlay.apply_settings(
            self.settings,
            allow_show=(self.screenshot_path is None),
        )

        # Connect Worker Signals
        self.camera_worker.frame_ready.connect(self.on_frame_received)
        self.camera_worker.camera_status.connect(self.on_camera_status)
        self.camera_worker.cameras_enumerated.connect(self.on_cameras_enumerated)
        self.camera_worker.recenter_applied.connect(self.on_recenter_applied)
        self.camera_worker.tracker_changed.connect(self.on_tracker_changed)
        self.camera_worker.start()

        # Enumerate physical cameras on worker thread (skip in --sim / --video mode)
        if not self.force_sim_mode and not self.video_path:
            self.camera_worker.request_enumerate_cameras()

        # Headless Screenshot Mode Handling
        if self.screenshot_path:
            self.setAttribute(Qt.WA_ShowWithoutActivating, True)
            self.setWindowFlags(
                self.windowFlags()
                | Qt.WindowDoesNotAcceptFocus
                | Qt.WindowStaysOnBottomHint
            )
            self._screenshot_timer = QTimer(self)
            self._screenshot_timer.setSingleShot(True)
            self._screenshot_timer.timeout.connect(self.perform_screenshot_and_exit)
            self._screenshot_timer.start(1800)

    def apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow {
                background-color: #121316;
            }
            QWidget {
                background-color: #121316;
                color: #e2e8f0;
                font-family: 'Segoe UI', Arial, sans-serif;
            }
            QTabWidget::pane {
                border: 1px solid #27272a;
                background-color: #16171b;
                border-radius: 8px;
            }
            QTabBar::tab {
                background-color: #18191d;
                color: #a1a1aa;
                padding: 10px 22px;
                font-size: 13px;
                font-weight: bold;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                margin-right: 4px;
            }
            QTabBar::tab:selected {
                background-color: #27272a;
                color: #ffffff;
                border-bottom: 3px solid #785ae6;
            }
            QGroupBox {
                border: 1px solid #27272a;
                border-radius: 8px;
                margin-top: 14px;
                padding-top: 14px;
                font-weight: bold;
                color: #ffffff;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 14px;
                padding: 0 6px;
                color: #785ae6;
            }
            QPushButton {
                background-color: #27272a;
                color: #ffffff;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: bold;
                border: 1px solid #3f3f46;
            }
            QPushButton:hover {
                background-color: #3f3f46;
                border-color: #785ae6;
            }
            QPushButton#PrimaryBtn {
                background-color: #785ae6;
                border: none;
                color: #ffffff;
            }
            QPushButton#PrimaryBtn:hover {
                background-color: #8c6ff0;
            }
            QSlider::groove:horizontal {
                height: 6px;
                background: #27272a;
                border-radius: 3px;
            }
            QSlider::sub-page:horizontal {
                background: #785ae6;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #ffffff;
                width: 16px;
                margin-top: -5px;
                margin-bottom: -5px;
                border-radius: 8px;
            }
            QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QKeySequenceEdit {
                background-color: #1f2024;
                border: 1px solid #3f3f46;
                border-radius: 6px;
                padding: 6px 12px;
                color: #ffffff;
            }
            QCheckBox {
                spacing: 8px;
                font-size: 13px;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border-radius: 4px;
                border: 1px solid #3f3f46;
                background-color: #1f2024;
            }
            QCheckBox::indicator:checked {
                background-color: #785ae6;
                border-color: #785ae6;
            }
            QScrollArea {
                background-color: transparent;
                border: none;
            }
            QScrollBar:vertical {
                background: #16171b;
                width: 8px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background: #3f3f46;
                min-height: 24px;
                border-radius: 4px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            """
        )

    def init_ui(self) -> None:
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        root_layout = QVBoxLayout(main_widget)
        root_layout.setContentsMargins(18, 14, 18, 14)
        root_layout.setSpacing(12)

        # Top Bar
        top_bar = QHBoxLayout()
        title_label = QLabel("BEAM EYE TRACKER")
        title_label.setStyleSheet(
            "font-size: 19px; font-weight: 900; letter-spacing: 1px; color: #ffffff;"
        )
        top_bar.addWidget(title_label)

        sub_label = QLabel("PRO GAMING & ACCESSIBILITY")
        sub_label.setStyleSheet(
            "font-size: 11px; font-weight: bold; color: #785ae6; padding-left: 8px;"
        )
        top_bar.addWidget(sub_label)

        top_bar.addStretch()

        # Active tracking engine + latency badge
        self.badge_tracker = QLabel()
        self.badge_tracker.setStyleSheet(
            "background-color: #1e1b4b; color: #c4b5fd; padding: 4px 10px; "
            "border-radius: 4px; font-weight: bold; font-size: 11px;"
        )
        top_bar.addWidget(self.badge_tracker)

        # Telemetry & Status Badges (FPS synced with AppSettings.fps)
        self.badge_fps = QLabel(f"FPS: {self.settings.fps}")
        self.badge_fps.setStyleSheet(
            "background-color: #1f2024; padding: 4px 10px; border-radius: 4px; font-size: 11px;"
        )
        top_bar.addWidget(self.badge_fps)

        self.badge_calib = QLabel("● NIESKALIBROWANO")
        self.badge_calib.setStyleSheet(
            "background-color: #451a03; color: #f59e0b; padding: 4px 10px; "
            "border-radius: 4px; font-weight: bold; font-size: 11px;"
        )
        top_bar.addWidget(self.badge_calib)

        self.btn_recenter = QPushButton("Wyśrodkuj (F12)")
        self.btn_recenter.clicked.connect(self.recenter_tracking)
        top_bar.addWidget(self.btn_recenter)

        self.btn_pause = QPushButton("Pauza (F11)")
        self.btn_pause.clicked.connect(self.toggle_pause)
        top_bar.addWidget(self.btn_pause)

        root_layout.addLayout(top_bar)

        # Primary Tabs: GENERAL and FEATURES
        self.nav_tabs = QTabWidget()
        root_layout.addWidget(self.nav_tabs, 1)

        # ---------------- Tab 1: GENERAL ----------------
        tab_general = QWidget()
        tab_gen_layout = QHBoxLayout(tab_general)
        tab_gen_layout.setContentsMargins(12, 12, 12, 12)
        tab_gen_layout.setSpacing(14)

        preview_box = QVBoxLayout()
        self.video_preview = VideoPreviewWidget()
        self.video_preview.draw_mesh = self.settings.show_mesh
        self.video_preview.draw_gaze_ray = self.settings.show_gaze_ray
        preview_box.addWidget(self.video_preview, 1)

        chk_box = QHBoxLayout()
        self.chk_mesh = QCheckBox("Rysuj Siatkę Twarzy (Mesh)")
        self.chk_mesh.setChecked(self.settings.show_mesh)
        self.chk_mesh.toggled.connect(self.on_show_mesh_toggled)
        chk_box.addWidget(self.chk_mesh)

        self.chk_gaze_ray = QCheckBox("Wektor Wzroku")
        self.chk_gaze_ray.setChecked(self.settings.show_gaze_ray)
        self.chk_gaze_ray.toggled.connect(self.on_show_gaze_ray_toggled)
        chk_box.addWidget(self.chk_gaze_ray)
        preview_box.addLayout(chk_box)

        tab_gen_layout.addLayout(preview_box, 6)

        # Right Column: Sub-Tabs
        self.gen_subtabs = QTabWidget()
        self.gen_subtabs.addTab(self.create_tracker_subtab(), "Tracker")
        self.gen_subtabs.addTab(self.create_camera_subtab(), "Kamera")
        self.gen_subtabs.addTab(self.create_general_subtab(), "Ogólne")
        self.gen_subtabs.addTab(self.create_performance_subtab(), "Wydajność")
        self.gen_subtabs.addTab(self.create_hotkeys_subtab(), "Klawisze")
        tab_gen_layout.addWidget(self.gen_subtabs, 4)

        self.nav_tabs.addTab(tab_general, "GENERAL")

        # ---------------- Tab 2: FEATURES ----------------
        tab_features = QWidget()
        tab_feat_layout = QHBoxLayout(tab_features)
        tab_feat_layout.setContentsMargins(12, 12, 12, 12)

        self.feat_subtabs = QTabWidget()
        self.feat_subtabs.addTab(self.create_ingame_subtab(), "Kamera w Grze (6DoF)")
        self.feat_subtabs.addTab(
            self.create_game_conn_subtab(), "Połączenie z Grą (UDP)"
        )
        self.feat_subtabs.addTab(self.create_overlay_subtab(), "Nakładka Wzroku")
        self.feat_subtabs.addTab(
            self.create_productivity_subtab(), "Produktywność i Prywatność"
        )
        tab_feat_layout.addWidget(self.feat_subtabs)

        self.nav_tabs.addTab(tab_features, "FEATURES")

        # Bottom Status Bar
        status_bar = QHBoxLayout()
        self.lbl_cam_status = QLabel("Kamera: Inicjalizacja...")
        self.lbl_cam_status.setStyleSheet("color: #a1a1aa; font-size: 12px;")
        status_bar.addWidget(self.lbl_cam_status)

        self.lbl_engine_status = QLabel()
        self.lbl_engine_status.setStyleSheet(
            "color: #c4b5fd; font-size: 12px; padding-left: 14px;"
        )
        status_bar.addWidget(self.lbl_engine_status)

        status_bar.addStretch()

        self.lbl_ft_bar_status = QLabel()
        self.lbl_ft_bar_status.setStyleSheet(
            "color: #a1a1aa; font-size: 12px; padding-right: 12px;"
        )
        status_bar.addWidget(self.lbl_ft_bar_status)

        self.lbl_udp_status = QLabel()
        self.lbl_udp_status.setStyleSheet(
            "color: #22c55e; font-size: 12px; font-weight: bold;"
        )
        self._refresh_udp_labels()
        self._refresh_freetrack_labels()
        status_bar.addWidget(self.lbl_udp_status)

        root_layout.addLayout(status_bar)

    # ---------------- Shared Screen Combo Helper ----------------

    def _populate_screen_combo(self, combo: QComboBox) -> None:
        combo.blockSignals(True)
        combo.clear()
        screens = QApplication.screens()
        if screens:
            for idx, scr in enumerate(screens):
                geo = scr.geometry()
                name = scr.name() or f"Monitor {idx + 1}"
                combo.addItem(
                    f"Ekran {idx + 1}: {name} ({geo.width()}x{geo.height()})", idx
                )
        else:
            combo.addItem("Ekran 1 (Domyślny)", 0)

        scr_idx = combo.findData(self.settings.overlay_screen_index)
        if scr_idx >= 0:
            combo.setCurrentIndex(scr_idx)
        combo.blockSignals(False)

    # ---------------- Subtabs Implementations ----------------

    def create_tracker_subtab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self.grp_engine = QGroupBox("Silnik Śledzenia 3D (6DoF & Tęczówki)")
        eng_layout = QHBoxLayout(self.grp_engine)
        eng_layout.setContentsMargins(10, 10, 10, 10)
        eng_layout.setSpacing(8)

        self.lbl_engine = QLabel("Backend AI:")
        eng_layout.addWidget(self.lbl_engine)
        self.cb_tracker_backend = QComboBox()
        self.cb_tracker_backend.addItem("MediaPipe 3D (Zalecany)", "mediapipe")
        self.cb_tracker_backend.addItem("Haar (Zapasowy)", "haar")
        backend_idx = self.cb_tracker_backend.findData(self.settings.tracker_backend)
        if backend_idx >= 0:
            self.cb_tracker_backend.setCurrentIndex(backend_idx)
        self.cb_tracker_backend.currentIndexChanged.connect(
            self.on_tracker_backend_selected
        )
        eng_layout.addWidget(self.cb_tracker_backend, 1)
        layout.addWidget(self.grp_engine)

        self.grp_calib = QGroupBox("Kalibracja Wzroku i Pozycji")
        calib_layout = QVBoxLayout(self.grp_calib)
        calib_layout.setContentsMargins(10, 10, 10, 10)
        calib_layout.setSpacing(8)

        self.lbl_calib_state = QLabel()
        self.lbl_calib_state.setWordWrap(True)
        self.lbl_calib_state.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        calib_layout.addWidget(self.lbl_calib_state)

        calib_grid = QGridLayout()
        calib_grid.setHorizontalSpacing(8)
        calib_grid.setVerticalSpacing(6)
        calib_grid.setColumnStretch(1, 1)

        self.lbl_calib_mode = QLabel("Tryb:")
        calib_grid.addWidget(self.lbl_calib_mode, 0, 0)
        self.cb_calib_points = QComboBox()
        self.cb_calib_points.addItem("9 punktów (Wysoka precyzja)", 9)
        self.cb_calib_points.addItem("5 punktów (Szybka)", 5)
        pts_idx = self.cb_calib_points.findData(self.settings.calibration_points)
        if pts_idx >= 0:
            self.cb_calib_points.setCurrentIndex(pts_idx)
        self.cb_calib_points.currentIndexChanged.connect(
            self.on_calibration_points_changed
        )
        calib_grid.addWidget(self.cb_calib_points, 0, 1)

        self.lbl_calib_monitor = QLabel("Monitor:")
        calib_grid.addWidget(self.lbl_calib_monitor, 1, 0)
        self.cb_calib_screen = QComboBox()
        self._populate_screen_combo(self.cb_calib_screen)
        self.cb_calib_screen.currentIndexChanged.connect(
            self.on_calib_screen_changed
        )
        calib_grid.addWidget(self.cb_calib_screen, 1, 1)
        calib_layout.addLayout(calib_grid)

        self.btn_start_calib = QPushButton("Rozpocznij Kalibrację Pełnoekranową")
        self.btn_start_calib.setObjectName("PrimaryBtn")
        self.btn_start_calib.clicked.connect(self.open_calibration_wizard)
        calib_layout.addWidget(self.btn_start_calib)

        layout.addWidget(self.grp_calib)

        self.grp_gizmo = QGroupBox("Orientacja Głowy (6DoF Live)")
        gizmo_layout = QHBoxLayout(self.grp_gizmo)
        gizmo_layout.setContentsMargins(10, 10, 10, 10)

        self.gizmo = HeadOrientationGizmo()
        gizmo_layout.addWidget(self.gizmo)

        self.lbl_telemetry = QLabel(
            "Yaw:   +0.0°\nPitch: +0.0°\nRoll:  +0.0°\n"
            "X:     +0.0 cm\nY:     +0.0 cm\nZ:     +0.0 cm"
        )
        self.lbl_telemetry.setStyleSheet(
            "font-family: monospace; font-size: 12px; color: #38bdf8;"
        )
        gizmo_layout.addWidget(self.lbl_telemetry, 1)

        layout.addWidget(self.grp_gizmo)
        layout.addStretch()

        scroll.setWidget(content)
        return scroll

    def create_camera_subtab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(12)

        self.grp_camera = QGroupBox("Ustawienia Urządzenia Kamery")
        g_layout = QVBoxLayout(self.grp_camera)

        self.lbl_camera_select = QLabel("Wybór Urządzenia Wideo:")
        g_layout.addWidget(self.lbl_camera_select)
        self.cb_cameras = QComboBox()
        if self.force_sim_mode:
            self.cb_cameras.addItem("Tryb symulacji (--sim)", -1)
        elif self.video_path:
            self.cb_cameras.addItem(
                f"Plik wideo: {os.path.basename(self.video_path)}", -1
            )
        else:
            self.cb_cameras.addItem("Wyszukiwanie kamer...", -1)
        self.cb_cameras.currentIndexChanged.connect(self.on_camera_selected)
        g_layout.addWidget(self.cb_cameras)

        self.btn_refresh_cams = QPushButton("Odśwież Listę Kamer")
        self.btn_refresh_cams.clicked.connect(self.request_camera_refresh)
        g_layout.addWidget(self.btn_refresh_cams)

        self.lbl_target_fps = QLabel("Rozdzielczość / Częstotliwość (FPS):")
        g_layout.addWidget(self.lbl_target_fps)
        self.cb_fps = QComboBox()
        self.cb_fps.addItem("60 FPS (Zalecane)", 60)
        self.cb_fps.addItem("30 FPS (Standard)", 30)
        fps_idx = self.cb_fps.findData(self.settings.fps)
        if fps_idx < 0:
            self.cb_fps.addItem(f"{self.settings.fps} FPS (Własne)", self.settings.fps)
            fps_idx = self.cb_fps.count() - 1
        self.cb_fps.setCurrentIndex(fps_idx)
        self.cb_fps.currentIndexChanged.connect(self.on_fps_changed)
        g_layout.addWidget(self.cb_fps)

        self.lbl_camera_pos = QLabel("Pozycja Kamery:")
        g_layout.addWidget(self.lbl_camera_pos)
        self.cb_cam_pos = QComboBox()
        self.cb_cam_pos.addItem("Na górze monitora (Góra / Top)", "top")
        self.cb_cam_pos.addItem("Na dole monitora (Dół / Bottom)", "bottom")
        self.cb_cam_pos.addItem("Po lewej stronie (Lewa / Left)", "left")
        self.cb_cam_pos.addItem("Po prawej stronie (Prawa / Right)", "right")
        pos_idx = self.cb_cam_pos.findData(self.settings.camera_position)
        if pos_idx >= 0:
            self.cb_cam_pos.setCurrentIndex(pos_idx)
        self.cb_cam_pos.currentIndexChanged.connect(self.on_camera_position_changed)
        g_layout.addWidget(self.cb_cam_pos)

        self.lbl_camera_tilt = QLabel("Kąt nachylenia kamery (Tilt):")
        g_layout.addWidget(self.lbl_camera_tilt)
        self.sld_tilt = QSlider(Qt.Horizontal)
        self.sld_tilt.setRange(-30, 30)
        self.sld_tilt.setValue(int(round(self.settings.camera_tilt_deg)))
        self.lbl_tilt_val = QLabel(f"{int(round(self.settings.camera_tilt_deg))}°")
        self.sld_tilt.valueChanged.connect(self.on_tilt_changed)
        t_box = QHBoxLayout()
        t_box.addWidget(self.sld_tilt)
        t_box.addWidget(self.lbl_tilt_val)
        g_layout.addLayout(t_box)

        self.chk_mirror = QCheckBox("Odbicie lustrzane podglądu (Mirror)")
        self.chk_mirror.setChecked(self.settings.mirror)
        self.chk_mirror.toggled.connect(self.on_mirror_toggled)
        g_layout.addWidget(self.chk_mirror)

        self.chk_test_mode = QCheckBox(
            "Włącz tryb testowy / symulację (jeśli brak kamerki)"
        )
        self.chk_test_mode.setChecked(self.force_sim_mode)
        self.chk_test_mode.toggled.connect(self.on_test_mode_toggled)
        g_layout.addWidget(self.chk_test_mode)

        layout.addWidget(self.grp_camera)
        layout.addStretch()
        return w

    def create_general_subtab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        self.grp_general_app = QGroupBox("Ustawienia Aplikacji")
        g_layout = QVBoxLayout(self.grp_general_app)
        g_layout.setSpacing(10)

        self.chk_tray = QCheckBox(
            "Minimalizuj do zasobnika systemowego (System Tray)"
        )
        self.chk_tray.setChecked(self.settings.minimize_to_tray)
        self.chk_tray.toggled.connect(self.on_minimize_to_tray_toggled)
        g_layout.addWidget(self.chk_tray)

        tray_hint = QLabel(
            "Po zminimalizowaniu aplikacja ukrywa podgląd wideo (oszczędność CPU), "
            "utrzymując pełne śledzenie 6DoF dla gier."
        )
        tray_hint.setWordWrap(True)
        tray_hint.setStyleSheet("color: #a1a1aa; font-size: 12px;")
        g_layout.addWidget(tray_hint)

        self.lbl_language = QLabel("Język interfejsu:")
        g_layout.addWidget(self.lbl_language)
        self.cb_lang = QComboBox()
        self.cb_lang.addItem("Polski (PL)", "pl")
        self.cb_lang.addItem("English (EN)", "en")
        lang_idx = self.cb_lang.findData(self.settings.language)
        if lang_idx >= 0:
            self.cb_lang.setCurrentIndex(lang_idx)
        self.cb_lang.currentIndexChanged.connect(self.on_language_changed)
        g_layout.addWidget(self.cb_lang)

        layout.addWidget(self.grp_general_app)
        layout.addStretch()
        return w

    def create_performance_subtab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        self.grp_perf = QGroupBox("Wydajność i Opóźnienia")
        g_layout = QVBoxLayout(self.grp_perf)
        g_layout.setSpacing(10)

        self.chk_low_lat = QCheckBox(
            "Tryb niskich opóźnień (Low Latency)"
        )
        self.chk_low_lat.setChecked(self.settings.low_latency_mode)
        self.chk_low_lat.toggled.connect(self.on_low_latency_toggled)
        g_layout.addWidget(self.chk_low_lat)

        self.lbl_perf_profile = QLabel("Profil wydajności:")
        g_layout.addWidget(self.lbl_perf_profile)
        self.cb_perf = QComboBox()
        self.cb_perf.addItem("Eco (640×480, co 2. klatka — oszczędność CPU)", "eco")
        self.cb_perf.addItem("Zbalansowany (720p, 30 FPS)", "balanced")
        self.cb_perf.addItem("Wysoka wydajność (Gaming — 720p, 60 FPS)", "gaming")
        perf_idx = self.cb_perf.findData(self.settings.performance_profile)
        if perf_idx >= 0:
            self.cb_perf.setCurrentIndex(perf_idx)
        self.cb_perf.currentIndexChanged.connect(
            self.on_performance_profile_changed
        )
        g_layout.addWidget(self.cb_perf)

        layout.addWidget(self.grp_perf)
        layout.addStretch()
        return w

    def create_hotkeys_subtab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        self.grp_hotkeys = QGroupBox("Globalne Skróty Klawiszowe (Windows)")
        v_layout = QVBoxLayout(self.grp_hotkeys)
        v_layout.setSpacing(10)

        g_layout = QGridLayout()
        g_layout.setHorizontalSpacing(8)
        g_layout.setVerticalSpacing(8)
        g_layout.setColumnStretch(1, 1)

        hotkey_rows = (
            ("recenter_6dof", "hk_recenter_6dof"),
            ("recenter_gaze", "hk_recenter_gaze"),
            ("toggle_pause", "hk_toggle_pause"),
            ("toggle_overlay", "hk_toggle_overlay"),
        )

        self._hotkey_edits = {}
        self._hotkey_status_labels = {}
        self._hotkey_caption_labels: dict[str, QLabel] = {}

        for row, (action_id, i18n_key) in enumerate(hotkey_rows):
            lbl_cap = QLabel(tr(i18n_key, self.settings.language))
            self._hotkey_caption_labels[action_id] = lbl_cap
            g_layout.addWidget(lbl_cap, row, 0)

            seq_edit = QKeySequenceEdit(
                QKeySequence(self.settings.hotkeys.get(action_id, ""))
            )
            if hasattr(seq_edit, "setMaximumSequenceLength"):
                seq_edit.setMaximumSequenceLength(1)
            seq_edit.keySequenceChanged.connect(
                lambda seq, aid=action_id: self.on_hotkey_edited(aid, seq)
            )
            self._hotkey_edits[action_id] = seq_edit
            g_layout.addWidget(seq_edit, row, 1)

            lbl_status = QLabel("—")
            lbl_status.setStyleSheet("font-size: 11px; color: #a1a1aa;")
            self._hotkey_status_labels[action_id] = lbl_status
            g_layout.addWidget(lbl_status, row, 2)

        v_layout.addLayout(g_layout)

        self.btn_reset_hk = QPushButton("Przywróć domyślne skróty")
        self.btn_reset_hk.clicked.connect(self.reset_default_hotkeys)
        v_layout.addWidget(self.btn_reset_hk)

        layout.addWidget(self.grp_hotkeys)
        layout.addStretch()
        return w

    def create_ingame_subtab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        # 1. Game Profiles Card (8 Built-in + Custom User Profiles)
        self.grp_presets = QGroupBox("Profile Gier (Predefiniowane i Własne)")
        preset_v = QVBoxLayout(self.grp_presets)
        preset_v.setSpacing(8)

        prof_row = QHBoxLayout()
        prof_row.setSpacing(8)
        self.lbl_select_profile = QLabel("Profil gry:")
        prof_row.addWidget(self.lbl_select_profile)

        self.cb_game_profile = QComboBox()
        self.cb_game_profile.currentIndexChanged.connect(
            self.on_game_profile_selection_changed
        )
        prof_row.addWidget(self.cb_game_profile, 1)
        preset_v.addLayout(prof_row)

        self.lbl_profile_desc = QLabel()
        self.lbl_profile_desc.setWordWrap(True)
        self.lbl_profile_desc.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Minimum
        )
        self.lbl_profile_desc.setStyleSheet(
            "color: #a1a1aa; font-size: 12px; background-color: #18191e; "
            "border: 1px solid #27272a; border-radius: 6px; padding: 8px 10px;"
        )
        preset_v.addWidget(self.lbl_profile_desc)

        preset_btns = QHBoxLayout()
        preset_btns.setSpacing(8)

        self.btn_profile_apply = QPushButton("Zastosuj profil")
        self.btn_profile_apply.setObjectName("PrimaryBtn")
        self.btn_profile_apply.clicked.connect(self.on_apply_selected_profile)
        preset_btns.addWidget(self.btn_profile_apply)

        self.btn_profile_save_custom = QPushButton("Zapisz jako własny...")
        self.btn_profile_save_custom.clicked.connect(self.on_save_custom_profile)
        preset_btns.addWidget(self.btn_profile_save_custom)

        self.btn_profile_delete_custom = QPushButton("Usuń własny")
        self.btn_profile_delete_custom.clicked.connect(
            self.on_delete_custom_profile
        )
        preset_btns.addWidget(self.btn_profile_delete_custom)

        preset_v.addLayout(preset_btns)
        self._populate_game_profiles(preserve_selected=False)

        layout.addWidget(self.grp_presets)

        # 2. Gaze-Assisted 6DoF (Extended View)
        self.grp_ext = QGroupBox("Gaze-Assisted 6DoF (Extended View — Oczy + Głowa)")
        ext_layout = QVBoxLayout(self.grp_ext)
        ext_layout.setSpacing(8)

        self.chk_gaze_assist = QCheckBox(
            "Domieszaj ruch oczu do kamery w grze (Extended View)"
        )
        self.chk_gaze_assist.setChecked(self.settings.gaze_assisted_6dof)
        self.chk_gaze_assist.toggled.connect(self.on_gaze_assist_toggled)
        ext_layout.addWidget(self.chk_gaze_assist)

        self.lbl_ga_strength_title = QLabel("Siła domieszania oczu:")
        ext_layout.addWidget(self.lbl_ga_strength_title)
        ga_str_pct = max(
            0, min(100, int(round(self.settings.gaze_assist_strength * 100)))
        )
        self.sld_ga_strength = QSlider(Qt.Horizontal)
        self.sld_ga_strength.setRange(0, 100)
        self.sld_ga_strength.setValue(ga_str_pct)
        self.lbl_ga_strength = QLabel(f"{ga_str_pct}%")
        self.sld_ga_strength.valueChanged.connect(
            self.on_gaze_assist_strength_changed
        )
        ga_b1 = QHBoxLayout()
        ga_b1.addWidget(self.sld_ga_strength)
        ga_b1.addWidget(self.lbl_ga_strength)
        ext_layout.addLayout(ga_b1)

        self.lbl_ga_deadzone_title = QLabel("Martwa strefa środka:")
        ext_layout.addWidget(self.lbl_ga_deadzone_title)
        ga_dz_pct = max(
            0, min(35, int(round(self.settings.gaze_assist_deadzone * 100)))
        )
        self.sld_ga_deadzone = QSlider(Qt.Horizontal)
        self.sld_ga_deadzone.setRange(0, 35)
        self.sld_ga_deadzone.setValue(ga_dz_pct)
        self.lbl_ga_deadzone = QLabel(f"{ga_dz_pct}%")
        self.sld_ga_deadzone.valueChanged.connect(
            self.on_gaze_assist_deadzone_changed
        )
        ga_b2 = QHBoxLayout()
        ga_b2.addWidget(self.sld_ga_deadzone)
        ga_b2.addWidget(self.lbl_ga_deadzone)
        ext_layout.addLayout(ga_b2)

        self.lbl_ga_max_yaw_title = QLabel("Maks. obrót Yaw oczami:")
        ext_layout.addWidget(self.lbl_ga_max_yaw_title)
        ga_yaw_deg = max(
            0, min(45, int(round(self.settings.gaze_assist_max_yaw_deg)))
        )
        self.sld_ga_max_yaw = QSlider(Qt.Horizontal)
        self.sld_ga_max_yaw.setRange(0, 45)
        self.sld_ga_max_yaw.setValue(ga_yaw_deg)
        self.lbl_ga_max_yaw = QLabel(f"{ga_yaw_deg}°")
        self.sld_ga_max_yaw.valueChanged.connect(
            self.on_gaze_assist_max_yaw_changed
        )
        ga_b3 = QHBoxLayout()
        ga_b3.addWidget(self.sld_ga_max_yaw)
        ga_b3.addWidget(self.lbl_ga_max_yaw)
        ext_layout.addLayout(ga_b3)

        self.lbl_ga_max_pitch_title = QLabel("Maks. pochylenie Pitch oczami:")
        ext_layout.addWidget(self.lbl_ga_max_pitch_title)
        ga_pitch_deg = max(
            0, min(30, int(round(self.settings.gaze_assist_max_pitch_deg)))
        )
        self.sld_ga_max_pitch = QSlider(Qt.Horizontal)
        self.sld_ga_max_pitch.setRange(0, 30)
        self.sld_ga_max_pitch.setValue(ga_pitch_deg)
        self.lbl_ga_max_pitch = QLabel(f"{ga_pitch_deg}°")
        self.sld_ga_max_pitch.valueChanged.connect(
            self.on_gaze_assist_max_pitch_changed
        )
        ga_b4 = QHBoxLayout()
        ga_b4.addWidget(self.sld_ga_max_pitch)
        ga_b4.addWidget(self.lbl_ga_max_pitch)
        ext_layout.addLayout(ga_b4)

        layout.addWidget(self.grp_ext)

        # 3. Sensitivity & Response Curves
        self.grp_basic_6dof = QGroupBox(
            f"Czułość i Nieliniowe Krzywe Reakcji "
            f"(Limity: ±{self.mechanics.head_yaw_max_output:.0f}° / "
            f"±{self.mechanics.head_pitch_max_output:.0f}° / "
            f"±{self.mechanics.head_roll_max_output:.0f}°)"
        )
        g_layout = QVBoxLayout(self.grp_basic_6dof)

        self.lbl_head_sens_title = QLabel("Czułość głowy:")
        g_layout.addWidget(self.lbl_head_sens_title)
        self.sld_h_sens = QSlider(Qt.Horizontal)
        self.sld_h_sens.setRange(20, 250)
        self.sld_h_sens.setValue(int(round(self.settings.head_sensitivity * 100)))
        self.lbl_h_sens = QLabel(f"{self.settings.head_sensitivity:.2f}x")
        self.sld_h_sens.valueChanged.connect(self.on_head_sensitivity_changed)
        b1 = QHBoxLayout()
        b1.addWidget(self.sld_h_sens)
        b1.addWidget(self.lbl_h_sens)
        g_layout.addLayout(b1)

        self.lbl_eye_sens_title = QLabel("Czułość oczu:")
        g_layout.addWidget(self.lbl_eye_sens_title)
        self.sld_e_sens = QSlider(Qt.Horizontal)
        self.sld_e_sens.setRange(20, 250)
        self.sld_e_sens.setValue(int(round(self.settings.eye_sensitivity * 100)))
        self.lbl_e_sens = QLabel(f"{self.settings.eye_sensitivity:.2f}x")
        self.sld_e_sens.valueChanged.connect(self.on_eye_sensitivity_changed)
        b2 = QHBoxLayout()
        b2.addWidget(self.sld_e_sens)
        b2.addWidget(self.lbl_e_sens)
        g_layout.addLayout(b2)

        self.lbl_dz_title = QLabel("Strefa martwa obrotu:")
        g_layout.addWidget(self.lbl_dz_title)
        self.sld_dz = QSlider(Qt.Horizontal)
        self.sld_dz.setRange(0, 100)
        self.sld_dz.setValue(int(round(self.settings.deadzone_rot * 10)))
        self.lbl_dz = QLabel(f"{self.settings.deadzone_rot:.1f}°")
        self.sld_dz.valueChanged.connect(self.on_deadzone_changed)
        b3 = QHBoxLayout()
        b3.addWidget(self.sld_dz)
        b3.addWidget(self.lbl_dz)
        g_layout.addLayout(b3)

        self.lbl_smooth_title = QLabel("Wygładzanie filtru:")
        g_layout.addWidget(self.lbl_smooth_title)
        self.sld_smooth = QSlider(Qt.Horizontal)
        self.sld_smooth.setRange(0, 100)
        self.sld_smooth.setValue(int(round(self.settings.smoothing * 100)))
        self.lbl_smooth = QLabel(f"{int(round(self.settings.smoothing * 100))}%")
        self.sld_smooth.valueChanged.connect(self.on_smoothing_changed)
        b4 = QHBoxLayout()
        b4.addWidget(self.sld_smooth)
        b4.addWidget(self.lbl_smooth)
        g_layout.addLayout(b4)

        layout.addWidget(self.grp_basic_6dof)

        # 4. Interactive Response Curve Editor (6DoF)
        lang = self.settings.language
        self.grp_curve_editor = QGroupBox(tr("grp_curve_editor", lang))
        curve_v = QVBoxLayout(self.grp_curve_editor)
        curve_v.setSpacing(8)

        curve_hdr = QHBoxLayout()
        curve_hdr.setSpacing(8)

        self.lbl_curve_axis = QLabel(tr("lbl_curve_axis", lang))
        curve_hdr.addWidget(self.lbl_curve_axis)

        self.cb_curve_axis = QComboBox()
        for label_txt, axis_key in (
            ("Yaw", "yaw"),
            ("Pitch", "pitch"),
            ("Roll", "roll"),
            ("X", "x"),
            ("Y", "y"),
            ("Z", "z"),
        ):
            self.cb_curve_axis.addItem(label_txt, axis_key)
        self.cb_curve_axis.currentIndexChanged.connect(self.on_curve_axis_changed)
        curve_hdr.addWidget(self.cb_curve_axis)

        self.lbl_curve_mode = QLabel()
        self.lbl_curve_mode.setAlignment(Qt.AlignCenter)
        curve_hdr.addWidget(self.lbl_curve_mode)

        curve_hdr.addStretch()

        self.btn_curve_reset = QPushButton(tr("btn_curve_reset", lang))
        self.btn_curve_reset.clicked.connect(self.on_reset_curve)
        curve_hdr.addWidget(self.btn_curve_reset)

        curve_v.addLayout(curve_hdr)

        self.curve_editor = ResponseCurveEditorWidget()
        self.curve_editor.curve_changed.connect(self.on_curve_edited)
        curve_v.addWidget(self.curve_editor)

        self.lbl_curve_hint = QLabel(tr("lbl_curve_hint", lang))
        self.lbl_curve_hint.setWordWrap(True)
        self.lbl_curve_hint.setStyleSheet("color: #a1a1aa; font-size: 11px;")
        curve_v.addWidget(self.lbl_curve_hint)

        layout.addWidget(self.grp_curve_editor)

        # 5. Per-Axis 6DoF Tuning Grid
        self.grp_axes = QGroupBox("Regulacja poszczególnych osi (6DoF)")
        axis_grid = QGridLayout(self.grp_axes)
        axis_grid.setHorizontalSpacing(12)
        axis_grid.setVerticalSpacing(6)
        axis_grid.setColumnStretch(1, 1)

        self.lbl_col_axis_en = QLabel("<b>Włącz</b>")
        self.lbl_col_axis_name = QLabel("<b>Oś</b>")
        self.lbl_col_axis_scale = QLabel("<b>Skala</b>")
        self.lbl_col_axis_inv = QLabel("<b>Odwróć</b>")
        axis_grid.addWidget(self.lbl_col_axis_en, 0, 0)
        axis_grid.addWidget(self.lbl_col_axis_name, 0, 1)
        axis_grid.addWidget(self.lbl_col_axis_scale, 0, 2)
        axis_grid.addWidget(self.lbl_col_axis_inv, 0, 3)

        axis_labels = {
            "yaw": "Yaw (Lewo / Prawo)",
            "pitch": "Pitch (Góra / Dół)",
            "roll": "Roll (Przechył)",
            "x": "X (Przesuw bok)",
            "y": "Y (Góra / Dół)",
            "z": "Z (Zbliżenie)",
        }

        self._axis_controls = {}
        for row_idx, axis in enumerate(SIXDOF_AXES, start=1):
            cfg = self.settings.axis_configs[axis]
            chk_en = QCheckBox("")
            chk_en.setChecked(cfg.enabled)
            chk_en.toggled.connect(
                lambda _v, ax=axis: self.on_axis_config_changed(ax)
            )
            axis_grid.addWidget(chk_en, row_idx, 0)

            axis_grid.addWidget(QLabel(axis_labels.get(axis, axis.upper())), row_idx, 1)

            spin_scale = QDoubleSpinBox()
            spin_scale.setRange(0.0, 3.0)
            spin_scale.setSingleStep(0.05)
            spin_scale.setDecimals(2)
            spin_scale.setSuffix("×")
            spin_scale.setValue(cfg.scale)
            spin_scale.valueChanged.connect(
                lambda _v, ax=axis: self.on_axis_config_changed(ax)
            )
            axis_grid.addWidget(spin_scale, row_idx, 2)

            chk_inv = QCheckBox("Odwróć")
            chk_inv.setChecked(cfg.invert)
            chk_inv.toggled.connect(
                lambda _v, ax=axis: self.on_axis_config_changed(ax)
            )
            axis_grid.addWidget(chk_inv, row_idx, 3)

            self._axis_controls[axis] = (chk_en, spin_scale, chk_inv)

        layout.addWidget(self.grp_axes)
        layout.addStretch()

        self._refresh_curve_editor()

        scroll.setWidget(content)
        return scroll

    def create_game_conn_subtab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        self.grp_game_conn = QGroupBox("OpenTrack UDP (Sieć lokalna)")
        g_layout = QVBoxLayout(self.grp_game_conn)
        g_layout.setSpacing(10)

        self.chk_udp_enable = QCheckBox(
            "Włącz nadawanie OpenTrack UDP Socket (6DoF <6d)"
        )
        self.chk_udp_enable.setChecked(self.settings.udp_enabled)
        self.chk_udp_enable.toggled.connect(self.on_udp_enabled_toggled)
        g_layout.addWidget(self.chk_udp_enable)

        endpoint_grid = QGridLayout()
        self.lbl_udp_host = QLabel("Host docelowy (IP):")
        endpoint_grid.addWidget(self.lbl_udp_host, 0, 0)
        self.edit_udp_host = QLineEdit(self.settings.udp_host)
        self.edit_udp_host.setPlaceholderText("127.0.0.1")
        self.edit_udp_host.editingFinished.connect(self.on_udp_endpoint_changed)
        endpoint_grid.addWidget(self.edit_udp_host, 0, 1)

        self.lbl_udp_port = QLabel("Port UDP:")
        endpoint_grid.addWidget(self.lbl_udp_port, 1, 0)
        self.spin_udp_port = QSpinBox()
        self.spin_udp_port.setRange(1, 65535)
        self.spin_udp_port.setValue(self.settings.udp_port)
        self.spin_udp_port.valueChanged.connect(self.on_udp_endpoint_changed)
        endpoint_grid.addWidget(self.spin_udp_port, 1, 1)

        self.lbl_lost_face = QLabel("Zachowanie przy utracie twarzy:")
        endpoint_grid.addWidget(self.lbl_lost_face, 2, 0)
        self.cb_lost_face_mode = QComboBox()
        self.cb_lost_face_mode.addItem("Utrzymaj ostatnią pozycję (Hold)", "hold")
        self.cb_lost_face_mode.addItem("Wyśrodkuj do zera (Center)", "center")
        lost_idx = self.cb_lost_face_mode.findData(self.settings.lost_face_mode)
        if lost_idx >= 0:
            self.cb_lost_face_mode.setCurrentIndex(lost_idx)
        self.cb_lost_face_mode.currentIndexChanged.connect(
            self.on_lost_face_mode_changed
        )
        endpoint_grid.addWidget(self.cb_lost_face_mode, 2, 1)

        g_layout.addLayout(endpoint_grid)

        self.chk_ft = QCheckBox(
            "Emulacja FreeTrack 2.0 / TrackIR (FT_SharedMem)"
        )
        self.chk_ft.setChecked(self.settings.freetrack_enabled)
        self.chk_ft.toggled.connect(self.on_freetrack_toggled)
        g_layout.addWidget(self.chk_ft)

        self.lbl_ft_status = QLabel()
        self.lbl_ft_status.setStyleSheet("font-size: 12px; font-weight: bold;")
        g_layout.addWidget(self.lbl_ft_status)

        self.lbl_udp_counter = QLabel(
            "Wysłano pakietów UDP: 0 | Format: 48 bajtów Little-Endian (6 x double)"
        )
        self.lbl_udp_counter.setStyleSheet(
            "color: #38bdf8; font-size: 13px; font-weight: bold;"
        )
        g_layout.addWidget(self.lbl_udp_counter)

        layout.addWidget(self.grp_game_conn)
        layout.addStretch()
        return w

    def create_overlay_subtab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(8, 8, 8, 8)

        self.grp_overlay = QGroupBox("Wygląd i Zachowanie Nakładki")
        g_layout = QVBoxLayout(self.grp_overlay)
        g_layout.setSpacing(10)

        self.chk_ov_show = QCheckBox("Wyświetlaj nakładkę wzroku na pulpicie (F10)")
        self.chk_ov_show.setChecked(self.settings.overlay_enabled)
        self.chk_ov_show.toggled.connect(self.set_overlay_enabled)
        g_layout.addWidget(self.chk_ov_show)

        self.chk_ov_obs = QCheckBox(
            "Ukryj nakładkę w OBS / przechwytywaniu ekranu (Windows)"
        )
        self.chk_ov_obs.setChecked(self.settings.overlay_hide_from_capture)
        self.chk_ov_obs.toggled.connect(self.on_overlay_hide_capture_toggled)
        g_layout.addWidget(self.chk_ov_obs)

        self.lbl_ov_monitor = QLabel("Monitor nakładki:")
        g_layout.addWidget(self.lbl_ov_monitor)
        self.cb_overlay_screen = QComboBox()
        self._populate_screen_combo(self.cb_overlay_screen)
        self.cb_overlay_screen.currentIndexChanged.connect(
            self.on_overlay_screen_changed
        )
        g_layout.addWidget(self.cb_overlay_screen)

        color_row = QHBoxLayout()
        self.lbl_ov_color_swatch = QLabel()
        self.lbl_ov_color_swatch.setFixedSize(28, 22)
        self._refresh_overlay_color_swatch()
        color_row.addWidget(self.lbl_ov_color_swatch)

        self.btn_ov_color = QPushButton("Kolor bańki wzroku (RGB)...")
        self.btn_ov_color.clicked.connect(self.on_pick_overlay_color)
        color_row.addWidget(self.btn_ov_color, 1)
        g_layout.addLayout(color_row)

        self.lbl_ov_radius_title = QLabel("Promień bańki:")
        g_layout.addWidget(self.lbl_ov_radius_title)
        self.sld_r = QSlider(Qt.Horizontal)
        self.sld_r.setRange(15, 120)
        self.sld_r.setValue(self.settings.overlay_radius)
        self.lbl_r = QLabel(f"{self.settings.overlay_radius} px")
        self.sld_r.valueChanged.connect(self.on_overlay_radius_changed)
        r_box = QHBoxLayout()
        r_box.addWidget(self.sld_r)
        r_box.addWidget(self.lbl_r)
        g_layout.addLayout(r_box)

        self.lbl_ov_alpha_title = QLabel("Przezroczystość:")
        g_layout.addWidget(self.lbl_ov_alpha_title)
        self.sld_a = QSlider(Qt.Horizontal)
        self.sld_a.setRange(30, 255)
        self.sld_a.setValue(self.settings.overlay_alpha)
        self.lbl_a = QLabel(f"{self.settings.overlay_alpha} / 255")
        self.sld_a.valueChanged.connect(self.on_overlay_alpha_changed)
        a_box = QHBoxLayout()
        a_box.addWidget(self.sld_a)
        a_box.addWidget(self.lbl_a)
        g_layout.addLayout(a_box)

        self.lbl_ov_smooth_title = QLabel(
            "Stabilność i Płynność Nakładki (Blokada Fiksacji):"
        )
        g_layout.addWidget(self.lbl_ov_smooth_title)
        smooth_pct = int(round(self.settings.smoothing * 100))
        self.sld_ov_smooth = QSlider(Qt.Horizontal)
        self.sld_ov_smooth.setRange(0, 100)
        self.sld_ov_smooth.setValue(smooth_pct)
        self.lbl_ov_smooth = QLabel(f"{smooth_pct}%")
        self.sld_ov_smooth.valueChanged.connect(self.on_smoothing_changed)
        s_box = QHBoxLayout()
        s_box.addWidget(self.sld_ov_smooth)
        s_box.addWidget(self.lbl_ov_smooth)
        g_layout.addLayout(s_box)

        self.lbl_vor_yaw_title = QLabel("Kompensacja głowy VOR — Poziom (Yaw):")
        g_layout.addWidget(self.lbl_vor_yaw_title)
        vor_x_pct = max(
            0,
            min(
                350,
                int(round(self.settings.calibration.effective_head_comp_gain_x() * 100)),
            ),
        )
        self.sld_vor_gain_x = QSlider(Qt.Horizontal)
        self.sld_vor_gain_x.setRange(0, 350)
        self.sld_vor_gain_x.setValue(vor_x_pct)
        self.lbl_vor_gain_x = QLabel(f"{vor_x_pct}%")
        self.sld_vor_gain_x.valueChanged.connect(self.on_vor_gain_x_changed)
        vx_box = QHBoxLayout()
        vx_box.addWidget(self.sld_vor_gain_x)
        vx_box.addWidget(self.lbl_vor_gain_x)
        g_layout.addLayout(vx_box)

        self.lbl_vor_pitch_title = QLabel("Kompensacja głowy VOR — Pion (Pitch):")
        g_layout.addWidget(self.lbl_vor_pitch_title)
        vor_y_pct = max(
            0,
            min(
                350,
                int(round(self.settings.calibration.effective_head_comp_gain_y() * 100)),
            ),
        )
        self.sld_vor_gain_y = QSlider(Qt.Horizontal)
        self.sld_vor_gain_y.setRange(0, 350)
        self.sld_vor_gain_y.setValue(vor_y_pct)
        self.lbl_vor_gain_y = QLabel(f"{vor_y_pct}%")
        self.sld_vor_gain_y.valueChanged.connect(self.on_vor_gain_y_changed)
        vy_box = QHBoxLayout()
        vy_box.addWidget(self.sld_vor_gain_y)
        vy_box.addWidget(self.lbl_vor_gain_y)
        g_layout.addLayout(vy_box)

        gaze_hint = QLabel(
            "Patrz w środek monitora i kliknij, aby skorygować przesunięcie:"
        )
        gaze_hint.setStyleSheet("color: #a1a1aa; font-size: 12px; padding-top: 6px;")
        gaze_hint.setWordWrap(True)
        g_layout.addWidget(gaze_hint)

        recenter_row = QHBoxLayout()
        self.btn_recenter_gaze = QPushButton("Wyśrodkuj wzrok (Shift+F12)")
        self.btn_recenter_gaze.clicked.connect(self.recenter_gaze_center)
        recenter_row.addWidget(self.btn_recenter_gaze)

        self.btn_reset_gaze_offset = QPushButton("Resetuj korektę")
        self.btn_reset_gaze_offset.clicked.connect(self.reset_gaze_offset)
        recenter_row.addWidget(self.btn_reset_gaze_offset)
        g_layout.addLayout(recenter_row)

        self.lbl_gaze_offset = QLabel()
        self.lbl_gaze_offset.setStyleSheet("color: #38bdf8; font-size: 12px;")
        self._refresh_gaze_offset_label()
        g_layout.addWidget(self.lbl_gaze_offset)

        layout.addWidget(self.grp_overlay)
        layout.addStretch()

        scroll.setWidget(content)
        return scroll

    def create_productivity_subtab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(12)

        # 1. Mouse Gaze Warp
        self.grp_mouse_warp = QGroupBox("Mouse Gaze Warp (Skok kursora myszy)")
        w_layout = QVBoxLayout(self.grp_mouse_warp)
        w_layout.setSpacing(8)

        self.chk_warp = QCheckBox(
            "Włącz Mouse Gaze Warp (skok kursora do miejsca wzroku po ruchu myszą)"
        )
        self.chk_warp.setChecked(self.settings.mouse_warp_enabled)
        self.chk_warp.toggled.connect(self.on_mouse_warp_toggled)
        w_layout.addWidget(self.chk_warp)

        self.lbl_warp_dist_title = QLabel("Min. dystans skoku kursora:")
        w_layout.addWidget(self.lbl_warp_dist_title)
        self.sld_warp_dist = QSlider(Qt.Horizontal)
        self.sld_warp_dist.setRange(40, 600)
        self.sld_warp_dist.setValue(self.settings.mouse_warp_min_distance_px)
        self.lbl_warp_dist_val = QLabel(
            f"{self.settings.mouse_warp_min_distance_px} px"
        )
        self.sld_warp_dist.valueChanged.connect(self.on_mouse_warp_dist_changed)
        wd_box = QHBoxLayout()
        wd_box.addWidget(self.sld_warp_dist)
        wd_box.addWidget(self.lbl_warp_dist_val)
        w_layout.addLayout(wd_box)

        self.lbl_warp_cooldown_title = QLabel("Odstęp (cooldown):")
        w_layout.addWidget(self.lbl_warp_cooldown_title)
        cd_tenths = max(
            1, min(30, int(round(self.settings.mouse_warp_cooldown_sec * 10)))
        )
        self.sld_warp_cooldown = QSlider(Qt.Horizontal)
        self.sld_warp_cooldown.setRange(1, 30)
        self.sld_warp_cooldown.setValue(cd_tenths)
        self.lbl_warp_cooldown_val = QLabel(f"{cd_tenths / 10.0:.1f} s")
        self.sld_warp_cooldown.valueChanged.connect(
            self.on_mouse_warp_cooldown_changed
        )
        wc_box = QHBoxLayout()
        wc_box.addWidget(self.sld_warp_cooldown)
        wc_box.addWidget(self.lbl_warp_cooldown_val)
        w_layout.addLayout(wc_box)

        layout.addWidget(self.grp_mouse_warp)

        # 2. SmartBlur Privacy Veil
        self.grp_smart_blur = QGroupBox("SmartBlur — Ochrona Prywatności Ekranu")
        b_layout = QVBoxLayout(self.grp_smart_blur)
        b_layout.setSpacing(8)

        self.chk_blur = QCheckBox(
            "Włącz SmartBlur (przyciemnienie ekranu gdy odwrócisz wzrok)"
        )
        self.chk_blur.setChecked(self.settings.smart_blur_enabled)
        self.chk_blur.toggled.connect(self.on_smart_blur_toggled)
        b_layout.addWidget(self.chk_blur)

        self.lbl_blur_delay_title = QLabel("Opóźnienie aktywacji:")
        b_layout.addWidget(self.lbl_blur_delay_title)
        delay_tenths = max(
            2, min(50, int(round(self.settings.smart_blur_delay_sec * 10)))
        )
        self.sld_blur_delay = QSlider(Qt.Horizontal)
        self.sld_blur_delay.setRange(2, 50)
        self.sld_blur_delay.setValue(delay_tenths)
        self.lbl_blur_delay_val = QLabel(f"{delay_tenths / 10.0:.1f} s")
        self.sld_blur_delay.valueChanged.connect(self.on_smart_blur_delay_changed)
        bd_box = QHBoxLayout()
        bd_box.addWidget(self.sld_blur_delay)
        bd_box.addWidget(self.lbl_blur_delay_val)
        b_layout.addLayout(bd_box)

        self.lbl_blur_dim_title = QLabel("Poziom przyciemnienia:")
        b_layout.addWidget(self.lbl_blur_dim_title)
        dim_pct = max(
            10, min(95, int(round(self.settings.smart_blur_dim_intensity * 100)))
        )
        self.sld_blur_dim = QSlider(Qt.Horizontal)
        self.sld_blur_dim.setRange(10, 95)
        self.sld_blur_dim.setValue(dim_pct)
        self.lbl_blur_dim_val = QLabel(f"{dim_pct}%")
        self.sld_blur_dim.valueChanged.connect(self.on_smart_blur_dim_changed)
        bi_box = QHBoxLayout()
        bi_box.addWidget(self.sld_blur_dim)
        bi_box.addWidget(self.lbl_blur_dim_val)
        b_layout.addLayout(bi_box)

        self.lbl_blur_yaw_title = QLabel("Kąt odwrócenia głowy:")
        b_layout.addWidget(self.lbl_blur_yaw_title)
        yaw_deg = max(
            15, min(65, int(round(self.settings.smart_blur_away_yaw_deg)))
        )
        self.sld_blur_yaw = QSlider(Qt.Horizontal)
        self.sld_blur_yaw.setRange(15, 65)
        self.sld_blur_yaw.setValue(yaw_deg)
        self.lbl_blur_yaw_val = QLabel(f"{yaw_deg}°")
        self.sld_blur_yaw.valueChanged.connect(self.on_smart_blur_yaw_changed)
        by_box = QHBoxLayout()
        by_box.addWidget(self.sld_blur_yaw)
        by_box.addWidget(self.lbl_blur_yaw_val)
        b_layout.addLayout(by_box)

        layout.addWidget(self.grp_smart_blur)
        layout.addStretch()

        scroll.setWidget(content)
        return scroll

    # ---------------- Persistence & Sync Helpers ----------------

    def _save_settings(self) -> None:
        if not self._persist_allowed:
            return
        try:
            self.settings_store.save(self.settings)
        except OSError:
            pass

    def _push_worker_settings(self, sync_recenter: bool = False) -> None:
        self.camera_worker.update_settings(
            self.settings, sync_recenter=sync_recenter
        )
        self._save_settings()

    def _refresh_tracker_badge(self) -> None:
        ms_txt = f"{self.last_processing_ms:.1f} ms"
        self.badge_tracker.setText(f"Silnik: {self.active_tracker_label} | {ms_txt}")
        self.lbl_engine_status.setText(
            f"Silnik: {self.active_tracker_label} ({ms_txt}/klatkę)"
        )

    def _sync_screen_selectors(self, applied_idx: int) -> None:
        for combo in (self.cb_calib_screen, self.cb_overlay_screen):
            idx = combo.findData(applied_idx)
            if idx >= 0 and combo.currentIndex() != idx:
                combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                combo.blockSignals(False)

    def _apply_target_screen(self, screen_index: int) -> None:
        applied_idx = self.gaze_overlay.set_screen_index(screen_index)
        self.smart_blur_overlay.set_screen_index(applied_idx)
        self.settings.overlay_screen_index = applied_idx
        self._sync_screen_selectors(applied_idx)
        self._save_settings()

    def _sync_calibration_badges(self) -> None:
        prof = self.settings.calibration
        if prof.calibrated:
            quality_text, quality_color = calibration_quality_label(prof)
            acc_pct = calibration_accuracy_pct(prof)
            err_deg = (
                float(prof.target_rmse_deg)
                if prof.target_rmse_deg > 0.0
                else float(prof.rmse_deg)
            )
            err_norm = (
                float(prof.target_rmse_norm)
                if prof.target_rmse_norm > 0.0
                else float(prof.rmse_norm)
            )
            mode_txt = "9 pkt" if prof.calibration_mode == "9pt" else "5 pkt"
            model_txt = calibration_model_label(prof.model_type)
            self.badge_calib.setText(
                f"● SKALIBROWANO ({acc_pct:.1f}% | {err_deg:.2f}°)"
            )
            self.badge_calib.setStyleSheet(
                f"background-color: #064e3b; color: {quality_color}; "
                "padding: 4px 10px; border-radius: 4px; font-weight: bold; font-size: 11px;"
            )
            self.lbl_calib_state.setText(
                f"<b>Stan:</b> <span style='color: {quality_color};'>"
                f"Skalibrowano (dokładność {acc_pct:.1f}% | błąd {err_deg:.2f}°)</span><br>"
                f"<span style='color: #a1a1aa; font-size: 12px;'>"
                f"Jakość: {quality_text} | {mode_txt} ({prof.point_count} pkt) | "
                f"{model_txt} (błąd ekranu: {err_norm * 100.0:.1f}%).</span>"
            )
            self.btn_start_calib.setText("Wykonaj Ponowną Kalibrację")
        else:
            self.badge_calib.setText("● NIESKALIBROWANO")
            self.badge_calib.setStyleSheet(
                "background-color: #451a03; color: #f59e0b; padding: 4px 10px; "
                "border-radius: 4px; font-weight: bold; font-size: 11px;"
            )
            self.lbl_calib_state.setText(
                "<b>Stan:</b> Nieskalibrowano<br>"
                "<span style='color: #a1a1aa; font-size: 12px;'>"
                "Dopasuj kamerę i przeprowadź pełnoekranowy test wzroku (5 lub 9 pkt), "
                "aby uzyskać pełną precyzję.</span>"
            )
            self.btn_start_calib.setText("Rozpocznij Kalibrację Pełnoekranową")

    def _refresh_gaze_offset_label(self) -> None:
        prof = self.settings.calibration
        dx_pct = float(prof.gaze_offset_x) * 100.0
        dy_pct = float(prof.gaze_offset_y) * 100.0
        self.lbl_gaze_offset.setText(
            f"Korekta środka wzroku: X {dx_pct:+.1f}%, Y {dy_pct:+.1f}%"
        )

    def _refresh_udp_labels(self) -> None:
        endpoint = f"{self.broadcaster.host}:{self.broadcaster.port}"
        if self.broadcaster.enabled:
            self.lbl_udp_status.setText(
                f"Protokół UDP {endpoint}: Aktywny ({self.broadcaster.packet_count} pakietów)"
            )
            self.lbl_udp_status.setStyleSheet(
                "color: #22c55e; font-size: 12px; font-weight: bold;"
            )
        else:
            self.lbl_udp_status.setText(f"Protokół UDP {endpoint}: Wyłączony")
            self.lbl_udp_status.setStyleSheet(
                "color: #a1a1aa; font-size: 12px; font-weight: bold;"
            )

    def _refresh_freetrack_labels(self) -> None:
        if self.freetrack_broadcaster.is_active:
            txt = (
                f"FreeTrack 2.0 (FT_SharedMem): Aktywny "
                f"({self.freetrack_broadcaster.packets_sent:,} pakietów)"
            )
            style = "color: #22c55e; font-size: 12px; font-weight: bold;"
        elif self.freetrack_broadcaster.enabled:
            txt = "FreeTrack 2.0 (FT_SharedMem): Niedostępny na tym systemie"
            style = "color: #f59e0b; font-size: 12px; font-weight: bold;"
        else:
            txt = "FreeTrack 2.0 (FT_SharedMem): Wyłączony"
            style = "color: #a1a1aa; font-size: 12px; font-weight: bold;"

        if hasattr(self, "lbl_ft_status"):
            self.lbl_ft_status.setText(txt)
            self.lbl_ft_status.setStyleSheet(style)
        if hasattr(self, "lbl_ft_bar_status"):
            short_txt = (
                f"FreeTrack: Aktywny ({self.freetrack_broadcaster.packets_sent})"
                if self.freetrack_broadcaster.is_active
                else "FreeTrack: Wyłączony"
            )
            self.lbl_ft_bar_status.setText(short_txt)
            self.lbl_ft_bar_status.setStyleSheet(
                f"{style} padding-right: 12px;"
            )

    # ---------------- System Tray & Global Hotkeys ----------------

    def _hotkey_action_handlers(self) -> dict[str, object]:
        return {
            "recenter_6dof": self.recenter_tracking,
            "recenter_gaze": self.recenter_gaze_center,
            "toggle_pause": self.toggle_pause,
            "toggle_overlay": self.toggle_overlay,
        }

    def setup_hotkeys(self) -> None:
        self.hotkey_manager.hotkey_triggered.connect(
            self.on_global_hotkey_triggered
        )
        self._apply_hotkeys()

    def _apply_hotkeys(self) -> None:
        """Register OS global hotkeys and fall back to local QShortcuts only when needed."""
        status_map = self.hotkey_manager.set_hotkeys(self.settings.hotkeys)

        # Remove previous local fallback shortcuts
        for sc in self._local_shortcuts.values():
            sc.setEnabled(False)
            sc.deleteLater()
        self._local_shortcuts.clear()

        handlers = self._hotkey_action_handlers()
        for action_id, handler in handlers.items():
            seq_str = self.settings.hotkeys.get(action_id, "")
            is_global = self.hotkey_manager.is_registered_globally(action_id)
            if not is_global and seq_str:
                sc = QShortcut(QKeySequence(seq_str), self, handler)
                self._local_shortcuts[action_id] = sc

            lbl = self._hotkey_status_labels.get(action_id)
            if lbl is not None:
                ok, reason = status_map.get(action_id, (False, "Lokalny"))
                if ok and is_global:
                    lbl.setText("Globalny — działa w grach")
                    lbl.setStyleSheet(
                        "font-size: 11px; color: #22c55e; font-weight: bold;"
                    )
                else:
                    lbl.setText("Lokalny (zajęty)" if reason else "Lokalny")
                    lbl.setStyleSheet("font-size: 11px; color: #f59e0b;")

        self._refresh_hotkey_captions()

    def _refresh_hotkey_captions(self) -> None:
        lang = self.settings.language
        hk = self.settings.hotkeys
        k_rec = hk.get("recenter_6dof", "F12")
        k_gaze = hk.get("recenter_gaze", "Shift+F12")
        k_pause = hk.get("toggle_pause", "F11")
        k_ov = hk.get("toggle_overlay", "F10")

        self.btn_recenter.setText(tr("btn_recenter", lang, key=k_rec))
        self.btn_pause.setText(
            tr("btn_resume", lang, key=k_pause)
            if self.is_tracking_paused
            else tr("btn_pause", lang, key=k_pause)
        )
        if hasattr(self, "btn_recenter_gaze"):
            self.btn_recenter_gaze.setText(
                tr("btn_recenter_gaze", lang, key=k_gaze)
            )
        if hasattr(self, "chk_ov_show"):
            self.chk_ov_show.setText(tr("chk_overlay_show", lang, key=k_ov))

    def retranslate_ui(self) -> None:
        """Apply active language (PL/EN) live across tabs, groups, buttons, and tray."""
        lang = self.settings.language
        self.setWindowTitle(tr("app_title", lang))

        # Main tabs
        self.nav_tabs.setTabText(0, tr("tab_general", lang))
        self.nav_tabs.setTabText(1, tr("tab_features", lang))

        # GENERAL subtabs
        self.gen_subtabs.setTabText(0, tr("subtab_tracker", lang))
        self.gen_subtabs.setTabText(1, tr("subtab_camera", lang))
        self.gen_subtabs.setTabText(2, tr("subtab_general", lang))
        self.gen_subtabs.setTabText(3, tr("subtab_performance", lang))
        self.gen_subtabs.setTabText(4, tr("subtab_hotkeys", lang))

        # FEATURES subtabs
        self.feat_subtabs.setTabText(0, tr("subtab_ingame", lang))
        self.feat_subtabs.setTabText(1, tr("subtab_game_conn", lang))
        self.feat_subtabs.setTabText(2, tr("subtab_overlay", lang))
        self.feat_subtabs.setTabText(3, tr("subtab_productivity", lang))

        # Preview checkboxes & Tracker subtab
        self.chk_mesh.setText(tr("chk_show_mesh", lang))
        self.chk_gaze_ray.setText(tr("chk_show_gaze_ray", lang))
        self.grp_engine.setTitle(tr("grp_engine", lang))
        self.lbl_engine.setText(tr("lbl_engine", lang))
        self.grp_calib.setTitle(tr("grp_calib", lang))
        self.lbl_calib_mode.setText(tr("lbl_calib_mode", lang))
        self.lbl_calib_monitor.setText(tr("lbl_calib_monitor", lang))
        if not self.settings.calibration.calibrated:
            self.btn_start_calib.setText(tr("btn_start_calib", lang))
        self.grp_gizmo.setTitle(tr("grp_telemetry", lang))

        # Camera subtab
        self.grp_camera.setTitle(tr("grp_camera_device", lang))
        self.lbl_camera_select.setText(tr("lbl_camera_select", lang))
        self.btn_refresh_cams.setText(tr("btn_refresh_cameras", lang))
        self.lbl_target_fps.setText(tr("lbl_target_fps", lang))
        self.lbl_camera_pos.setText(tr("lbl_camera_pos", lang))
        self.lbl_camera_tilt.setText(tr("lbl_camera_tilt", lang))
        self.chk_mirror.setText(tr("chk_mirror", lang))
        self.chk_test_mode.setText(tr("chk_sim_mode", lang))

        # General, Performance, Hotkeys subtabs
        self.grp_general_app.setTitle(tr("grp_general_app", lang))
        self.chk_tray.setText(tr("chk_minimize_tray", lang))
        self.lbl_language.setText(tr("lbl_language", lang))

        self.grp_perf.setTitle(tr("grp_perf_profile", lang))
        self.chk_low_lat.setText(tr("chk_low_latency", lang))
        self.lbl_perf_profile.setText(tr("lbl_perf_profile", lang))

        self.grp_hotkeys.setTitle(tr("grp_hotkeys", lang))
        hk_key_map = {
            "recenter_6dof": "hk_recenter_6dof",
            "recenter_gaze": "hk_recenter_gaze",
            "toggle_pause": "hk_toggle_pause",
            "toggle_overlay": "hk_toggle_overlay",
        }
        for aid, i18n_k in hk_key_map.items():
            lbl = self._hotkey_caption_labels.get(aid)
            if lbl is not None:
                lbl.setText(tr(i18n_k, lang))
        self.btn_reset_hk.setText(tr("btn_reset_hotkeys", lang))

        # In-Game 6DoF subtab
        self.grp_presets.setTitle(tr("grp_game_profiles", lang))
        self.lbl_select_profile.setText(tr("lbl_select_profile", lang))
        self.btn_profile_apply.setText(tr("btn_profile_apply", lang))
        self.btn_profile_save_custom.setText(tr("btn_profile_save_custom", lang))
        self.btn_profile_delete_custom.setText(
            tr("btn_profile_delete_custom", lang)
        )
        self._populate_game_profiles(preserve_selected=True)
        self.grp_ext.setTitle(tr("grp_extended_view", lang))
        self.chk_gaze_assist.setText(tr("chk_gaze_assist", lang))
        self.lbl_ga_strength_title.setText(tr("lbl_gaze_strength", lang))
        self.lbl_ga_deadzone_title.setText(tr("lbl_gaze_deadzone", lang))
        self.lbl_ga_max_yaw_title.setText(tr("lbl_gaze_max_yaw", lang))
        self.lbl_ga_max_pitch_title.setText(tr("lbl_gaze_max_pitch", lang))
        self.grp_basic_6dof.setTitle(tr("grp_basic_6dof", lang))
        self.lbl_head_sens_title.setText(tr("lbl_head_sens", lang))
        self.lbl_eye_sens_title.setText(tr("lbl_eye_sens", lang))
        self.lbl_dz_title.setText(tr("lbl_deadzone", lang))
        self.lbl_smooth_title.setText(tr("lbl_smoothing", lang))
        self.grp_curve_editor.setTitle(tr("grp_curve_editor", lang))
        self.lbl_curve_axis.setText(tr("lbl_curve_axis", lang))
        self.btn_curve_reset.setText(tr("btn_curve_reset", lang))
        self.lbl_curve_hint.setText(tr("lbl_curve_hint", lang))
        self._refresh_curve_editor()
        self.grp_axes.setTitle(tr("grp_axis_controls", lang))
        self.lbl_col_axis_en.setText(f"<b>{tr('col_axis_enable', lang)}</b>")
        self.lbl_col_axis_name.setText(f"<b>{tr('col_axis_name', lang)}</b>")
        self.lbl_col_axis_scale.setText(f"<b>{tr('col_axis_scale', lang)}</b>")
        self.lbl_col_axis_inv.setText(f"<b>{tr('col_axis_invert', lang)}</b>")
        inv_lbl = tr("col_axis_invert", lang)
        for _chk_en, _spin, chk_inv in self._axis_controls.values():
            chk_inv.setText(inv_lbl)

        # Game Connection subtab
        self.grp_game_conn.setTitle(tr("grp_udp", lang))
        self.chk_udp_enable.setText(tr("chk_udp_enabled", lang))
        self.lbl_udp_host.setText(tr("lbl_udp_host", lang))
        self.lbl_udp_port.setText(tr("lbl_udp_port", lang))
        self.lbl_lost_face.setText(tr("lbl_lost_face", lang))
        self.chk_ft.setText(tr("chk_freetrack", lang))

        # Overlay subtab
        self.grp_overlay.setTitle(tr("grp_overlay_settings", lang))
        self.chk_ov_obs.setText(tr("chk_overlay_obs", lang))
        self.lbl_ov_monitor.setText(tr("lbl_overlay_monitor", lang))
        self.btn_ov_color.setText(tr("btn_overlay_color", lang))
        self.lbl_ov_radius_title.setText(tr("lbl_overlay_radius", lang))
        self.lbl_ov_alpha_title.setText(tr("lbl_overlay_alpha", lang))
        self.lbl_ov_smooth_title.setText(tr("lbl_overlay_smoothing", lang))
        self.lbl_vor_yaw_title.setText(tr("lbl_vor_yaw", lang))
        self.lbl_vor_pitch_title.setText(tr("lbl_vor_pitch", lang))
        self.btn_reset_gaze_offset.setText(tr("btn_reset_gaze_offset", lang))

        # Productivity & Privacy subtab + SmartBlur banner
        self.grp_mouse_warp.setTitle(tr("grp_mouse_warp", lang))
        self.chk_warp.setText(tr("chk_mouse_warp", lang))
        self.lbl_warp_dist_title.setText(tr("lbl_warp_dist", lang))
        self.lbl_warp_cooldown_title.setText(tr("lbl_warp_cooldown", lang))
        self.grp_smart_blur.setTitle(tr("grp_smart_blur", lang))
        self.chk_blur.setText(tr("chk_smart_blur", lang))
        self.lbl_blur_delay_title.setText(tr("lbl_blur_delay", lang))
        self.lbl_blur_dim_title.setText(tr("lbl_blur_dim", lang))
        self.lbl_blur_yaw_title.setText(tr("lbl_blur_yaw", lang))
        self.smart_blur_overlay.set_banner_text(tr("smart_blur_banner", lang))

        # Tray menu items
        if self.act_tray_show is not None:
            self.act_tray_show.setText(tr("tray_show", lang))
        if self.tray_profiles_menu is not None:
            self.tray_profiles_menu.setTitle(tr("tray_game_profile", lang))
            self._rebuild_tray_profiles_menu()
        if self.act_tray_rec6 is not None:
            self.act_tray_rec6.setText(tr("tray_recenter_6dof", lang))
        if self.act_tray_rec_gaze is not None:
            self.act_tray_rec_gaze.setText(tr("tray_recenter_gaze", lang))
        if self.act_tray_pause is not None:
            self.act_tray_pause.setText(tr("tray_pause", lang))
        if self.act_tray_overlay is not None:
            self.act_tray_overlay.setText(tr("tray_overlay", lang))
        if self.act_tray_quit is not None:
            self.act_tray_quit.setText(tr("tray_quit", lang))

        self._refresh_hotkey_captions()

    @Slot(str)
    def on_global_hotkey_triggered(self, action_id: str) -> None:
        handler = self._hotkey_action_handlers().get(action_id)
        if callable(handler):
            handler()

    def on_hotkey_edited(self, action_id: str, sequence: QKeySequence) -> None:
        seq_str = sequence.toString(QKeySequence.PortableText).strip()
        if not seq_str:
            # Revert empty edit back to current setting
            edit = self._hotkey_edits.get(action_id)
            if edit is not None:
                edit.blockSignals(True)
                edit.setKeySequence(
                    QKeySequence(self.settings.hotkeys.get(action_id, ""))
                )
                edit.blockSignals(False)
            return

        if self.settings.hotkeys.get(action_id) == seq_str:
            return
        self.settings.hotkeys[action_id] = seq_str
        self._apply_hotkeys()
        self._save_settings()

    def reset_default_hotkeys(self) -> None:
        defaults = default_hotkeys()
        self.settings.hotkeys = dict(defaults)
        for action_id, seq_str in defaults.items():
            edit = self._hotkey_edits.get(action_id)
            if edit is not None:
                edit.blockSignals(True)
                edit.setKeySequence(QKeySequence(seq_str))
                edit.blockSignals(False)
        self._apply_hotkeys()
        self._save_settings()

    def setup_tray(self) -> None:
        if self.screenshot_path is not None:
            return
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return

        tray = QSystemTrayIcon(self._app_icon, self)
        tray.setToolTip("Beam Eye Tracker")

        menu = QMenu(self)
        self.act_tray_show = QAction("Pokaż okno", self)
        self.act_tray_show.triggered.connect(self.restore_from_tray)
        menu.addAction(self.act_tray_show)

        self.tray_profiles_menu = menu.addMenu(
            tr("tray_game_profile", self.settings.language)
        )
        self._rebuild_tray_profiles_menu()

        menu.addSeparator()

        self.act_tray_rec6 = QAction("Wyśrodkuj 6DoF", self)
        self.act_tray_rec6.triggered.connect(self.recenter_tracking)
        menu.addAction(self.act_tray_rec6)

        self.act_tray_rec_gaze = QAction("Wyśrodkuj wzrok", self)
        self.act_tray_rec_gaze.triggered.connect(self.recenter_gaze_center)
        menu.addAction(self.act_tray_rec_gaze)

        self.act_tray_pause = QAction("Pauza", self)
        self.act_tray_pause.triggered.connect(self.toggle_pause)
        menu.addAction(self.act_tray_pause)

        self.act_tray_overlay = QAction("Nakładka Wzroku", self)
        self.act_tray_overlay.setCheckable(True)
        self.act_tray_overlay.setChecked(self.settings.overlay_enabled)
        self.act_tray_overlay.toggled.connect(self.set_overlay_enabled)
        menu.addAction(self.act_tray_overlay)

        menu.addSeparator()

        self.act_tray_quit = QAction("Zakończ", self)
        self.act_tray_quit.triggered.connect(self.quit_application)
        menu.addAction(self.act_tray_quit)

        tray.setContextMenu(menu)
        tray.activated.connect(self.on_tray_activated)
        tray.show()
        self.tray_icon = tray

    def on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.restore_from_tray()

    def _hide_to_tray(self) -> None:
        if self._closed or self.screenshot_path is not None:
            return
        self.hide()
        if self.tray_icon is not None and not self._tray_notified:
            self._tray_notified = True
            self.tray_icon.showMessage(
                "Beam Eye Tracker",
                "Aplikacja działa w tle w zasobniku (śledzenie 6DoF aktywne).",
                QSystemTrayIcon.Information,
                2500,
            )

    def restore_from_tray(self) -> None:
        self.camera_worker.set_preview_enabled(True)
        self.showNormal()
        self.activateWindow()
        self.raise_()

    def quit_application(self) -> None:
        self._really_quit = True
        self.close()
        QApplication.quit()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if (
            event.type() == QEvent.WindowStateChange
            and self.isMinimized()
            and self.settings.minimize_to_tray
            and self.screenshot_path is None
            and self.tray_icon is not None
            and not self._really_quit
        ):
            self.camera_worker.set_preview_enabled(False)
            self._tray_hide_timer.start(0)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.camera_worker.set_preview_enabled(True)

    # ---------------- Interaction Slots ----------------

    def on_minimize_to_tray_toggled(self, checked: bool) -> None:
        self.settings.minimize_to_tray = bool(checked)
        self._save_settings()

    def on_language_changed(self, index: int) -> None:
        lang = self.cb_lang.currentData()
        if isinstance(lang, str) and lang in VALID_LANGUAGES:
            self.settings.language = lang
            self.retranslate_ui()
            self._save_settings()

    def on_mouse_warp_toggled(self, checked: bool) -> None:
        state = bool(checked)
        self.settings.mouse_warp_enabled = state
        self.mouse_warper.configure(
            enabled=(state and self.screenshot_path is None)
        )
        self._save_settings()

    def on_mouse_warp_dist_changed(self, value: int) -> None:
        clamped = max(40, min(600, int(value)))
        self.lbl_warp_dist_val.setText(f"{clamped} px")
        self.settings.mouse_warp_min_distance_px = clamped
        self.mouse_warper.configure(min_warp_distance_px=float(clamped))
        self._save_settings()

    def on_mouse_warp_cooldown_changed(self, value: int) -> None:
        clamped = max(1, min(30, int(value)))
        sec = float(clamped) / 10.0
        self.lbl_warp_cooldown_val.setText(f"{sec:.1f} s")
        self.settings.mouse_warp_cooldown_sec = sec
        self.mouse_warper.configure(cooldown_sec=sec)
        self._save_settings()

    def on_smart_blur_toggled(self, checked: bool) -> None:
        state = bool(checked)
        self.settings.smart_blur_enabled = state
        self.smart_blur_controller.configure(
            enabled=(state and self.screenshot_path is None)
        )
        if not state:
            self.smart_blur_overlay.set_dim_opacity(0.0, allow_show=False)
        self._save_settings()

    def on_smart_blur_delay_changed(self, value: int) -> None:
        clamped = max(2, min(50, int(value)))
        sec = float(clamped) / 10.0
        self.lbl_blur_delay_val.setText(f"{sec:.1f} s")
        self.settings.smart_blur_delay_sec = sec
        self.smart_blur_controller.configure(away_delay_sec=sec)
        self._save_settings()

    def on_smart_blur_dim_changed(self, value: int) -> None:
        clamped = max(10, min(95, int(value)))
        dim = float(clamped) / 100.0
        self.lbl_blur_dim_val.setText(f"{clamped}%")
        self.settings.smart_blur_dim_intensity = dim
        self.smart_blur_controller.configure(dim_intensity=dim)
        self._save_settings()

    def on_smart_blur_yaw_changed(self, value: int) -> None:
        clamped = max(15, min(65, int(value)))
        self.lbl_blur_yaw_val.setText(f"{clamped}°")
        self.settings.smart_blur_away_yaw_deg = float(clamped)
        self.smart_blur_controller.configure(away_yaw_deg=float(clamped))
        self._save_settings()

    def on_low_latency_toggled(self, checked: bool) -> None:
        self.settings.low_latency_mode = bool(checked)
        self._push_worker_settings()

    def on_performance_profile_changed(self, index: int) -> None:
        prof = self.cb_perf.currentData()
        if isinstance(prof, str) and prof in VALID_PERFORMANCE_PROFILES:
            self.settings.performance_profile = prof
            self._push_worker_settings()

    def _refresh_overlay_color_swatch(self) -> None:
        r, g, b = self.settings.overlay_color_rgb
        self.lbl_ov_color_swatch.setStyleSheet(
            f"background-color: rgb({r}, {g}, {b}); "
            "border: 1px solid #e2e8f0; border-radius: 5px;"
        )

    def _populate_game_profiles(self, preserve_selected: bool = True) -> None:
        """Populate cb_game_profile with all 8 built-in profiles and custom user profiles."""
        if not hasattr(self, "cb_game_profile"):
            return
        lang = self.settings.language
        prev_id = (
            self.cb_game_profile.currentData()
            if preserve_selected and self.cb_game_profile.count() > 0
            else self.settings.active_profile_id
        )
        target_id = (
            str(prev_id) if isinstance(prev_id, str) and prev_id else self.settings.active_profile_id
        )

        self.cb_game_profile.blockSignals(True)
        self.cb_game_profile.clear()
        for spec in list_builtin_profiles():
            self.cb_game_profile.addItem(spec.display_name(lang), spec.profile_id)

        custom_prefix = tr("profile_custom_prefix", lang)
        for pid, entry in self.settings.custom_profiles.items():
            name = get_custom_profile_name(entry, pid)
            self.cb_game_profile.addItem(f"{custom_prefix} {name}", pid)

        idx = self.cb_game_profile.findData(target_id)
        if idx < 0:
            idx = self.cb_game_profile.findData(self.settings.active_profile_id)
        if idx < 0:
            idx = 0
        self.cb_game_profile.setCurrentIndex(idx)
        self.cb_game_profile.blockSignals(False)
        self._refresh_selected_profile_info()

    def _refresh_selected_profile_info(self) -> None:
        if not hasattr(self, "cb_game_profile"):
            return
        lang = self.settings.language
        pid = self.cb_game_profile.currentData()
        if isinstance(pid, str) and pid in BUILTIN_GAME_PROFILES:
            spec = BUILTIN_GAME_PROFILES[pid]
            self.lbl_profile_desc.setText(
                f"<b>{spec.games_hint}</b><br>{spec.description(lang)}"
            )
            self.btn_profile_delete_custom.setEnabled(False)
        elif isinstance(pid, str) and pid in self.settings.custom_profiles:
            name = get_custom_profile_name(self.settings.custom_profiles[pid], pid)
            self.lbl_profile_desc.setText(
                f"<b>{name}</b><br>{tr('profile_custom_desc', lang)}"
            )
            self.btn_profile_delete_custom.setEnabled(True)
        else:
            self.lbl_profile_desc.setText("")
            self.btn_profile_delete_custom.setEnabled(False)

    def _rebuild_tray_profiles_menu(self) -> None:
        if self.tray_profiles_menu is None:
            return
        lang = self.settings.language
        active_id = self.settings.active_profile_id
        self.tray_profiles_menu.clear()

        for spec in list_builtin_profiles():
            act = QAction(spec.display_name(lang), self.tray_profiles_menu)
            act.setCheckable(True)
            act.setChecked(spec.profile_id == active_id)
            act.triggered.connect(
                lambda _checked=False, pid=spec.profile_id: self.apply_preset(pid)
            )
            self.tray_profiles_menu.addAction(act)

        if self.settings.custom_profiles:
            self.tray_profiles_menu.addSeparator()
            custom_prefix = tr("profile_custom_prefix", lang)
            for pid, entry in self.settings.custom_profiles.items():
                name = get_custom_profile_name(entry, pid)
                act = QAction(
                    f"{custom_prefix} {name}", self.tray_profiles_menu
                )
                act.setCheckable(True)
                act.setChecked(pid == active_id)
                act.triggered.connect(
                    lambda _checked=False, cid=pid: self.apply_preset(cid)
                )
                self.tray_profiles_menu.addAction(act)

    def on_game_profile_selection_changed(self, index: int) -> None:
        self._refresh_selected_profile_info()

    def on_apply_selected_profile(self) -> None:
        pid = self.cb_game_profile.currentData()
        if isinstance(pid, str) and pid:
            self.apply_preset(pid)

    def on_save_custom_profile(self) -> None:
        lang = self.settings.language
        name, ok = QInputDialog.getText(
            self,
            tr("dlg_save_profile_title", lang),
            tr("dlg_save_profile_prompt", lang),
        )
        cleaned = name.strip() if isinstance(name, str) else ""
        if not ok or not cleaned:
            return
        try:
            self.settings, new_pid = save_custom_profile(self.settings, cleaned)
        except ValueError:
            return
        self._populate_game_profiles(preserve_selected=False)
        idx = self.cb_game_profile.findData(new_pid)
        if idx >= 0:
            self.cb_game_profile.blockSignals(True)
            self.cb_game_profile.setCurrentIndex(idx)
            self.cb_game_profile.blockSignals(False)
            self._refresh_selected_profile_info()
        self._rebuild_tray_profiles_menu()
        self._save_settings()

    def on_delete_custom_profile(self) -> None:
        pid = self.cb_game_profile.currentData()
        if not isinstance(pid, str) or pid in BUILTIN_GAME_PROFILES:
            return
        was_active = self.settings.active_profile_id == pid
        try:
            self.settings = delete_custom_profile(self.settings, pid)
        except ValueError:
            return
        if was_active:
            self.apply_preset("default")
        else:
            self._populate_game_profiles(preserve_selected=False)
            self._rebuild_tray_profiles_menu()
            self._save_settings()

    def _sync_ingame_controls(self) -> None:
        """Synchronize all 6DoF, Extended View, low-latency, and per-axis controls."""
        self.chk_gaze_assist.blockSignals(True)
        self.chk_gaze_assist.setChecked(self.settings.gaze_assisted_6dof)
        self.chk_gaze_assist.blockSignals(False)

        ga_str = max(0, min(100, int(round(self.settings.gaze_assist_strength * 100))))
        self.sld_ga_strength.blockSignals(True)
        self.sld_ga_strength.setValue(ga_str)
        self.sld_ga_strength.blockSignals(False)
        self.lbl_ga_strength.setText(f"{ga_str}%")

        ga_dz = max(0, min(35, int(round(self.settings.gaze_assist_deadzone * 100))))
        self.sld_ga_deadzone.blockSignals(True)
        self.sld_ga_deadzone.setValue(ga_dz)
        self.sld_ga_deadzone.blockSignals(False)
        self.lbl_ga_deadzone.setText(f"{ga_dz}%")

        ga_yaw = max(0, min(45, int(round(self.settings.gaze_assist_max_yaw_deg))))
        self.sld_ga_max_yaw.blockSignals(True)
        self.sld_ga_max_yaw.setValue(ga_yaw)
        self.sld_ga_max_yaw.blockSignals(False)
        self.lbl_ga_max_yaw.setText(f"{ga_yaw}°")

        ga_pitch = max(0, min(30, int(round(self.settings.gaze_assist_max_pitch_deg))))
        self.sld_ga_max_pitch.blockSignals(True)
        self.sld_ga_max_pitch.setValue(ga_pitch)
        self.sld_ga_max_pitch.blockSignals(False)
        self.lbl_ga_max_pitch.setText(f"{ga_pitch}°")

        h_sens = max(20, min(250, int(round(self.settings.head_sensitivity * 100))))
        self.sld_h_sens.blockSignals(True)
        self.sld_h_sens.setValue(h_sens)
        self.sld_h_sens.blockSignals(False)
        self.lbl_h_sens.setText(f"{self.settings.head_sensitivity:.2f}x")

        dz_val = max(0, min(100, int(round(self.settings.deadzone_rot * 10))))
        self.sld_dz.blockSignals(True)
        self.sld_dz.setValue(dz_val)
        self.sld_dz.blockSignals(False)
        self.lbl_dz.setText(f"{self.settings.deadzone_rot:.1f}°")

        sm_val = max(0, min(100, int(round(self.settings.smoothing * 100))))
        for sld in (self.sld_smooth, self.sld_ov_smooth):
            sld.blockSignals(True)
            sld.setValue(sm_val)
            sld.blockSignals(False)
        self.lbl_smooth.setText(f"{sm_val}%")
        self.lbl_ov_smooth.setText(f"{sm_val}%")

        if hasattr(self, "chk_low_lat"):
            self.chk_low_lat.blockSignals(True)
            self.chk_low_lat.setChecked(self.settings.low_latency_mode)
            self.chk_low_lat.blockSignals(False)

        lost_idx = self.cb_lost_face_mode.findData(self.settings.lost_face_mode)
        if lost_idx >= 0:
            self.cb_lost_face_mode.blockSignals(True)
            self.cb_lost_face_mode.setCurrentIndex(lost_idx)
            self.cb_lost_face_mode.blockSignals(False)

        for axis, (chk_en, spin_scale, chk_inv) in self._axis_controls.items():
            cfg = self.settings.axis_configs[axis]
            chk_en.blockSignals(True)
            chk_en.setChecked(cfg.enabled)
            chk_en.blockSignals(False)
            spin_scale.blockSignals(True)
            spin_scale.setValue(cfg.scale)
            spin_scale.blockSignals(False)
            chk_inv.blockSignals(True)
            chk_inv.setChecked(cfg.invert)
            chk_inv.blockSignals(False)

        self._refresh_curve_editor()

    def _selected_curve_axis(self) -> str:
        if hasattr(self, "cb_curve_axis"):
            ax = self.cb_curve_axis.currentData()
            if isinstance(ax, str) and ax in self.settings.axis_configs:
                return ax
        return "yaw"

    def _refresh_curve_mode_badge(self) -> None:
        if not hasattr(self, "lbl_curve_mode"):
            return
        lang = self.settings.language
        axis = self._selected_curve_axis()
        cfg = self.settings.axis_configs.get(axis)
        pts = cfg.curve_points if cfg is not None else []
        if pts:
            self.lbl_curve_mode.setText(
                tr("lbl_curve_mode_custom", lang, count=len(pts))
            )
            self.lbl_curve_mode.setStyleSheet(
                "background-color: #1e1b4b; color: #00e6a0; border: 1px solid #785ae6; "
                "border-radius: 5px; padding: 3px 8px; font-size: 11px; font-weight: bold;"
            )
            self.btn_curve_reset.setEnabled(True)
        else:
            self.lbl_curve_mode.setText(tr("lbl_curve_mode_param", lang))
            self.lbl_curve_mode.setStyleSheet(
                "background-color: #1f2028; color: #a1a1aa; border: 1px solid #27272a; "
                "border-radius: 5px; padding: 3px 8px; font-size: 11px; font-weight: bold;"
            )
            self.btn_curve_reset.setEnabled(False)

    def _refresh_curve_editor(self) -> None:
        if not hasattr(self, "curve_editor"):
            return
        axis = self._selected_curve_axis()
        self.curve_editor.set_context(
            axis,
            self.settings,
            self.mechanics,
            lang=self.settings.language,
        )
        self._refresh_curve_mode_badge()

    def on_curve_axis_changed(self, index: int) -> None:
        self._refresh_curve_editor()

    @Slot(str, list)
    def on_curve_edited(self, axis: str, points: list) -> None:
        cfg = self.settings.axis_configs.get(axis)
        if cfg is None:
            return
        cfg.curve_points = [(float(px), float(py)) for px, py in points]
        self._refresh_curve_mode_badge()
        self._push_worker_settings()

    def on_reset_curve(self) -> None:
        axis = self._selected_curve_axis()
        cfg = self.settings.axis_configs.get(axis)
        if cfg is None:
            return
        cfg.curve_points = []
        self._refresh_curve_editor()
        self._push_worker_settings()

    def apply_preset(self, preset_name: str) -> None:
        try:
            self.settings = apply_game_profile(self.settings, preset_name)
        except ValueError:
            return
        self._sync_ingame_controls()
        self._populate_game_profiles(preserve_selected=False)
        self._rebuild_tray_profiles_menu()
        self.gaze_overlay.set_smoothing(self.settings.smoothing)
        self._push_worker_settings()

    def on_gaze_assist_toggled(self, checked: bool) -> None:
        self.settings.gaze_assisted_6dof = bool(checked)
        self._push_worker_settings()

    def on_gaze_assist_strength_changed(self, value: int) -> None:
        clamped = max(0, min(100, int(value)))
        self.lbl_ga_strength.setText(f"{clamped}%")
        self.settings.gaze_assist_strength = float(clamped) / 100.0
        self._push_worker_settings()

    def on_gaze_assist_deadzone_changed(self, value: int) -> None:
        clamped = max(0, min(35, int(value)))
        self.lbl_ga_deadzone.setText(f"{clamped}%")
        self.settings.gaze_assist_deadzone = float(clamped) / 100.0
        self._push_worker_settings()

    def on_gaze_assist_max_yaw_changed(self, value: int) -> None:
        clamped = max(0, min(45, int(value)))
        self.lbl_ga_max_yaw.setText(f"{clamped}°")
        self.settings.gaze_assist_max_yaw_deg = float(clamped)
        self._push_worker_settings()

    def on_gaze_assist_max_pitch_changed(self, value: int) -> None:
        clamped = max(0, min(30, int(value)))
        self.lbl_ga_max_pitch.setText(f"{clamped}°")
        self.settings.gaze_assist_max_pitch_deg = float(clamped)
        self._push_worker_settings()

    def on_axis_config_changed(self, axis: str) -> None:
        controls = self._axis_controls.get(axis)
        if controls is None:
            return
        chk_en, spin_scale, chk_inv = controls
        cfg = self.settings.axis_configs[axis]
        cfg.enabled = bool(chk_en.isChecked())
        cfg.scale = max(0.0, min(3.0, float(spin_scale.value())))
        cfg.invert = bool(chk_inv.isChecked())
        self._refresh_curve_editor()
        self._push_worker_settings()

    def on_pick_overlay_color(self) -> None:
        r, g, b = self.settings.overlay_color_rgb
        picked = QColorDialog.getColor(
            QColor(r, g, b), self, "Wybierz kolor bańki wzroku"
        )
        if not picked.isValid():
            return
        rgb = (int(picked.red()), int(picked.green()), int(picked.blue()))
        self.settings.overlay_color_rgb = rgb
        self._refresh_overlay_color_swatch()
        self.gaze_overlay.set_appearance(color_rgb=rgb)
        self._save_settings()

    def on_overlay_hide_capture_toggled(self, checked: bool) -> None:
        self.settings.overlay_hide_from_capture = bool(checked)
        if self.screenshot_path is None:
            self.gaze_overlay.set_hide_from_capture(bool(checked))
        else:
            self.gaze_overlay.hide_from_capture = bool(checked)
        self._save_settings()

    def on_freetrack_toggled(self, checked: bool) -> None:
        self.settings.freetrack_enabled = bool(checked)
        self.freetrack_broadcaster.set_enabled(bool(checked))
        self._refresh_freetrack_labels()
        self._save_settings()

    def on_show_mesh_toggled(self, checked: bool) -> None:
        self.video_preview.draw_mesh = bool(checked)
        self.settings.show_mesh = bool(checked)
        self.video_preview.update()
        self._save_settings()

    def on_show_gaze_ray_toggled(self, checked: bool) -> None:
        self.video_preview.draw_gaze_ray = bool(checked)
        self.settings.show_gaze_ray = bool(checked)
        self.video_preview.update()
        self._save_settings()

    def on_tracker_backend_selected(self, index: int) -> None:
        backend = self.cb_tracker_backend.currentData()
        if isinstance(backend, str) and backend in VALID_TRACKER_BACKENDS:
            self.settings.tracker_backend = backend
            self.camera_worker.request_tracker_switch(backend)
            self._save_settings()

    @Slot(str, str)
    def on_tracker_changed(self, backend_id: str, display_label: str) -> None:
        self.active_tracker_backend = backend_id
        self.active_tracker_label = display_label
        if backend_id in VALID_TRACKER_BACKENDS:
            idx = self.cb_tracker_backend.findData(backend_id)
            if idx >= 0 and self.cb_tracker_backend.currentIndex() != idx:
                self.cb_tracker_backend.blockSignals(True)
                self.cb_tracker_backend.setCurrentIndex(idx)
                self.cb_tracker_backend.blockSignals(False)
        self._refresh_tracker_badge()

    def on_calibration_points_changed(self, index: int) -> None:
        pts_data = self.cb_calib_points.currentData()
        if pts_data is not None:
            self.settings.calibration_points = 5 if int(pts_data) <= 5 else 9
            self._save_settings()

    def on_calib_screen_changed(self, index: int) -> None:
        scr_data = self.cb_calib_screen.currentData()
        scr_idx = int(scr_data) if scr_data is not None else 0
        self._apply_target_screen(scr_idx)

    def request_camera_refresh(self) -> None:
        self.cb_cameras.blockSignals(True)
        self.cb_cameras.clear()
        self.cb_cameras.addItem("Wyszukiwanie kamer...", -1)
        self.cb_cameras.blockSignals(False)
        self.camera_worker.request_enumerate_cameras()

    @Slot(list)
    def on_cameras_enumerated(self, cameras: list) -> None:
        self.cb_cameras.blockSignals(True)
        self.cb_cameras.clear()

        if cameras:
            selected_row = 0
            for row, (idx, label) in enumerate(cameras):
                self.cb_cameras.addItem(label, idx)
                if idx == self.settings.camera_index:
                    selected_row = row
            self.cb_cameras.setCurrentIndex(selected_row)
            if not self.force_sim_mode:
                self.chk_test_mode.blockSignals(True)
                self.chk_test_mode.setChecked(False)
                self.chk_test_mode.blockSignals(False)
        else:
            self.cb_cameras.addItem(
                "Brak kamer fizycznych (Uruchom tryb testowy)", -1
            )

        self.cb_cameras.blockSignals(False)

    def on_camera_selected(self, index: int) -> None:
        cam_idx = self.cb_cameras.currentData()
        if isinstance(cam_idx, int) and cam_idx >= 0:
            self.settings.camera_index = cam_idx
            if self.chk_test_mode.isChecked():
                self.chk_test_mode.blockSignals(True)
                self.chk_test_mode.setChecked(False)
                self.chk_test_mode.blockSignals(False)
                self.camera_worker.set_sim_mode(False)
            self.camera_worker.request_camera_switch(cam_idx)
            self._save_settings()

    def on_fps_changed(self, index: int) -> None:
        fps_data = self.cb_fps.currentData()
        fps = int(fps_data) if fps_data is not None else 30
        self.settings.fps = fps
        self.badge_fps.setText(f"FPS: {fps}")
        self._push_worker_settings()

    def on_camera_position_changed(self, index: int) -> None:
        pos = self.cb_cam_pos.currentData()
        if isinstance(pos, str):
            self.settings.camera_position = pos
            self._push_worker_settings()

    def on_tilt_changed(self, value: int) -> None:
        self.lbl_tilt_val.setText(f"{value}°")
        self.settings.camera_tilt_deg = float(value)
        self._push_worker_settings()

    def on_mirror_toggled(self, checked: bool) -> None:
        self.settings.mirror = bool(checked)
        self._push_worker_settings()

    def on_test_mode_toggled(self, checked: bool) -> None:
        self.camera_worker.set_sim_mode(bool(checked))

    def on_head_sensitivity_changed(self, value: int) -> None:
        sens = float(value) / 100.0
        self.lbl_h_sens.setText(f"{sens:.2f}x")
        self.settings.head_sensitivity = sens
        self._refresh_curve_editor()
        self._push_worker_settings()

    def on_eye_sensitivity_changed(self, value: int) -> None:
        sens = float(value) / 100.0
        self.lbl_e_sens.setText(f"{sens:.2f}x")
        self.settings.eye_sensitivity = sens
        self._push_worker_settings()

    def on_deadzone_changed(self, value: int) -> None:
        dz = float(value) / 10.0
        self.lbl_dz.setText(f"{dz:.1f}°")
        self.settings.deadzone_rot = dz
        self._refresh_curve_editor()
        self._push_worker_settings()

    def on_smoothing_changed(self, value: int) -> None:
        clamped = max(0, min(100, int(value)))
        smooth = float(clamped) / 100.0
        for sld in (self.sld_smooth, self.sld_ov_smooth):
            if sld.value() != clamped:
                sld.blockSignals(True)
                sld.setValue(clamped)
                sld.blockSignals(False)
        self.lbl_smooth.setText(f"{clamped}%")
        self.lbl_ov_smooth.setText(f"{clamped}%")
        self.settings.smoothing = smooth
        self.gaze_overlay.set_smoothing(smooth)
        self._push_worker_settings()

    def on_udp_enabled_toggled(self, checked: bool) -> None:
        self.settings.udp_enabled = bool(checked)
        self.broadcaster.enabled = bool(checked)
        self._refresh_udp_labels()
        self._save_settings()

    def on_udp_endpoint_changed(self, *_args) -> None:
        host = (
            self.edit_udp_host.text().strip()
            or self.mechanics.opentrack_default_host
        )
        port = int(self.spin_udp_port.value())
        try:
            self.broadcaster.update_endpoint(host, port)
        except ValueError:
            self.edit_udp_host.setText(self.broadcaster.host)
            self.spin_udp_port.setValue(self.broadcaster.port)
            return

        self.settings.udp_host = self.broadcaster.host
        self.settings.udp_port = self.broadcaster.port
        self._refresh_udp_labels()
        self._save_settings()

    def on_lost_face_mode_changed(self, index: int) -> None:
        mode = self.cb_lost_face_mode.currentData()
        if isinstance(mode, str):
            self.settings.lost_face_mode = mode
            self._save_settings()

    def on_overlay_screen_changed(self, index: int) -> None:
        scr_data = self.cb_overlay_screen.currentData()
        scr_idx = int(scr_data) if scr_data is not None else 0
        self._apply_target_screen(scr_idx)

    def on_overlay_radius_changed(self, value: int) -> None:
        self.lbl_r.setText(f"{value} px")
        self.settings.overlay_radius = int(value)
        self.gaze_overlay.set_appearance(radius=int(value))
        self._save_settings()

    def on_overlay_alpha_changed(self, value: int) -> None:
        self.lbl_a.setText(f"{value} / 255")
        self.settings.overlay_alpha = int(value)
        self.gaze_overlay.set_appearance(alpha=int(value))
        self._save_settings()

    def on_vor_gain_x_changed(self, value: int) -> None:
        clamped = max(0, min(350, int(value)))
        self.lbl_vor_gain_x.setText(f"{clamped}%")
        self.settings.calibration.head_comp_gain_x = float(clamped) / 100.0
        self.gaze_overlay.set_calibration_profile(self.settings.calibration)
        self._push_worker_settings()

    def on_vor_gain_y_changed(self, value: int) -> None:
        clamped = max(0, min(350, int(value)))
        self.lbl_vor_gain_y.setText(f"{clamped}%")
        self.settings.calibration.head_comp_gain_y = float(clamped) / 100.0
        self.gaze_overlay.set_calibration_profile(self.settings.calibration)
        self._push_worker_settings()

    def _sync_vor_sliders(self) -> None:
        prof = self.settings.calibration
        vor_x_pct = max(0, min(350, int(round(prof.effective_head_comp_gain_x() * 100))))
        vor_y_pct = max(0, min(350, int(round(prof.effective_head_comp_gain_y() * 100))))
        if self.sld_vor_gain_x.value() != vor_x_pct:
            self.sld_vor_gain_x.blockSignals(True)
            self.sld_vor_gain_x.setValue(vor_x_pct)
            self.sld_vor_gain_x.blockSignals(False)
        self.lbl_vor_gain_x.setText(f"{vor_x_pct}%")
        if self.sld_vor_gain_y.value() != vor_y_pct:
            self.sld_vor_gain_y.blockSignals(True)
            self.sld_vor_gain_y.setValue(vor_y_pct)
            self.sld_vor_gain_y.blockSignals(False)
        self.lbl_vor_gain_y.setText(f"{vor_y_pct}%")

    def recenter_tracking(self) -> None:
        """Request zero-drift recentering strictly on raw_pose inside CameraWorker."""
        self.camera_worker.request_recenter()

    def recenter_gaze_center(self) -> None:
        """Apply quick center-screen gaze offset correction (Shift+F12) without full recalibration."""
        profile = self.settings.calibration
        if not profile.calibrated or not self.current_raw_pose.face_detected:
            return

        base_profile = CalibrationProfile.from_dict(profile.to_dict())
        base_profile.gaze_offset_x = 0.0
        base_profile.gaze_offset_y = 0.0

        raw_sx, raw_sy = apply_gaze_calibration(
            self.current_raw_pose.gaze_x,
            self.current_raw_pose.gaze_y,
            base_profile,
            clamp=False,
            yaw=self.current_raw_pose.yaw,
            pitch=self.current_raw_pose.pitch,
            eye_x=self.current_raw_pose.eye_gaze_x,
            eye_y=self.current_raw_pose.eye_gaze_y,
            blend_x=self.current_raw_pose.blend_gaze_x,
            blend_y=self.current_raw_pose.blend_gaze_y,
        )
        profile.gaze_offset_x = max(-0.35, min(0.35, 0.5 - float(raw_sx)))
        profile.gaze_offset_y = max(-0.35, min(0.35, 0.5 - float(raw_sy)))
        self.gaze_overlay.set_calibration_profile(profile)
        self._refresh_gaze_offset_label()
        self._push_worker_settings()

    def reset_gaze_offset(self) -> None:
        """Clear manual center-screen gaze offset correction back to (0.0, 0.0)."""
        profile = self.settings.calibration
        profile.gaze_offset_x = 0.0
        profile.gaze_offset_y = 0.0
        self.gaze_overlay.set_calibration_profile(profile)
        self._refresh_gaze_offset_label()
        self._push_worker_settings()

    @Slot(dict)
    def on_recenter_applied(self, offsets: dict) -> None:
        self.settings.calibration.recenter_offsets = dict(offsets)
        self._save_settings()

    def toggle_pause(self) -> None:
        self.is_tracking_paused = not self.is_tracking_paused
        self._refresh_hotkey_captions()
        self.btn_pause.setStyleSheet(
            "background-color: #f59e0b;" if self.is_tracking_paused else ""
        )
        if self.is_tracking_paused:
            self.smart_blur_controller.reset()
            self.smart_blur_overlay.set_dim_opacity(0.0, allow_show=False)
            self.mouse_warper.reset()
        if self.act_tray_pause is not None:
            self.act_tray_pause.setText(
                tr("tray_pause", self.settings.language)
            )

    def set_overlay_enabled(self, enabled: bool) -> None:
        """Synchronize overlay window visibility, settings, checkbox, and tray action."""
        state = bool(enabled)
        self.settings.overlay_enabled = state
        if self.chk_ov_show.isChecked() != state:
            self.chk_ov_show.blockSignals(True)
            self.chk_ov_show.setChecked(state)
            self.chk_ov_show.blockSignals(False)
        if self.act_tray_overlay is not None and self.act_tray_overlay.isChecked() != state:
            self.act_tray_overlay.blockSignals(True)
            self.act_tray_overlay.setChecked(state)
            self.act_tray_overlay.blockSignals(False)
        self.gaze_overlay.set_overlay_visible(
            state and (self.screenshot_path is None)
        )
        self._save_settings()

    def toggle_overlay(self) -> None:
        """Hotkey (F10) handler toggling overlay visibility in sync with chk_ov_show."""
        self.set_overlay_enabled(not self.settings.overlay_enabled)

    def open_calibration_wizard(self) -> None:
        was_overlay_visible = self.gaze_overlay.visible_enabled
        if was_overlay_visible:
            self.gaze_overlay.set_overlay_visible(False)

        dlg = CalibrationWizard(
            parent=self,
            camera_worker=self.camera_worker,
            screen_index=self.settings.overlay_screen_index,
            recenter_offsets=self.camera_worker.get_recenter_offsets(),
            num_points=self.settings.calibration_points,
            tracker_label=self.active_tracker_label,
        )
        dlg.calibration_completed.connect(self.on_calibration_done)
        dlg.exec()

        if (
            was_overlay_visible
            and self.settings.overlay_enabled
            and self.screenshot_path is None
        ):
            self.gaze_overlay.set_overlay_visible(True)

    @Slot(object)
    def on_calibration_done(self, profile: CalibrationProfile) -> None:
        self.settings.calibration = profile
        self._sync_vor_sliders()
        self.gaze_overlay.set_calibration_profile(profile)
        self._sync_calibration_badges()
        self._refresh_gaze_offset_label()
        self._push_worker_settings()

    @Slot(QImage, object, object)
    def on_frame_received(
        self,
        q_img: QImage,
        raw_pose: Pose6DoF,
        filtered_pose: Pose6DoF,
    ) -> None:
        if self.is_tracking_paused:
            return

        self.current_raw_pose = raw_pose
        self.current_pose = filtered_pose
        self.last_processing_ms = float(raw_pose.processing_ms)
        if raw_pose.tracker_name and raw_pose.tracker_name != self.active_tracker_backend:
            self.active_tracker_backend = raw_pose.tracker_name
            self.active_tracker_label = tracker_display_label(raw_pose.tracker_name)

        if not q_img.isNull():
            res = (q_img.width(), q_img.height())
            if res != self._last_ft_res:
                self._last_ft_res = res
                self.freetrack_broadcaster.update_camera_resolution(*res)

        if self.isVisible():
            self._refresh_tracker_badge()
            if not q_img.isNull():
                self.video_preview.update_frame(q_img, filtered_pose)
            self.gizmo.update_pose(
                filtered_pose.yaw, filtered_pose.pitch, filtered_pose.roll
            )

            self.lbl_telemetry.setText(
                f"Yaw:   {filtered_pose.yaw:+6.1f}°\n"
                f"Pitch: {filtered_pose.pitch:+6.1f}°\n"
                f"Roll:  {filtered_pose.roll:+6.1f}°\n"
                f"X:     {filtered_pose.x:+6.1f} cm\n"
                f"Y:     {filtered_pose.y:+6.1f} cm\n"
                f"Z:     {filtered_pose.z:+6.1f} cm"
            )

            if hasattr(self, "curve_editor") and self.curve_editor.isVisible():
                curve_ax = self._selected_curve_axis()
                self.curve_editor.set_live_point(
                    abs(float(getattr(raw_pose, curve_ax, 0.0))),
                    abs(float(getattr(filtered_pose, curve_ax, 0.0))),
                )

        self.broadcaster.send_pose(
            filtered_pose,
            lost_face_mode=self.settings.lost_face_mode,
        )
        self.freetrack_broadcaster.send_pose(
            filtered_pose,
            lost_face_mode=self.settings.lost_face_mode,
            raw_pose=raw_pose,
        )
        if self.isVisible():
            self.lbl_udp_counter.setText(
                f"Wysłano pakietów UDP: {self.broadcaster.packet_count:,} | "
                "Format: 48 bajtów Little-Endian (6 x double)"
            )
            self._refresh_udp_labels()
            self._refresh_freetrack_labels()

        self.gaze_overlay.update_from_poses(raw_pose, filtered_pose)

        if self.screenshot_path is None:
            now = time.monotonic()
            if self.mouse_warper.enabled:
                geo = self.gaze_overlay.geometry()
                gaze_px = (
                    geo.x() + int(round(self.gaze_overlay._target_x * geo.width())),
                    geo.y() + int(round(self.gaze_overlay._target_y * geo.height())),
                )
                self.mouse_warper.update(
                    now,
                    gaze_px,
                    raw_pose.face_detected,
                    raw_pose.is_blinking,
                )

            if self.smart_blur_controller.enabled:
                dim_alpha = self.smart_blur_controller.update(
                    now,
                    raw_pose.face_detected,
                    filtered_pose.yaw,
                    filtered_pose.pitch,
                )
                self.smart_blur_overlay.set_dim_opacity(dim_alpha, allow_show=True)
            elif self.smart_blur_overlay.isVisible():
                self.smart_blur_overlay.set_dim_opacity(0.0, allow_show=False)

    @Slot(str, bool)
    def on_camera_status(self, status_message: str, is_connected: bool) -> None:
        self.video_preview.set_camera_status(is_connected, status_message)
        prefix = "Połączono" if is_connected else "Status"
        self.lbl_cam_status.setText(f"Kamera: {prefix} [{status_message}]")

    def perform_screenshot_and_exit(self) -> None:
        try:
            if self.screenshot_path:
                parent_dir = os.path.dirname(self.screenshot_path)
                if parent_dir:
                    os.makedirs(parent_dir, exist_ok=True)
                pixmap = self.grab()
                saved = pixmap.save(self.screenshot_path, "PNG")
                print(
                    f"[SCREENSHOT] Saved snapshot to {self.screenshot_path} "
                    f"(Success: {saved})"
                )
        except Exception as exc:
            print(f"[SCREENSHOT ERROR] {exc}")
        finally:
            self.close()
            QApplication.quit()

    def closeEvent(self, event) -> None:
        if not self._closed:
            self._closed = True
            if self._screenshot_timer is not None:
                self._screenshot_timer.stop()
            self._tray_hide_timer.stop()
            self._save_settings()
            self.hotkey_manager.unregister_all()
            self.camera_worker.stop()
            self.broadcaster.close()
            self.freetrack_broadcaster.close()
            self.gaze_overlay.hide()
            self.gaze_overlay.close()
            self.smart_blur_controller.reset()
            self.smart_blur_overlay.set_dim_opacity(0.0, allow_show=False)
            self.smart_blur_overlay.close()
            self.mouse_warper.reset()
            if self.tray_icon is not None:
                self.tray_icon.hide()
        event.accept()

"""Main Beam Eye Tracker PySide6 application window.

Preserves the dark Polish UI theme and tab architecture while routing all
camera and tracker access through ``CameraWorker``, persisting ``AppSettings``
via ``SettingsStore``, and exposing Etap 2 3D tracking, mount compensation,
5/9-point calibration, and multi-monitor selection controls.
"""

from __future__ import annotations

import os
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtGui import QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.config.mechanics_loader import MechanicsConfig, load_mechanics
from app.config.settings_store import (
    VALID_TRACKER_BACKENDS,
    AppSettings,
    SettingsStore,
)
from app.core.calibration_math import apply_gaze_calibration
from app.core.models import CalibrationProfile, Pose6DoF
from app.outputs.opentrack_udp import OpenTrackBroadcaster
from app.tracking.camera_worker import CameraWorker, tracker_display_label
from app.ui.calibration_wizard import (
    CalibrationWizard,
    calibration_accuracy_pct,
    calibration_model_label,
    calibration_quality_label,
)
from app.ui.gaze_overlay import GazeOverlayWindow
from app.ui.widgets import HeadOrientationGizmo, VideoPreviewWidget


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

        self.setWindowTitle("Beam Eye Tracker (Full Unlocked Edition)")
        self.resize(1120, 740)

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
        self._screenshot_timer: Optional[QTimer] = None

        self.apply_theme()
        self.init_ui()
        self.setup_hotkeys()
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
            QComboBox, QLineEdit, QSpinBox {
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

        self.lbl_udp_status = QLabel()
        self.lbl_udp_status.setStyleSheet(
            "color: #22c55e; font-size: 12px; font-weight: bold;"
        )
        self._refresh_udp_labels()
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

        grp_engine = QGroupBox("Silnik Śledzenia 3D (6DoF & Tęczówki)")
        eng_layout = QHBoxLayout(grp_engine)
        eng_layout.setContentsMargins(10, 10, 10, 10)
        eng_layout.setSpacing(8)

        eng_layout.addWidget(QLabel("Backend AI:"))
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
        layout.addWidget(grp_engine)

        grp_calib = QGroupBox("Kalibracja Wzroku i Pozycji")
        calib_layout = QVBoxLayout(grp_calib)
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

        calib_grid.addWidget(QLabel("Tryb:"), 0, 0)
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

        calib_grid.addWidget(QLabel("Monitor:"), 1, 0)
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

        layout.addWidget(grp_calib)

        grp_gizmo = QGroupBox("Orientacja Głowy (6DoF Live)")
        gizmo_layout = QHBoxLayout(grp_gizmo)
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

        layout.addWidget(grp_gizmo)
        layout.addStretch()

        scroll.setWidget(content)
        return scroll

    def create_camera_subtab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(12)

        grp = QGroupBox("Ustawienia Urządzenia Kamery")
        g_layout = QVBoxLayout(grp)

        g_layout.addWidget(QLabel("Wybór Urządzenia Wideo:"))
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

        btn_refresh_cams = QPushButton("Odśwież Listę Kamer")
        btn_refresh_cams.clicked.connect(self.request_camera_refresh)
        g_layout.addWidget(btn_refresh_cams)

        g_layout.addWidget(QLabel("Rozdzielczość / Częstotliwość (FPS):"))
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

        g_layout.addWidget(QLabel("Pozycja Kamery:"))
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

        g_layout.addWidget(QLabel("Kąt nachylenia kamery (Tilt):"))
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

        layout.addWidget(grp)
        layout.addStretch()
        return w

    def create_general_subtab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        grp = QGroupBox("Opcje Aplikacji")
        g_layout = QVBoxLayout(grp)

        chk_boot = QCheckBox("Uruchamiaj z systemem Windows")
        chk_boot.setChecked(True)
        g_layout.addWidget(chk_boot)

        chk_tray = QCheckBox("Minimalizuj do zasobnika systemowego (Tray)")
        chk_tray.setChecked(True)
        g_layout.addWidget(chk_tray)

        g_layout.addWidget(QLabel("Język interfejsu:"))
        cb_lang = QComboBox()
        cb_lang.addItems(["Polski (Domyślny)", "English", "Deutsch", "Français"])
        g_layout.addWidget(cb_lang)

        layout.addWidget(grp)
        layout.addStretch()
        return w

    def create_performance_subtab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        grp = QGroupBox("Optymalizacja & AI")
        g_layout = QVBoxLayout(grp)

        chk_low_lat = QCheckBox(
            "Tryb ultraniskiego opóźnienia (Low Latency Mode)"
        )
        chk_low_lat.setChecked(True)
        g_layout.addWidget(chk_low_lat)

        g_layout.addWidget(QLabel("Profil obciążenia CPU AI:"))
        cb_perf = QComboBox()
        cb_perf.addItems(
            [
                "Eco (Maksymalna oszczędność baterii)",
                "Zbalansowany",
                "Wysoka wydajność (Gaming)",
            ]
        )
        cb_perf.setCurrentIndex(2)
        g_layout.addWidget(cb_perf)

        layout.addWidget(grp)
        layout.addStretch()
        return w

    def create_hotkeys_subtab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        grp = QGroupBox("Skróty Klawiszowe")
        g_layout = QGridLayout(grp)

        g_layout.addWidget(QLabel("Wyśrodkowanie śledzenia:"), 0, 0)
        g_layout.addWidget(QLabel("<b>F12</b>"), 0, 1)

        g_layout.addWidget(QLabel("Wstrzymanie / Wznowienie:"), 1, 0)
        g_layout.addWidget(QLabel("<b>F11</b>"), 1, 1)

        g_layout.addWidget(QLabel("Przełącznik nakładki wzroku:"), 2, 0)
        g_layout.addWidget(QLabel("<b>F10</b>"), 2, 1)

        g_layout.addWidget(QLabel("Wyśrodkowanie wzroku (nakładka):"), 3, 0)
        g_layout.addWidget(QLabel("<b>Shift+F12</b>"), 3, 1)

        layout.addWidget(grp)
        layout.addStretch()
        return w

    def create_ingame_subtab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(12)

        grp = QGroupBox(
            f"Czułość i Nieliniowe Krzywe Reakcji "
            f"(Limity: ±{self.mechanics.head_yaw_max_output:.0f}° / "
            f"±{self.mechanics.head_pitch_max_output:.0f}° / "
            f"±{self.mechanics.head_roll_max_output:.0f}°)"
        )
        g_layout = QVBoxLayout(grp)

        g_layout.addWidget(QLabel("Czułość Śledzenia Głowy (Head Sensitivity):"))
        self.sld_h_sens = QSlider(Qt.Horizontal)
        self.sld_h_sens.setRange(20, 250)
        self.sld_h_sens.setValue(int(round(self.settings.head_sensitivity * 100)))
        self.lbl_h_sens = QLabel(f"{self.settings.head_sensitivity:.2f}x")
        self.sld_h_sens.valueChanged.connect(self.on_head_sensitivity_changed)
        b1 = QHBoxLayout()
        b1.addWidget(self.sld_h_sens)
        b1.addWidget(self.lbl_h_sens)
        g_layout.addLayout(b1)

        g_layout.addWidget(QLabel("Czułość Śledzenia Wzroku (Eye Sensitivity):"))
        self.sld_e_sens = QSlider(Qt.Horizontal)
        self.sld_e_sens.setRange(20, 250)
        self.sld_e_sens.setValue(int(round(self.settings.eye_sensitivity * 100)))
        self.lbl_e_sens = QLabel(f"{self.settings.eye_sensitivity:.2f}x")
        self.sld_e_sens.valueChanged.connect(self.on_eye_sensitivity_changed)
        b2 = QHBoxLayout()
        b2.addWidget(self.sld_e_sens)
        b2.addWidget(self.lbl_e_sens)
        g_layout.addLayout(b2)

        g_layout.addWidget(QLabel("Martwa Strefa (Deadzone):"))
        self.sld_dz = QSlider(Qt.Horizontal)
        self.sld_dz.setRange(0, 100)
        self.sld_dz.setValue(int(round(self.settings.deadzone_rot * 10)))
        self.lbl_dz = QLabel(f"{self.settings.deadzone_rot:.1f}°")
        self.sld_dz.valueChanged.connect(self.on_deadzone_changed)
        b3 = QHBoxLayout()
        b3.addWidget(self.sld_dz)
        b3.addWidget(self.lbl_dz)
        g_layout.addLayout(b3)

        g_layout.addWidget(QLabel("Wygładzanie Filtru 1-Euro (Smoothing):"))
        self.sld_smooth = QSlider(Qt.Horizontal)
        self.sld_smooth.setRange(0, 100)
        self.sld_smooth.setValue(int(round(self.settings.smoothing * 100)))
        self.lbl_smooth = QLabel(f"{int(round(self.settings.smoothing * 100))}%")
        self.sld_smooth.valueChanged.connect(self.on_smoothing_changed)
        b4 = QHBoxLayout()
        b4.addWidget(self.sld_smooth)
        b4.addWidget(self.lbl_smooth)
        g_layout.addLayout(b4)

        layout.addWidget(grp)
        layout.addStretch()
        return w

    def create_game_conn_subtab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        grp = QGroupBox("Transmisja Telemetrii do Gier (OpenTrack UDP)")
        g_layout = QVBoxLayout(grp)
        g_layout.setSpacing(10)

        self.chk_udp_enable = QCheckBox(
            "Włącz nadawanie OpenTrack UDP Socket (6DoF <6d)"
        )
        self.chk_udp_enable.setChecked(self.settings.udp_enabled)
        self.chk_udp_enable.toggled.connect(self.on_udp_enabled_toggled)
        g_layout.addWidget(self.chk_udp_enable)

        endpoint_grid = QGridLayout()
        endpoint_grid.addWidget(QLabel("Host docelowy (IP):"), 0, 0)
        self.edit_udp_host = QLineEdit(self.settings.udp_host)
        self.edit_udp_host.setPlaceholderText("127.0.0.1")
        self.edit_udp_host.editingFinished.connect(self.on_udp_endpoint_changed)
        endpoint_grid.addWidget(self.edit_udp_host, 0, 1)

        endpoint_grid.addWidget(QLabel("Port UDP:"), 1, 0)
        self.spin_udp_port = QSpinBox()
        self.spin_udp_port.setRange(1, 65535)
        self.spin_udp_port.setValue(self.settings.udp_port)
        self.spin_udp_port.valueChanged.connect(self.on_udp_endpoint_changed)
        endpoint_grid.addWidget(self.spin_udp_port, 1, 1)

        endpoint_grid.addWidget(QLabel("Zachowanie przy utracie twarzy:"), 2, 0)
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

        chk_ft = QCheckBox("Włącz Emulację TrackIR / FreeTrack 2.0 Enhanced")
        chk_ft.setChecked(False)
        chk_ft.setEnabled(False)
        chk_ft.setToolTip("Planowane w kolejnym etapie rozwoju.")
        g_layout.addWidget(chk_ft)

        self.lbl_udp_counter = QLabel(
            "Wysłano pakietów UDP: 0 | Format: 48 bajtów Little-Endian (6 x double)"
        )
        self.lbl_udp_counter.setStyleSheet(
            "color: #38bdf8; font-size: 13px; font-weight: bold;"
        )
        g_layout.addWidget(self.lbl_udp_counter)

        layout.addWidget(grp)
        layout.addStretch()
        return w

    def create_overlay_subtab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        grp = QGroupBox("Konfiguracja Bańki Wzroku (Gaze Overlay)")
        g_layout = QVBoxLayout(grp)
        g_layout.setSpacing(10)

        self.chk_ov_show = QCheckBox("Wyświetlaj nakładkę wzroku na pulpicie (F10)")
        self.chk_ov_show.setChecked(self.settings.overlay_enabled)
        self.chk_ov_show.toggled.connect(self.set_overlay_enabled)
        g_layout.addWidget(self.chk_ov_show)

        g_layout.addWidget(QLabel("Monitor dla nakładki i kalibracji:"))
        self.cb_overlay_screen = QComboBox()
        self._populate_screen_combo(self.cb_overlay_screen)
        self.cb_overlay_screen.currentIndexChanged.connect(
            self.on_overlay_screen_changed
        )
        g_layout.addWidget(self.cb_overlay_screen)

        g_layout.addWidget(QLabel("Rozmiar bańki (Promień):"))
        self.sld_r = QSlider(Qt.Horizontal)
        self.sld_r.setRange(15, 120)
        self.sld_r.setValue(self.settings.overlay_radius)
        self.lbl_r = QLabel(f"{self.settings.overlay_radius} px")
        self.sld_r.valueChanged.connect(self.on_overlay_radius_changed)
        r_box = QHBoxLayout()
        r_box.addWidget(self.sld_r)
        r_box.addWidget(self.lbl_r)
        g_layout.addLayout(r_box)

        g_layout.addWidget(QLabel("Przezroczystość (Alpha):"))
        self.sld_a = QSlider(Qt.Horizontal)
        self.sld_a.setRange(30, 255)
        self.sld_a.setValue(self.settings.overlay_alpha)
        self.lbl_a = QLabel(f"{self.settings.overlay_alpha} / 255")
        self.sld_a.valueChanged.connect(self.on_overlay_alpha_changed)
        a_box = QHBoxLayout()
        a_box.addWidget(self.sld_a)
        a_box.addWidget(self.lbl_a)
        g_layout.addLayout(a_box)

        g_layout.addWidget(
            QLabel("Stabilność i Płynność Nakładki (Blokada Fiksacji):")
        )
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

        g_layout.addWidget(QLabel("Kompensacja głowy VOR — Poziom (Yaw):"))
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

        g_layout.addWidget(QLabel("Kompensacja głowy VOR — Pion (Pitch):"))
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

        layout.addWidget(grp)
        layout.addStretch()
        return w

    def create_productivity_subtab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        grp = QGroupBox("Inteligentna Prywatność & Skok Kursora")
        g_layout = QVBoxLayout(grp)

        chk_warp = QCheckBox("Skok kursora myszy wzrokiem (Mouse Gaze Warp)")
        chk_warp.setChecked(False)
        g_layout.addWidget(chk_warp)

        chk_blur = QCheckBox(
            "SmartBlur - Automatyczne przyciemnianie ekranu po odwróceniu wzroku"
        )
        chk_blur.setChecked(True)
        g_layout.addWidget(chk_blur)

        layout.addWidget(grp)
        layout.addStretch()
        return w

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

    # ---------------- Interaction Slots ----------------

    def setup_hotkeys(self) -> None:
        QShortcut(QKeySequence("F12"), self, self.recenter_tracking)
        QShortcut(QKeySequence("Shift+F12"), self, self.recenter_gaze_center)
        QShortcut(QKeySequence("F11"), self, self.toggle_pause)
        QShortcut(QKeySequence("F10"), self, self.toggle_overlay)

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
        self._save_settings()

    def on_vor_gain_y_changed(self, value: int) -> None:
        clamped = max(0, min(350, int(value)))
        self.lbl_vor_gain_y.setText(f"{clamped}%")
        self.settings.calibration.head_comp_gain_y = float(clamped) / 100.0
        self.gaze_overlay.set_calibration_profile(self.settings.calibration)
        self._save_settings()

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
        self._save_settings()

    def reset_gaze_offset(self) -> None:
        """Clear manual center-screen gaze offset correction back to (0.0, 0.0)."""
        profile = self.settings.calibration
        profile.gaze_offset_x = 0.0
        profile.gaze_offset_y = 0.0
        self.gaze_overlay.set_calibration_profile(profile)
        self._refresh_gaze_offset_label()
        self._save_settings()

    @Slot(dict)
    def on_recenter_applied(self, offsets: dict) -> None:
        self.settings.calibration.recenter_offsets = dict(offsets)
        self._save_settings()

    def toggle_pause(self) -> None:
        self.is_tracking_paused = not self.is_tracking_paused
        self.btn_pause.setText(
            "Wznów (F11)" if self.is_tracking_paused else "Pauza (F11)"
        )
        self.btn_pause.setStyleSheet(
            "background-color: #f59e0b;" if self.is_tracking_paused else ""
        )

    def set_overlay_enabled(self, enabled: bool) -> None:
        """Synchronize overlay window visibility, settings, and checkbox state."""
        state = bool(enabled)
        self.settings.overlay_enabled = state
        if self.chk_ov_show.isChecked() != state:
            self.chk_ov_show.blockSignals(True)
            self.chk_ov_show.setChecked(state)
            self.chk_ov_show.blockSignals(False)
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
        self._save_settings()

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
        self._refresh_tracker_badge()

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

        self.broadcaster.send_pose(
            filtered_pose,
            lost_face_mode=self.settings.lost_face_mode,
        )
        self.lbl_udp_counter.setText(
            f"Wysłano pakietów UDP: {self.broadcaster.packet_count:,} | "
            "Format: 48 bajtów Little-Endian (6 x double)"
        )
        self._refresh_udp_labels()

        self.gaze_overlay.update_from_poses(raw_pose, filtered_pose)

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
            self._save_settings()
            self.camera_worker.stop()
            self.broadcaster.close()
            self.gaze_overlay.hide()
            self.gaze_overlay.close()
        event.accept()

"""Fullscreen 5- or 9-point gaze calibration wizard with two-phase capture.

Per-target two-phase workflow:
1. Settle phase (550 ms, amber ring): dot moves to the new target and the user's
   eyes complete the saccade; NO samples are collected.
2. Capture phase (1350 ms, violet/green ring): collects clean fixation samples
   (6-tuples for MediaPipe 3D with separated eye/head/blendshape features, or
   4-tuples for Haar/sim) while skipping lost-face and blinking frames.

Fits a standardized LOOCV ridge model via ``fit_gaze_calibration()``, reports
clear fit accuracy (%) separately from RMSE screen/angular error, and stops all
instance timers / disconnects signals cleanly on exit.
"""

from __future__ import annotations

import math
import time
from typing import Mapping, Optional

from PySide6.QtCore import QPoint, QRect, Qt, QTimer, Signal, Slot
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.core.calibration_math import fit_gaze_calibration, get_calibration_targets
from app.core.models import CalibrationProfile, Pose6DoF, default_recenter_offsets
from app.tracking.camera_worker import tracker_display_label

_TARGET_POSITION_NAMES: dict[tuple[float, float], str] = {
    (0.50, 0.50): "Środek ekranu",
    (0.10, 0.10): "Górny lewy narożnik",
    (0.50, 0.10): "Górna krawędź (środek)",
    (0.90, 0.10): "Górny prawy narożnik",
    (0.10, 0.50): "Lewa krawędź (środek)",
    (0.90, 0.50): "Prawa krawędź (środek)",
    (0.10, 0.90): "Dolny lewy narożnik",
    (0.50, 0.90): "Dolna krawędź (środek)",
    (0.90, 0.90): "Dolny prawy narożnik",
}

_MODEL_LABELS: dict[str, str] = {
    "eye_vor_linear": "Fizyczny VOR (oko + kompensacja głowy)",
    "eye_head_poly": "Wielomianowy 3D oko+głowa+blendshapes (eye_head_poly)",
    "eye_head_linear": "Liniowy 3D oko+głowa+blendshapes (eye_head_linear)",
    "poly_head": "Wielomianowy z kompensacją głowy (poly_head)",
    "linear_head": "Liniowy z kompensacją głowy (linear_head)",
    "affine": "Afiniczny 2D (affine)",
}


def calibration_accuracy_pct(profile: CalibrationProfile) -> float:
    """Return fit accuracy percentage ``[0.0..100.0]`` based on target (or sample) RMSE."""
    if not profile.calibrated or profile.point_count <= 0:
        return 0.0
    err_norm = (
        float(profile.target_rmse_norm)
        if profile.target_rmse_norm > 0.0
        else float(profile.rmse_norm)
    )
    return max(0.0, min(100.0, (1.0 - err_norm) * 100.0))


def calibration_quality_label(profile: CalibrationProfile) -> tuple[str, str]:
    """Return an honest Polish quality rating and hex color derived from measured RMSE."""
    if not profile.calibrated or profile.point_count <= 0:
        return ("Nieudana — brak próbek twarzy", "#ef4444")
    err_deg = (
        float(profile.target_rmse_deg)
        if profile.target_rmse_deg > 0.0
        else float(profile.rmse_deg)
    )
    if err_deg <= 1.5:
        return ("Doskonała", "#22c55e")
    if err_deg <= 3.0:
        return ("Dobra", "#38bdf8")
    if err_deg <= 5.0:
        return ("Umiarkowana", "#f59e0b")
    return ("Niska — zalecana powtórna kalibracja", "#ef4444")


def calibration_model_label(model_type: str) -> str:
    """Return a readable Polish label for ``CalibrationProfile.model_type``."""
    return _MODEL_LABELS.get((model_type or "").strip().lower(), model_type or "affine")


def _build_labeled_targets(num_points: int) -> list[tuple[float, float, str]]:
    coords = get_calibration_targets(num_points)
    total = len(coords)
    labeled: list[tuple[float, float, str]] = []
    for idx, (tx, ty) in enumerate(coords):
        key = (round(float(tx), 2), round(float(ty), 2))
        pos_name = _TARGET_POSITION_NAMES.get(key, f"Cel ({tx:.2f}, {ty:.2f})")
        labeled.append((float(tx), float(ty), f"Punkt {idx + 1}/{total}: {pos_name}"))
    return labeled


class GazeDotCanvas(QWidget):
    """Fullscreen dark canvas drawing settle (amber) and capture (violet/green) phases."""

    def __init__(self, wizard: CalibrationWizard) -> None:
        super().__init__(wizard)
        self.wizard = wizard
        self.tx: float = 0.5
        self.ty: float = 0.5
        self.label: str = ""
        self.badge_text: str = ""
        self.phase: str = "settle"  # "settle" | "capture" | "vor_settle" | "vor_capture"
        self.progress: float = 0.0
        self._phase_started_at: float = 0.0
        self._duration_sec: float = 0.90

    def set_target(
        self,
        x: float,
        y: float,
        label: str,
        duration_ms: int = 900,
        phase: str = "settle",
        badge_text: str = "",
    ) -> None:
        self.tx = float(x)
        self.ty = float(y)
        self.label = str(label)
        self.badge_text = str(badge_text)
        self.set_phase(phase=phase, duration_ms=duration_ms)

    def set_phase(self, phase: str, duration_ms: int) -> None:
        self.phase = (
            phase
            if phase in ("settle", "capture", "vor_settle", "vor_capture")
            else "settle"
        )
        self.progress = 0.0
        self._duration_sec = max(0.05, float(duration_ms) / 1000.0)
        self._phase_started_at = time.monotonic()
        self.update()

    def update_progress(self) -> None:
        if self._phase_started_at > 0.0:
            elapsed = time.monotonic() - self._phase_started_at
            self.progress = max(0.0, min(1.0, elapsed / self._duration_sec))
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, QColor(13, 14, 17))

        cx = int(round(self.tx * w))
        cy = int(round(self.ty * h))

        pulse = 1.0 + 0.18 * math.sin(self.wizard.pulse_phase)
        r_outer = int(round(32 * pulse))
        r_inner = 8

        if self.phase == "settle":
            # Phase 1: Gaze settling — amber ring, no sample capture yet
            painter.setPen(QPen(QColor(245, 158, 11, 240), 3))
            painter.setBrush(QColor(245, 158, 11, 55))
            painter.drawEllipse(QPoint(cx, cy), r_outer, r_outer)

            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(254, 243, 199))
            painter.drawEllipse(QPoint(cx, cy), r_inner, r_inner)

            if self.badge_text:
                badge_y = (cy - r_outer - 34) if self.ty > 0.8 else (cy + r_outer + 14)
                badge_x = max(8, min(w - 88, cx - 40))
                painter.setPen(QColor(251, 191, 36, 210))
                painter.setFont(QFont("Segoe UI", 11, QFont.Bold))
                painter.drawText(
                    QRect(badge_x, badge_y, 80, 22), Qt.AlignCenter, self.badge_text
                )
        elif self.phase == "vor_settle":
            # VOR Phase 1: Focus on center before head nod/turn capture
            painter.setPen(QPen(QColor(20, 184, 166, 240), 3))
            painter.setBrush(QColor(20, 184, 166, 55))
            painter.drawEllipse(QPoint(cx, cy), r_outer, r_outer)

            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(204, 251, 241))
            painter.drawEllipse(QPoint(cx, cy), r_inner, r_inner)

            painter.setPen(QColor(45, 212, 191))
            painter.setFont(QFont("Segoe UI", 13, QFont.Bold))
            painter.drawText(
                QRect(0, max(16, cy - 82), w, 30),
                Qt.AlignCenter,
                "Skup wzrok na środkowej kropce...",
            )
        elif self.phase == "vor_capture":
            # VOR Phase 2: Fixate on center while gently nodding/turning head
            painter.setPen(QPen(QColor(20, 184, 166, 240), 3))
            painter.setBrush(QColor(20, 184, 166, 65))
            painter.drawEllipse(QPoint(cx, cy), r_outer, r_outer)

            span_angle = int(round(self.progress * 360 * 16))
            painter.setPen(QPen(QColor(45, 212, 191), 5))
            painter.setBrush(Qt.NoBrush)
            painter.drawArc(
                cx - r_outer - 8,
                cy - r_outer - 8,
                (r_outer + 8) * 2,
                (r_outer + 8) * 2,
                90 * 16,
                -span_angle,
            )

            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(255, 255, 255))
            painter.drawEllipse(QPoint(cx, cy), r_inner, r_inner)

            painter.setPen(QColor(204, 251, 241))
            painter.setFont(QFont("Segoe UI", 13, QFont.Bold))
            painter.drawText(
                QRect(0, max(16, cy - 82), w, 30),
                Qt.AlignCenter,
                "Góra • Dół • Lewo • Prawo — patrz w kropkę",
            )
        else:
            # Phase 2: Fixation capture — violet target ring + smooth green progress arc
            painter.setPen(QPen(QColor(120, 90, 230, 240), 3))
            painter.setBrush(QColor(120, 90, 230, 60))
            painter.drawEllipse(QPoint(cx, cy), r_outer, r_outer)

            span_angle = int(round(self.progress * 360 * 16))
            painter.setPen(QPen(QColor(0, 230, 160), 5))
            painter.setBrush(Qt.NoBrush)
            painter.drawArc(
                cx - r_outer - 8,
                cy - r_outer - 8,
                (r_outer + 8) * 2,
                (r_outer + 8) * 2,
                90 * 16,
                -span_angle,
            )

            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(255, 255, 255))
            painter.drawEllipse(QPoint(cx, cy), r_inner, r_inner)

            if self.badge_text:
                badge_y = (cy - r_outer - 34) if self.ty > 0.8 else (cy + r_outer + 14)
                badge_x = max(8, min(w - 88, cx - 40))
                painter.setPen(QColor(220, 220, 230, 210))
                painter.setFont(QFont("Segoe UI", 11, QFont.Bold))
                painter.drawText(
                    QRect(badge_x, badge_y, 80, 22), Qt.AlignCenter, self.badge_text
                )

        # Subtle top-right ESC hint drawn directly on the 1:1 fullscreen canvas
        esc_rect = QRect(max(16, w - 144), 16, 128, 28)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(31, 32, 36, 190))
        painter.drawRoundedRect(esc_rect, 6, 6)
        painter.setPen(QColor(161, 161, 170))
        painter.setFont(QFont("Segoe UI", 10))
        painter.drawText(esc_rect, Qt.AlignCenter, "ESC — Anuluj")
        painter.end()


class CalibrationWizard(QDialog):
    """3-step fullscreen 5- or 9-point gaze calibration wizard with calm VOR pause."""

    calibration_completed = Signal(object)  # emits CalibrationProfile

    SETTLE_DURATION_MS: int = 900
    CAPTURE_DURATION_MS: int = 1500
    VOR_SETTLE_MS: int = 1000
    VOR_CAPTURE_MS: int = 6000

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        camera_worker=None,
        screen_index: int = 0,
        recenter_offsets: Optional[Mapping[str, float]] = None,
        num_points: int = 9,
        tracker_label: str = "",
    ) -> None:
        super().__init__(parent)
        self.num_points: int = 5 if int(num_points) <= 5 else 9
        self.settle_duration_ms: int = self.SETTLE_DURATION_MS
        self.capture_duration_ms: int = self.CAPTURE_DURATION_MS
        self.vor_settle_ms: int = self.VOR_SETTLE_MS
        self.vor_capture_ms: int = self.VOR_CAPTURE_MS
        self.tracker_label: str = str(tracker_label).strip()

        self.setWindowTitle("Kreator Kalibracji - Beam Eye Tracker")
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
        self.setModal(True)

        # Place fullscreen on the selected monitor
        screens = QApplication.screens()
        if screens:
            idx = max(0, min(len(screens) - 1, int(screen_index)))
            self.setGeometry(screens[idx].geometry())
        else:
            primary = QApplication.primaryScreen()
            if primary is not None:
                self.setGeometry(primary.geometry())

        self.setStyleSheet(
            """
            QDialog {
                background-color: #0d0e11;
                color: #ffffff;
            }
            QLabel {
                color: #e2e8f0;
            }
            QPushButton {
                background-color: #785ae6;
                color: #ffffff;
                font-weight: bold;
                border-radius: 8px;
                padding: 12px 32px;
                font-size: 15px;
                border: none;
            }
            QPushButton:hover {
                background-color: #8c6ff0;
            }
            QPushButton:disabled {
                background-color: #27272a;
                color: #71717a;
            }
            """
        )

        self.camera_worker = camera_worker
        self._frame_connected: bool = False
        self._cleaned_up: bool = False
        self._initial_recenter_offsets: dict[str, float] = (
            dict(recenter_offsets)
            if recenter_offsets is not None
            else default_recenter_offsets()
        )
        self._observed_tracker_name: str = ""
        self._use_6tuple_features: Optional[bool] = None

        self.current_step: int = 0
        self.current_point_idx: int = 0
        self.point_phase: str = "settle"  # "settle" | "capture"
        self.hold_timer: int = 0
        self.pulse_phase: float = 0.0
        self.skipped_blink_frames: int = 0
        self.fitted_profile: CalibrationProfile = CalibrationProfile(
            recenter_offsets=dict(self._initial_recenter_offsets)
        )

        # 5-point or 9-point (3x3) calibration targets from calibration_math
        self.calibration_points: list[tuple[float, float, str]] = (
            _build_labeled_targets(self.num_points)
        )
        # Per-target raw sample buckets (6-tuples for MediaPipe, 4-tuples for Haar/sim)
        self.target_samples: dict[tuple[float, float], list[tuple[float, ...]]] = {}
        # Center-fixation head-nod/turn samples for empirical VOR auto-calibration
        self.vor_samples: list[tuple[float, ...]] = []

        self.init_ui()

        # ESC key shortcut to abort calibration cleanly; Space/Enter starts VOR pause card
        self.esc_shortcut = QShortcut(QKeySequence("Escape"), self, self.reject)
        self.vor_space_shortcut = QShortcut(
            QKeySequence(Qt.Key_Space), self, self._on_vor_start_shortcut
        )
        self.vor_return_shortcut = QShortcut(
            QKeySequence(Qt.Key_Return), self, self._on_vor_start_shortcut
        )
        self.vor_enter_shortcut = QShortcut(
            QKeySequence(Qt.Key_Enter), self, self._on_vor_start_shortcut
        )

        # Instance timers (stopped cleanly in _cleanup() on reject/close/accept)
        self.point_timer = QTimer(self)
        self.point_timer.setSingleShot(True)
        self.point_timer.timeout.connect(self.on_phase_timer_finished)

        self.anim_timer = QTimer(self)
        self.anim_timer.timeout.connect(self.update_animation)
        self.anim_timer.start(30)

        if self.camera_worker is not None:
            self.camera_worker.frame_ready.connect(self.on_frame)
            self._frame_connected = True

    def init_ui(self) -> None:
        self.layout_root = QVBoxLayout(self)
        self.layout_root.setContentsMargins(50, 40, 50, 40)
        self.layout_root.setSpacing(25)

        # Top Bar with Step & ESC hint (wrapped so Step 2 hides chrome cleanly to 0px)
        self.top_chrome = QWidget()
        top_bar = QHBoxLayout(self.top_chrome)
        top_bar.setContentsMargins(0, 0, 0, 0)
        mode_tag = "9-PUNKTOWA (3×3)" if self.num_points >= 9 else "5-PUNKTOWA"
        self.header_title = QLabel(
            f"BEAM EYE TRACKER — KALIBRACJA PEŁNOEKRANOWA {mode_tag}"
        )
        self.header_title.setStyleSheet(
            "font-size: 22px; font-weight: bold; color: #ffffff; letter-spacing: 1px;"
        )
        top_bar.addWidget(self.header_title)

        top_bar.addStretch()

        self.esc_hint = QLabel("Naciśnij [ESC], aby zamknąć")
        self.esc_hint.setStyleSheet(
            "font-size: 13px; color: #71717a; background-color: #1f2024; "
            "padding: 6px 12px; border-radius: 6px;"
        )
        top_bar.addWidget(self.esc_hint)
        self.layout_root.addWidget(self.top_chrome)

        # Stepper Progress Indicator
        self.step_label = QLabel(
            "Krok 1 z 3: Ustawienie pozycji głowy i twarzy przed kamerą"
        )
        self.step_label.setStyleSheet("font-size: 15px; color: #a1a1aa;")
        self.step_label.setAlignment(Qt.AlignCenter)
        self.layout_root.addWidget(self.step_label)

        self.step_progress = QProgressBar()
        self.step_progress.setFixedHeight(6)
        self.step_progress.setRange(0, 3)
        self.step_progress.setValue(1)
        self.step_progress.setTextVisible(False)
        self.step_progress.setStyleSheet(
            """
            QProgressBar {
                background-color: #27272a;
                border-radius: 3px;
            }
            QProgressBar::chunk {
                background-color: #785ae6;
                border-radius: 3px;
            }
            """
        )
        self.layout_root.addWidget(self.step_progress)

        # Central Stacked Area
        self.stack = QStackedWidget()
        self.layout_root.addWidget(self.stack, 1)

        # ---- Step 1: Alignment Page ----
        self.page_align = QWidget()
        p1_layout = QVBoxLayout(self.page_align)
        p1_layout.setAlignment(Qt.AlignCenter)
        p1_layout.setSpacing(20)

        self.align_cam_view = QLabel()
        self.align_cam_view.setFixedSize(560, 380)
        self.align_cam_view.setStyleSheet(
            "background-color: #16171a; border: 2px solid #3f3f46; border-radius: 12px;"
        )
        self.align_cam_view.setAlignment(Qt.AlignCenter)
        p1_layout.addWidget(self.align_cam_view)

        self.align_status = QLabel(
            "Usiądź wygodnie na wprost ekranu i spójrz w obiektyw kamery."
        )
        self.align_status.setStyleSheet("font-size: 16px; color: #e4e4e7;")
        self.align_status.setAlignment(Qt.AlignCenter)
        p1_layout.addWidget(self.align_status)

        self.align_progress = QProgressBar()
        self.align_progress.setFixedSize(450, 12)
        self.align_progress.setRange(0, 100)
        self.align_progress.setValue(0)
        self.align_progress.setTextVisible(False)
        self.align_progress.setStyleSheet(
            """
            QProgressBar { background-color: #27272a; border-radius: 6px; }
            QProgressBar::chunk { background-color: #22c55e; border-radius: 6px; }
            """
        )
        p1_layout.addWidget(self.align_progress)

        self.align_instructions = QLabel(
            f"1. Najpierw spójrz kolejno na {self.num_points} punktów "
            "(trzymaj głowę nieruchomo, ruszaj tylko oczami).<br>"
            "2. Następnie na chwilę zatrzymamy się na środku na test ruchów głowy (VOR)."
        )
        self.align_instructions.setWordWrap(True)
        self.align_instructions.setAlignment(Qt.AlignCenter)
        self.align_instructions.setStyleSheet(
            "font-size: 14px; color: #a1a1aa; background-color: #16171b; "
            "border: 1px solid #27272a; border-radius: 8px; padding: 12px 20px; "
            "max-width: 640px;"
        )
        p1_layout.addWidget(self.align_instructions)

        self.stack.addWidget(self.page_align)

        # ---- Step 2A: Fullscreen Gaze Dots Canvas ----
        self.page_gaze = GazeDotCanvas(self)
        self.stack.addWidget(self.page_gaze)

        # ---- Step 2B: Calm Pause & Instruction Card before VOR Step ----
        self.page_vor_intro = QWidget()
        p_vor_layout = QVBoxLayout(self.page_vor_intro)
        p_vor_layout.setAlignment(Qt.AlignCenter)
        p_vor_layout.setSpacing(22)

        vor_card = QWidget()
        vor_card.setMaximumWidth(640)
        vor_card.setStyleSheet(
            "background-color: #16171b; border: 1px solid #27272a; border-radius: 14px;"
        )
        vc_layout = QVBoxLayout(vor_card)
        vc_layout.setContentsMargins(36, 32, 36, 32)
        vc_layout.setSpacing(18)

        vor_title = QLabel("Część 2: Kompensacja ruchów głowy (6 sekund)")
        vor_title.setAlignment(Qt.AlignCenter)
        vor_title.setStyleSheet(
            "font-size: 22px; font-weight: bold; color: #2dd4bf; border: none;"
        )
        vc_layout.addWidget(vor_title)

        vor_desc = QLabel(
            "Za chwilę pojawi się kropka na środku ekranu.\n"
            "Patrz CAŁY CZAS w kropkę i powoli kiwnij głową:\n"
            "góra → dół → lewo → prawo (nie odrywaj wzroku od kropki)."
        )
        vor_desc.setWordWrap(True)
        vor_desc.setAlignment(Qt.AlignCenter)
        vor_desc.setStyleSheet(
            "font-size: 16px; color: #e4e4e7; line-height: 1.6; border: none;"
        )
        vc_layout.addWidget(vor_desc)

        vor_btns = QHBoxLayout()
        vor_btns.setSpacing(14)
        vor_btns.setAlignment(Qt.AlignCenter)

        self.btn_vor_skip = QPushButton("Pomiń (użyj domyślnej)")
        self.btn_vor_skip.setStyleSheet(
            "background-color: #27272a; color: #d4d4d8; padding: 12px 24px;"
        )
        self.btn_vor_skip.clicked.connect(self._skip_vor_phase)
        vor_btns.addWidget(self.btn_vor_skip)

        self.btn_vor_start = QPushButton("Rozpocznij (6 s)")
        self.btn_vor_start.setStyleSheet(
            "background-color: #14b8a6; color: #042f2e; font-weight: bold; padding: 12px 28px;"
        )
        self.btn_vor_start.clicked.connect(self._start_vor_phase)
        vor_btns.addWidget(self.btn_vor_start)

        vc_layout.addLayout(vor_btns)

        vor_hint = QLabel("Naciśnij [Spacja] lub [Enter], aby rozpocząć • [ESC] aby anulować")
        vor_hint.setAlignment(Qt.AlignCenter)
        vor_hint.setStyleSheet("font-size: 12px; color: #71717a; border: none;")
        vc_layout.addWidget(vor_hint)

        p_vor_layout.addWidget(vor_card)
        self.stack.addWidget(self.page_vor_intro)

        # ---- Step 3: Results Summary Page ----
        self.page_result = QWidget()
        p3_layout = QVBoxLayout(self.page_result)
        p3_layout.setAlignment(Qt.AlignCenter)
        p3_layout.setSpacing(20)

        self.res_icon = QLabel("✓")
        self.res_icon.setStyleSheet(
            "font-size: 72px; color: #22c55e; font-weight: bold;"
        )
        self.res_icon.setAlignment(Qt.AlignCenter)
        p3_layout.addWidget(self.res_icon)

        self.res_title = QLabel("Kalibracja Pełnoekranowa Ukończona")
        self.res_title.setStyleSheet(
            "font-size: 24px; font-weight: bold; color: #ffffff;"
        )
        self.res_title.setAlignment(Qt.AlignCenter)
        p3_layout.addWidget(self.res_title)

        self.res_detail = QLabel("Obliczanie wyników kalibracji...")
        self.res_detail.setStyleSheet(
            "font-size: 16px; color: #d4d4d8; line-height: 1.8;"
        )
        self.res_detail.setAlignment(Qt.AlignCenter)
        p3_layout.addWidget(self.res_detail)

        self.stack.addWidget(self.page_result)

        # Bottom Action Bar (wrapped so Step 2 hides chrome cleanly to 0px)
        self.bottom_chrome = QWidget()
        bottom_box = QHBoxLayout(self.bottom_chrome)
        bottom_box.setContentsMargins(0, 0, 0, 0)
        self.btn_cancel = QPushButton("Anuluj (ESC)")
        self.btn_cancel.setStyleSheet("background-color: #27272a; color: #a1a1aa;")
        self.btn_cancel.clicked.connect(self.reject)
        bottom_box.addWidget(self.btn_cancel)

        bottom_box.addStretch()

        self.btn_action = QPushButton("Przejdź do Kalibracji Wzroku")
        self.btn_action.setEnabled(False)
        self.btn_action.clicked.connect(self.on_action_clicked)
        bottom_box.addWidget(self.btn_action)

        self.layout_root.addWidget(self.bottom_chrome)

    @Slot(QImage, object, object)
    def on_frame(
        self,
        img: QImage,
        raw_pose: Pose6DoF,
        filtered_pose: Pose6DoF,
    ) -> None:
        """Consume raw pose strictly (never filtered/recalibrated pose)."""
        if self._cleaned_up:
            return

        if raw_pose.tracker_name:
            self._observed_tracker_name = raw_pose.tracker_name

        if self.current_step == 0:
            pix = QPixmap.fromImage(img).scaled(
                self.align_cam_view.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            painter = QPainter(pix)
            painter.setRenderHint(QPainter.Antialiasing)
            pen_color = (
                QColor(34, 197, 94)
                if raw_pose.face_detected
                else QColor(239, 68, 68)
            )
            painter.setPen(QPen(pen_color, 3, Qt.DashLine))
            painter.drawEllipse(pix.rect().center(), 95, 130)
            painter.end()

            self.align_cam_view.setPixmap(pix)

            if (
                raw_pose.face_detected
                and abs(raw_pose.yaw) < 22.0
                and abs(raw_pose.pitch) < 22.0
            ):
                self.hold_timer = min(100, self.hold_timer + 4)
                self.align_status.setText(
                    f"Twarz ustabilizowana! Trzymaj nieruchomo... ({self.hold_timer}%)"
                )
                self.align_status.setStyleSheet(
                    "font-size: 16px; color: #22c55e; font-weight: bold;"
                )
                self.align_progress.setValue(self.hold_timer)
                if self.hold_timer >= 100:
                    self.btn_action.setEnabled(True)
                    self.btn_action.setText(
                        f"Rozpocznij Kalibrację ({self.num_points} pkt)"
                    )
            else:
                self.hold_timer = max(0, self.hold_timer - 2)
                self.align_progress.setValue(self.hold_timer)
                self.align_status.setText(
                    "Dopasuj twarz do owalnej ramki na wprost kamery."
                )
                self.align_status.setStyleSheet("font-size: 16px; color: #f59e0b;")

        elif self.current_step == 1:
            # Never collect samples during settle phases
            if self.point_phase not in ("capture", "vor_capture"):
                return
            if not raw_pose.face_detected:
                return
            if raw_pose.is_blinking:
                self.skipped_blink_frames += 1
                return

            if self.point_phase == "vor_capture":
                if self._use_6tuple_features:
                    self.vor_samples.append(
                        (
                            float(raw_pose.eye_gaze_x),
                            float(raw_pose.eye_gaze_y),
                            float(raw_pose.yaw),
                            float(raw_pose.pitch),
                            float(raw_pose.blend_gaze_x),
                            float(raw_pose.blend_gaze_y),
                        )
                    )
                return

            if 0 <= self.current_point_idx < len(self.calibration_points):
                tx, ty, _ = self.calibration_points[self.current_point_idx]
                key = (tx, ty)
                if self._use_6tuple_features is None:
                    self._use_6tuple_features = (
                        raw_pose.tracker_name == "mediapipe"
                    )

                if self._use_6tuple_features:
                    sample: tuple[float, ...] = (
                        float(raw_pose.eye_gaze_x),
                        float(raw_pose.eye_gaze_y),
                        float(raw_pose.yaw),
                        float(raw_pose.pitch),
                        float(raw_pose.blend_gaze_x),
                        float(raw_pose.blend_gaze_y),
                    )
                else:
                    sample = (
                        float(raw_pose.gaze_x),
                        float(raw_pose.gaze_y),
                        float(raw_pose.yaw),
                        float(raw_pose.pitch),
                    )
                self.target_samples.setdefault(key, []).append(sample)

    def update_animation(self) -> None:
        self.pulse_phase += 0.08
        if self.current_step == 1:
            self.page_gaze.update_progress()

    def _set_fullscreen_canvas_mode(self, active: bool) -> None:
        """Toggle true 1:1 monitor-spanning canvas in Step 2 (zero chrome/margins)."""
        show_chrome = not bool(active)
        self.top_chrome.setVisible(show_chrome)
        self.header_title.setVisible(show_chrome)
        self.esc_hint.setVisible(show_chrome)
        self.step_label.setVisible(show_chrome)
        self.step_progress.setVisible(show_chrome)
        self.bottom_chrome.setVisible(show_chrome)
        self.btn_cancel.setVisible(show_chrome)
        self.btn_action.setVisible(show_chrome)

        if active:
            self.layout_root.setContentsMargins(0, 0, 0, 0)
            self.layout_root.setSpacing(0)
        else:
            self.layout_root.setContentsMargins(50, 40, 50, 40)
            self.layout_root.setSpacing(25)

    def _start_target_sequence(self, retry: bool = False) -> None:
        self.current_step = 1
        self.step_label.setText(
            "Krok 2 z 3: Powtórzenie kalibracji — skup wzrok na punktach"
            if retry
            else f"Krok 2 z 3: Skup wzrok kolejno na {self.num_points} pulsujących punktach ekranu"
        )
        self.step_progress.setValue(2)
        self._set_fullscreen_canvas_mode(True)
        self.stack.setCurrentWidget(self.page_gaze)
        self.current_point_idx = 0
        self.point_phase = "settle"
        self.skipped_blink_frames = 0
        self._use_6tuple_features = None
        self.target_samples = {
            (pt[0], pt[1]): [] for pt in self.calibration_points
        }
        self.vor_samples = []
        self.advance_gaze_point()

    def on_action_clicked(self) -> None:
        if self.current_step == 0:
            self._start_target_sequence(retry=False)
        elif self.current_step == 2:
            if self.fitted_profile.calibrated:
                self.calibration_completed.emit(self.fitted_profile)
                self.accept()
            else:
                self._start_target_sequence(retry=True)

    def advance_gaze_point(self) -> None:
        if self._cleaned_up:
            return

        if self.current_point_idx >= len(self.calibration_points):
            if self._use_6tuple_features:
                self._show_vor_intro()
            else:
                self._finish_calibration()
            return

        # Phase 1: Gaze settling (amber ring, no samples collected)
        tx, ty, label = self.calibration_points[self.current_point_idx]
        badge = f"{self.current_point_idx + 1}/{len(self.calibration_points)}"
        self.point_phase = "settle"
        self.page_gaze.set_target(
            tx,
            ty,
            label,
            duration_ms=self.settle_duration_ms,
            phase="settle",
            badge_text=badge,
        )
        self.point_timer.start(self.settle_duration_ms)

    def _show_vor_intro(self) -> None:
        """Pause calmly on a centered instruction card before starting the 6s VOR step."""
        if self._cleaned_up:
            return
        self.point_timer.stop()
        self.point_phase = "vor_intro"
        self.stack.setCurrentWidget(self.page_vor_intro)
        self.btn_vor_start.setFocus()

    def _on_vor_start_shortcut(self) -> None:
        if (
            self._cleaned_up
            or self.current_step != 1
            or self.point_phase != "vor_intro"
        ):
            return
        if self.btn_vor_skip.hasFocus():
            self._skip_vor_phase()
        else:
            self._start_vor_phase()

    def _skip_vor_phase(self) -> None:
        if self._cleaned_up or self.point_phase != "vor_intro":
            return
        self.vor_samples = []
        self._finish_calibration()

    def _start_vor_phase(self) -> None:
        """Start 1.0s settle + 6.0s center-dot head nod/turn VOR auto-calibration."""
        if self._cleaned_up or self.point_phase != "vor_intro":
            return
        self.vor_samples = []
        self.point_phase = "vor_settle"
        self.stack.setCurrentWidget(self.page_gaze)
        self.page_gaze.set_target(
            0.50,
            0.50,
            "Kompensacja głowy (VOR)",
            duration_ms=self.vor_settle_ms,
            phase="vor_settle",
            badge_text="",
        )
        self.point_timer.start(self.vor_settle_ms)

    def on_phase_timer_finished(self) -> None:
        if self._cleaned_up or self.current_step != 1:
            return

        if self.point_phase == "settle":
            # Transition to Phase 2: Fixation capture (violet/green ring)
            self.point_phase = "capture"
            self.page_gaze.set_phase(
                phase="capture",
                duration_ms=self.capture_duration_ms,
            )
            self.point_timer.start(self.capture_duration_ms)
            return

        if self.point_phase == "capture":
            self.current_point_idx += 1
            self.advance_gaze_point()
            return

        if self.point_phase == "vor_settle":
            self.point_phase = "vor_capture"
            self.page_gaze.set_phase(
                phase="vor_capture",
                duration_ms=self.vor_capture_ms,
            )
            self.point_timer.start(self.vor_capture_ms)
            return

        self._finish_calibration()

    def _finish_calibration(self) -> None:
        self.point_timer.stop()
        self.current_step = 2
        self._set_fullscreen_canvas_mode(False)
        self.step_progress.setValue(3)
        self.stack.setCurrentWidget(self.page_result)

        self.fitted_profile = fit_gaze_calibration(
            self.target_samples,
            recenter_offsets=dict(self._initial_recenter_offsets),
            vor_samples=self.vor_samples if self.vor_samples else None,
        )
        total_samples = sum(len(v) for v in self.target_samples.values())
        quality_text, quality_color = calibration_quality_label(self.fitted_profile)
        acc_pct = calibration_accuracy_pct(self.fitted_profile)

        target_err_norm = (
            float(self.fitted_profile.target_rmse_norm)
            if self.fitted_profile.target_rmse_norm > 0.0
            else float(self.fitted_profile.rmse_norm)
        )
        target_err_deg = (
            float(self.fitted_profile.target_rmse_deg)
            if self.fitted_profile.target_rmse_deg > 0.0
            else float(self.fitted_profile.rmse_deg)
        )

        mode_str = (
            "9 pkt (siatka 3×3)"
            if self.fitted_profile.calibration_mode == "9pt" or self.num_points >= 9
            else "5 pkt"
        )
        model_str = calibration_model_label(self.fitted_profile.model_type)
        engine_str = (
            self.tracker_label
            or (
                tracker_display_label(self._observed_tracker_name)
                if self._observed_tracker_name
                else "Nieznany"
            )
        )

        vor_x_pct = self.fitted_profile.effective_head_comp_gain_x() * 100.0
        vor_y_pct = self.fitted_profile.effective_head_comp_gain_y() * 100.0
        vor_status = (
            f"zmierzono automatycznie, próbek VOR: {len(self.vor_samples)}"
            if self.fitted_profile.vor_calibrated
            else "domyślne (zbyt mały ruch głowy lub tryb bez VOR)"
        )

        if self.fitted_profile.calibrated:
            self.step_label.setText("Krok 3 z 3: Kalibracja zakończona")
            self.res_icon.setText("✓")
            self.res_icon.setStyleSheet(
                f"font-size: 72px; color: {quality_color}; font-weight: bold;"
            )
            self.res_title.setText("Kalibracja Pełnoekranowa Ukończona")
            self.res_detail.setText(
                f"Dokładność dopasowania: <b style='color: {quality_color};'>"
                f"{acc_pct:.1f}% ({quality_text})</b><br>"
                f"Błąd ekranu (RMSE): <b>{target_err_norm * 100.0:.1f}% (~{target_err_deg:.2f}°)</b><br>"
                f"Rozrzut próbek (RMSE): <b>{self.fitted_profile.rmse_norm * 100.0:.1f}% "
                f"(~{self.fitted_profile.rmse_deg:.2f}°)</b><br>"
                f"VOR Poziom: <b>{vor_x_pct:.0f}%</b> | VOR Pion: <b>{vor_y_pct:.0f}%</b> "
                f"({vor_status})<br>"
                f"Tryb: <b>{mode_str}</b> | Model: <b>{model_str}</b><br>"
                f"Aktywny silnik: <b>{engine_str}</b> | "
                f"Punkty: <b>{self.fitted_profile.point_count} / {len(self.calibration_points)}</b> "
                f"(próbek: {total_samples}, pominięto mrugnięcia: {self.skipped_blink_frames})"
            )
            self.btn_action.setText("Zapisz i Zastosuj Profil")
            self.btn_action.setEnabled(True)
            self.btn_action.setVisible(True)
        else:
            self.step_label.setText(
                "Krok 3 z 3: Nie zebrano wystarczających próbek twarzy"
            )
            self.res_icon.setText("!")
            self.res_icon.setStyleSheet(
                "font-size: 72px; color: #ef4444; font-weight: bold;"
            )
            self.res_title.setText("Kalibracja Nieudana")
            self.res_detail.setText(
                f"Jakość dopasowania: <b style='color: #ef4444;'>{quality_text}</b><br>"
                f"Tryb: <b>{mode_str}</b> | Silnik: <b>{engine_str}</b><br>"
                f"Zebrane punkty: <b>0 / {len(self.calibration_points)}</b> "
                f"(próbek: {total_samples})<br>"
                "Upewnij się, że twarz jest dobrze widoczna w kamerze i spróbuj ponownie."
            )
            self.btn_action.setText("Spróbuj Ponownie")
            self.btn_action.setEnabled(True)
            self.btn_action.setVisible(True)

    def _cleanup(self) -> None:
        if self._cleaned_up:
            return
        self._cleaned_up = True
        self.point_timer.stop()
        self.anim_timer.stop()
        if self._frame_connected and self.camera_worker is not None:
            try:
                self.camera_worker.frame_ready.disconnect(self.on_frame)
            except (RuntimeError, TypeError):
                pass
            self._frame_connected = False

    def accept(self) -> None:
        self._cleanup()
        super().accept()

    def reject(self) -> None:
        self._cleanup()
        super().reject()

    def closeEvent(self, event) -> None:
        self._cleanup()
        super().closeEvent(event)

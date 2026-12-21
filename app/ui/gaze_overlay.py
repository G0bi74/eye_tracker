"""Click-through translucent fullscreen desktop gaze overlay window.

Uses ``apply_gaze_calibration()`` from ``app.core.calibration_math`` with the
unified screen-space Y-down gaze convention (``+gaze_x`` right, ``+gaze_y`` down),
passes head ``yaw``/``pitch`` for head-compensated calibration models, freezes
gaze position while blinking, and supports multi-monitor placement via
``screen_index``.
"""

from __future__ import annotations

import time
from typing import Optional

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget

from app.config.settings_store import AppSettings
from app.core.calibration_math import apply_gaze_calibration
from app.core.filters import OneEuroFilter
from app.core.models import CalibrationProfile, Pose6DoF


class GazeOverlayWindow(QWidget):
    """Translucent always-on-top click-through bubble tracking the user's gaze."""

    def __init__(
        self,
        screen_index: int = 0,
        calibration_profile: Optional[CalibrationProfile] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)

        self.radius: int = 45
        self.color_r: int = 120
        self.color_g: int = 90
        self.color_b: int = 230
        self.alpha: int = 180

        self.gaze_x_norm: float = 0.5
        self.gaze_y_norm: float = 0.5
        self.visible_enabled: bool = True
        self.screen_index: int = 0
        self.calibration_profile: CalibrationProfile = (
            calibration_profile
            if calibration_profile is not None
            else CalibrationProfile()
        )

        # Light 1-Euro smoothing for calibrated raw-pose gaze screen coordinates
        self._sx_filter = OneEuroFilter(min_cutoff=1.8, beta=0.4)
        self._sy_filter = OneEuroFilter(min_cutoff=1.8, beta=0.4)

        self.set_screen_index(screen_index)

    def set_screen_index(self, screen_index: int) -> int:
        """Move and resize overlay to match ``QApplication.screens()[screen_index]``."""
        screens = QApplication.screens()
        if screens:
            clamped = max(0, min(len(screens) - 1, int(screen_index)))
            self.screen_index = clamped
            self.setGeometry(screens[clamped].geometry())
            return clamped

        primary = QApplication.primaryScreen()
        self.screen_index = 0
        if primary is not None:
            self.setGeometry(primary.geometry())
        return 0

    def set_calibration_profile(
        self, profile: Optional[CalibrationProfile]
    ) -> None:
        """Update the calibration profile and reset screen-coord filters."""
        self.calibration_profile = (
            profile if profile is not None else CalibrationProfile()
        )
        self._sx_filter.reset()
        self._sy_filter.reset()

    def set_appearance(
        self,
        radius: Optional[int] = None,
        alpha: Optional[int] = None,
        color_rgb: Optional[tuple[int, int, int]] = None,
    ) -> None:
        """Update bubble radius, opacity, and RGB color."""
        if radius is not None:
            self.radius = max(8, min(250, int(radius)))
        if alpha is not None:
            self.alpha = max(10, min(255, int(alpha)))
        if color_rgb is not None and len(color_rgb) >= 3:
            self.color_r = max(0, min(255, int(color_rgb[0])))
            self.color_g = max(0, min(255, int(color_rgb[1])))
            self.color_b = max(0, min(255, int(color_rgb[2])))
        if self.visible_enabled:
            self.update()

    def set_overlay_visible(self, enabled: bool) -> None:
        """Explicitly show or hide the overlay window in sync with UI state."""
        self.visible_enabled = bool(enabled)
        if self.visible_enabled:
            self.show()
            self.update()
        else:
            self.hide()

    def apply_settings(
        self,
        settings: AppSettings,
        allow_show: bool = True,
    ) -> None:
        """Sync geometry, appearance, calibration, and visibility from ``AppSettings``."""
        self.set_screen_index(settings.overlay_screen_index)
        self.set_appearance(
            radius=settings.overlay_radius,
            alpha=settings.overlay_alpha,
            color_rgb=settings.overlay_color_rgb,
        )
        self.set_calibration_profile(settings.calibration)
        self.set_overlay_visible(bool(settings.overlay_enabled and allow_show))

    def set_normalized_gaze(self, sx: float, sy: float) -> None:
        """Set normalized screen coordinates ``(sx, sy)`` directly in ``[0.0, 1.0]``."""
        self.gaze_x_norm = max(0.0, min(1.0, float(sx)))
        self.gaze_y_norm = max(0.0, min(1.0, float(sy)))
        if self.visible_enabled:
            self.update()

    def set_gaze(
        self,
        gx: float,
        gy: float,
        profile: Optional[CalibrationProfile] = None,
        yaw: float = 0.0,
        pitch: float = 0.0,
    ) -> None:
        """Map gaze ``(gx, gy)`` via ``apply_gaze_calibration()`` and repaint."""
        prof = profile if profile is not None else self.calibration_profile
        sx, sy = apply_gaze_calibration(
            gx, gy, prof, clamp=True, yaw=yaw, pitch=pitch
        )
        self.set_normalized_gaze(sx, sy)

    def update_from_poses(
        self,
        raw_pose: Pose6DoF,
        filtered_pose: Pose6DoF,
    ) -> None:
        """Update bubble position from raw (when calibrated) or filtered pose.

        Freezes target position when face is lost or ``raw_pose.is_blinking`` is
        True so blinking never causes spurious gaze jumps. When calibrated, passes
        ``yaw`` and ``pitch`` from ``raw_pose`` to ``apply_gaze_calibration()``
        and smooths screen coordinates with 1-Euro filters.
        """
        if not raw_pose.face_detected or raw_pose.is_blinking:
            return

        if self.calibration_profile.calibrated:
            raw_sx, raw_sy = apply_gaze_calibration(
                raw_pose.gaze_x,
                raw_pose.gaze_y,
                self.calibration_profile,
                clamp=True,
                yaw=raw_pose.yaw,
                pitch=raw_pose.pitch,
            )
            now = time.monotonic()
            sx = self._sx_filter.filter(now, raw_sx)
            sy = self._sy_filter.filter(now, raw_sy)
            self.set_normalized_gaze(sx, sy)
        else:
            sx, sy = apply_gaze_calibration(
                filtered_pose.gaze_x,
                filtered_pose.gaze_y,
                None,
                clamp=True,
                yaw=filtered_pose.yaw,
                pitch=filtered_pose.pitch,
            )
            self.set_normalized_gaze(sx, sy)

    def paintEvent(self, event) -> None:
        if not self.visible_enabled:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        gx = int(round(self.gaze_x_norm * w))
        gy = int(round(self.gaze_y_norm * h))

        base_color = QColor(self.color_r, self.color_g, self.color_b, self.alpha)
        ring_color = QColor(255, 255, 255, min(255, self.alpha + 40))

        painter.setPen(QPen(ring_color, 2))
        painter.setBrush(base_color)
        painter.drawEllipse(QPoint(gx, gy), self.radius, self.radius)

        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(255, 255, 255, 220))
        painter.drawEllipse(QPoint(gx, gy), 4, 4)
        painter.end()

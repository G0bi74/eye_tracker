"""Click-through translucent fullscreen desktop gaze overlay window.

Uses ``apply_gaze_calibration()`` from ``app.core.calibration_math`` with the
unified screen-space Y-down gaze convention (``+gaze_x`` right, ``+gaze_y`` down),
forwards head ``yaw``/``pitch`` plus separated eye & blendshape gaze features,
smooths screen coordinates through the 2-state ``GazeFixationFilter``, animates
at 60 Hz with framerate-independent exponential smoothing, freezes position
during blinks, and supports multi-monitor placement via ``screen_index``.
"""

from __future__ import annotations

import ctypes
import math
import sys
import time
from typing import Optional

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget

from app.config.settings_store import AppSettings
from app.core.calibration_math import apply_gaze_calibration
from app.core.filters import (
    GazeFixationFilter,
    OneEuroFilter,
    create_gaze_screen_filter,
)
from app.core.models import CalibrationProfile, Pose6DoF


class GazeOverlayWindow(QWidget):
    """Translucent always-on-top click-through bubble tracking the user's gaze."""

    ANIM_INTERVAL_MS: int = 16  # ~60 Hz display interpolation
    TAU_LOCKED_SEC: float = 0.10
    TAU_UNLOCKED_SEC: float = 0.038
    STOP_EPSILON: float = 0.0005

    WDA_NONE: int = 0x00000000
    WDA_MONITOR: int = 0x00000001
    WDA_EXCLUDEFROMCAPTURE: int = 0x00000011

    def __init__(
        self,
        screen_index: int = 0,
        calibration_profile: Optional[CalibrationProfile] = None,
        smoothing: float = 0.5,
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
        self._target_x: float = 0.5
        self._target_y: float = 0.5
        self._last_anim_time: float = time.monotonic()

        self.visible_enabled: bool = False
        self.hide_from_capture: bool = False
        self.screen_index: int = 0
        self.calibration_profile: CalibrationProfile = (
            calibration_profile
            if calibration_profile is not None
            else CalibrationProfile()
        )

        # Adaptive 2-state fixation/saccade screen-space filter
        self._screen_filter: GazeFixationFilter = create_gaze_screen_filter(
            smoothing=smoothing
        )

        # Dedicated 1-Euro smoothing for raw head yaw/pitch before VOR compensation
        self._yaw_filter: OneEuroFilter = OneEuroFilter(
            min_cutoff=1.2,
            beta=0.06,
            d_cutoff=1.0,
            adaptive_importance=0.5,
            steady_speed_ref=6.0,
        )
        self._pitch_filter: OneEuroFilter = OneEuroFilter(
            min_cutoff=1.2,
            beta=0.06,
            d_cutoff=1.0,
            adaptive_importance=0.5,
            steady_speed_ref=6.0,
        )

        # Lightweight 60 Hz display interpolation timer (runs only while visible)
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(self.ANIM_INTERVAL_MS)
        self._anim_timer.timeout.connect(self._on_anim_tick)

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

    def set_smoothing(self, smoothing: float) -> None:
        """Update adaptive fixation/saccade filter smoothing in ``[0.0..1.0]``."""
        self._screen_filter.set_smoothing(smoothing)

    def set_calibration_profile(
        self, profile: Optional[CalibrationProfile]
    ) -> None:
        """Update the calibration profile and reset screen & head-angle filters."""
        self.calibration_profile = (
            profile if profile is not None else CalibrationProfile()
        )
        self._screen_filter.reset()
        self._yaw_filter.reset()
        self._pitch_filter.reset()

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

    def set_hide_from_capture(self, enabled: bool) -> bool:
        """Exclude the overlay window from OBS / screen capture on Windows.

        Uses Win32 ``SetWindowDisplayAffinity`` with ``WDA_EXCLUDEFROMCAPTURE``
        (falling back to ``WDA_MONITOR`` on older Windows 10 builds). Safe no-op
        returning ``False`` on non-Windows platforms or if the HWND is unavailable.
        """
        self.hide_from_capture = bool(enabled)
        if sys.platform != "win32":
            return False

        try:
            hwnd = int(self.winId())
            if hwnd == 0:
                return False
            user32 = ctypes.windll.user32
            user32.SetWindowDisplayAffinity.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            user32.SetWindowDisplayAffinity.restype = ctypes.c_int
            if self.hide_from_capture:
                ok = bool(
                    user32.SetWindowDisplayAffinity(
                        hwnd, self.WDA_EXCLUDEFROMCAPTURE
                    )
                )
                if not ok:
                    ok = bool(
                        user32.SetWindowDisplayAffinity(hwnd, self.WDA_MONITOR)
                    )
                return ok
            return bool(user32.SetWindowDisplayAffinity(hwnd, self.WDA_NONE))
        except Exception:
            return False

    def set_overlay_visible(self, enabled: bool) -> None:
        """Explicitly show or hide the overlay window and manage the 60 Hz timer."""
        self.visible_enabled = bool(enabled)
        if self.visible_enabled:
            self._last_anim_time = time.monotonic()
            if not self._anim_timer.isActive():
                self._anim_timer.start()
            self.show()
            if self.hide_from_capture:
                self.set_hide_from_capture(True)
            self.update()
        else:
            self._anim_timer.stop()
            self.hide()

    def apply_settings(
        self,
        settings: AppSettings,
        allow_show: bool = True,
    ) -> None:
        """Sync geometry, appearance, smoothing, calibration, capture affinity, and visibility."""
        self.set_screen_index(settings.overlay_screen_index)
        self.set_appearance(
            radius=settings.overlay_radius,
            alpha=settings.overlay_alpha,
            color_rgb=settings.overlay_color_rgb,
        )
        self.set_smoothing(settings.smoothing)
        self.set_calibration_profile(settings.calibration)
        self.hide_from_capture = bool(settings.overlay_hide_from_capture)
        self.set_overlay_visible(bool(settings.overlay_enabled and allow_show))
        if allow_show:
            self.set_hide_from_capture(self.hide_from_capture)

    def set_normalized_gaze(self, sx: float, sy: float) -> None:
        """Set displayed and target normalized screen coordinates immediately."""
        clamped_x = max(0.0, min(1.0, float(sx)))
        clamped_y = max(0.0, min(1.0, float(sy)))
        self._target_x = clamped_x
        self._target_y = clamped_y
        self.gaze_x_norm = clamped_x
        self.gaze_y_norm = clamped_y
        if self.visible_enabled:
            self.update()

    def _set_target_gaze(self, sx: float, sy: float) -> None:
        """Update target gaze coordinates for 60 Hz smooth interpolation."""
        clamped_x = max(0.0, min(1.0, float(sx)))
        clamped_y = max(0.0, min(1.0, float(sy)))
        self._target_x = clamped_x
        self._target_y = clamped_y
        if not self._anim_timer.isActive():
            self.gaze_x_norm = clamped_x
            self.gaze_y_norm = clamped_y

    def _on_anim_tick(self) -> None:
        """Interpolate displayed bubble smoothly at 60 Hz toward filtered target."""
        now = time.monotonic()
        dt = max(0.001, min(0.1, now - self._last_anim_time))
        self._last_anim_time = now

        if not self.visible_enabled:
            return

        dx = self._target_x - self.gaze_x_norm
        dy = self._target_y - self.gaze_y_norm
        if math.hypot(dx, dy) < self.STOP_EPSILON:
            return

        tau = (
            self.TAU_LOCKED_SEC
            if self._screen_filter.is_locked
            else self.TAU_UNLOCKED_SEC
        )
        factor = 1.0 - math.exp(-dt / tau)
        self.gaze_x_norm = max(0.0, min(1.0, self.gaze_x_norm + dx * factor))
        self.gaze_y_norm = max(0.0, min(1.0, self.gaze_y_norm + dy * factor))
        self.update()

    def set_gaze(
        self,
        gx: float,
        gy: float,
        profile: Optional[CalibrationProfile] = None,
        yaw: float = 0.0,
        pitch: float = 0.0,
        eye_x: Optional[float] = None,
        eye_y: Optional[float] = None,
        blend_x: float = 0.0,
        blend_y: float = 0.0,
    ) -> None:
        """Map gaze ``(gx, gy)`` via ``apply_gaze_calibration()`` and repaint."""
        prof = profile if profile is not None else self.calibration_profile
        sx, sy = apply_gaze_calibration(
            gx,
            gy,
            prof,
            clamp=True,
            yaw=yaw,
            pitch=pitch,
            eye_x=eye_x,
            eye_y=eye_y,
            blend_x=blend_x,
            blend_y=blend_y,
        )
        self.set_normalized_gaze(sx, sy)

    def update_from_poses(
        self,
        raw_pose: Pose6DoF,
        filtered_pose: Pose6DoF,
    ) -> None:
        """Update target bubble position from raw (when calibrated) or filtered pose.

        Freezes target position when face is lost or ``raw_pose.is_blinking`` is
        True so blinking never causes spurious gaze jumps. Passes full head, eye,
        and blendshape features to ``apply_gaze_calibration()``, filters through
        ``GazeFixationFilter``, and hands off to the 60 Hz interpolation timer.
        """
        if not raw_pose.face_detected:
            self._yaw_filter.reset()
            self._pitch_filter.reset()
            return
        if raw_pose.is_blinking:
            return

        now = time.monotonic()
        smooth_yaw = self._yaw_filter.filter(now, raw_pose.yaw)
        smooth_pitch = self._pitch_filter.filter(now, raw_pose.pitch)

        if self.calibration_profile.calibrated:
            raw_sx, raw_sy = apply_gaze_calibration(
                raw_pose.gaze_x,
                raw_pose.gaze_y,
                self.calibration_profile,
                clamp=True,
                yaw=smooth_yaw,
                pitch=smooth_pitch,
                eye_x=raw_pose.eye_gaze_x,
                eye_y=raw_pose.eye_gaze_y,
                blend_x=raw_pose.blend_gaze_x,
                blend_y=raw_pose.blend_gaze_y,
            )
        else:
            raw_sx, raw_sy = apply_gaze_calibration(
                filtered_pose.gaze_x,
                filtered_pose.gaze_y,
                None,
                clamp=True,
                yaw=filtered_pose.yaw,
                pitch=filtered_pose.pitch,
            )

        sx, sy = self._screen_filter.filter_point(now, raw_sx, raw_sy)
        self._set_target_gaze(sx, sy)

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

    def closeEvent(self, event) -> None:
        self._anim_timer.stop()
        super().closeEvent(event)

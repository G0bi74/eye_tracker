"""Deterministic SmartBlur privacy screen state machine (no Qt / OS dependencies)."""

from __future__ import annotations

import math
from typing import Optional


class SmartBlurController:
    """Computes smooth privacy veil opacity ``[0.0, dim_intensity]`` when user looks away.

    Looking away (``is_away``) triggers when ``not face_detected`` or
    ``abs(yaw_deg) > away_yaw_deg`` or ``abs(pitch_deg) > away_pitch_deg``.
    After continuous ``away_delay_sec``, opacity fades smoothly up to ``dim_intensity``
    over ``fade_in_sec``. As soon as the user looks back, opacity fades smoothly to ``0.0``
    over ``fade_out_sec``.
    """

    def __init__(
        self,
        enabled: bool = False,
        away_delay_sec: float = 1.2,
        fade_in_sec: float = 0.35,
        fade_out_sec: float = 0.20,
        dim_intensity: float = 0.65,
        away_yaw_deg: float = 32.0,
        away_pitch_deg: float = 28.0,
    ) -> None:
        self._enabled: bool = bool(enabled)
        self._away_delay_sec: float = max(0.0, float(away_delay_sec))
        self._fade_in_sec: float = max(0.0, float(fade_in_sec))
        self._fade_out_sec: float = max(0.0, float(fade_out_sec))
        self._dim_intensity: float = max(0.0, min(0.95, float(dim_intensity)))
        self._away_yaw_deg: float = max(5.0, float(away_yaw_deg))
        self._away_pitch_deg: float = max(5.0, float(away_pitch_deg))

        self._opacity: float = 0.0
        self._is_away: bool = False
        self._away_since: Optional[float] = None
        self._last_t: Optional[float] = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def opacity(self) -> float:
        return self._opacity

    @property
    def is_away(self) -> bool:
        return self._is_away

    @property
    def is_active(self) -> bool:
        return self._opacity > 1e-4

    def reset(self) -> None:
        """Immediately clear privacy veil opacity and away timers."""
        self._opacity = 0.0
        self._is_away = False
        self._away_since = None
        self._last_t = None

    def configure(
        self,
        *,
        enabled: Optional[bool] = None,
        away_delay_sec: Optional[float] = None,
        fade_in_sec: Optional[float] = None,
        fade_out_sec: Optional[float] = None,
        dim_intensity: Optional[float] = None,
        away_yaw_deg: Optional[float] = None,
        away_pitch_deg: Optional[float] = None,
    ) -> None:
        """Update controller parameters at runtime."""
        if enabled is not None:
            self._enabled = bool(enabled)
            if not self._enabled:
                self._opacity = 0.0
                self._is_away = False
                self._away_since = None
        if away_delay_sec is not None:
            self._away_delay_sec = max(0.0, float(away_delay_sec))
        if fade_in_sec is not None:
            self._fade_in_sec = max(0.0, float(fade_in_sec))
        if fade_out_sec is not None:
            self._fade_out_sec = max(0.0, float(fade_out_sec))
        if dim_intensity is not None:
            self._dim_intensity = max(0.0, min(0.95, float(dim_intensity)))
            self._opacity = min(self._opacity, self._dim_intensity)
        if away_yaw_deg is not None:
            self._away_yaw_deg = max(5.0, float(away_yaw_deg))
        if away_pitch_deg is not None:
            self._away_pitch_deg = max(5.0, float(away_pitch_deg))

    def update(
        self,
        t: float,
        face_detected: bool,
        yaw_deg: float = 0.0,
        pitch_deg: float = 0.0,
    ) -> float:
        """Advance state machine to timestamp ``t`` (seconds) and return opacity in ``[0, dim_intensity]``."""
        t_now = float(t)
        if not math.isfinite(t_now):
            return self._opacity

        if not self._enabled:
            self._opacity = 0.0
            self._is_away = False
            self._away_since = None
            self._last_t = t_now
            return 0.0

        if self._last_t is None or t_now < self._last_t:
            dt = 0.0
        else:
            dt = t_now - self._last_t
        self._last_t = t_now

        yaw_f = float(yaw_deg) if math.isfinite(float(yaw_deg)) else 0.0
        pitch_f = float(pitch_deg) if math.isfinite(float(pitch_deg)) else 0.0
        away = (
            (not bool(face_detected))
            or (abs(yaw_f) > self._away_yaw_deg)
            or (abs(pitch_f) > self._away_pitch_deg)
        )
        self._is_away = away

        if away:
            if self._away_since is None:
                self._away_since = t_now
            away_elapsed = t_now - self._away_since
            if away_elapsed >= self._away_delay_sec:
                fade_dt = min(dt, away_elapsed - self._away_delay_sec)
                if self._fade_in_sec <= 1e-6:
                    self._opacity = self._dim_intensity
                elif fade_dt > 0.0:
                    self._opacity = min(
                        self._dim_intensity,
                        self._opacity + self._dim_intensity * (fade_dt / self._fade_in_sec),
                    )
        else:
            self._away_since = None
            if self._fade_out_sec <= 1e-6:
                self._opacity = 0.0
            elif dt > 0.0:
                self._opacity = max(
                    0.0,
                    self._opacity - self._dim_intensity * (dt / self._fade_out_sec),
                )

        self._opacity = max(0.0, min(self._dim_intensity, self._opacity))
        return self._opacity

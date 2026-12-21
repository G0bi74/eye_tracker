"""1-Euro filter with adaptive steady-state damping and 8-axis PoseFilterBank.

Implements the filter equations from ``app/MECHANICS.md`` (decompiled
``TrackerSettingsConfig`` at ``0x141f0e320``).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

from app.core.models import Pose6DoF

if TYPE_CHECKING:
    from app.config.mechanics_loader import MechanicsConfig


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


class OneEuroFilter:
    """1-Euro low-pass filter with optional adaptive steady-filter damping.

    Guards against non-positive ``dt <= 0`` (and non-finite inputs) and supports
    clean ``reset()`` without reallocating filter instances.
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
        adaptive_exponent: float = 1.5,
        adaptive_importance: float = 0.0,
        steady_speed_ref: float = 10.0,
        t0: Optional[float] = None,
        x0: Optional[float] = None,
        dx0: float = 0.0,
    ) -> None:
        self.min_cutoff = max(1e-4, float(min_cutoff))
        self.beta = max(0.0, float(beta))
        self.d_cutoff = max(1e-4, float(d_cutoff))
        self.adaptive_exponent = max(0.1, float(adaptive_exponent))
        self.adaptive_importance = _clamp(float(adaptive_importance), 0.0, 0.95)
        self.steady_speed_ref = max(1e-3, float(steady_speed_ref))

        self._t_prev: Optional[float] = float(t0) if t0 is not None else None
        self._x_prev: Optional[float] = float(x0) if x0 is not None else None
        self._dx_prev: float = float(dx0)

    @staticmethod
    def alpha(dt: float, cutoff: float) -> float:
        """Compute smoothing factor alpha in (0, 1] for sampling period ``dt`` and ``cutoff`` Hz."""
        safe_cutoff = max(1e-6, float(cutoff))
        safe_dt = max(1e-9, float(dt))
        tau = 1.0 / (2.0 * math.pi * safe_cutoff)
        return 1.0 / (1.0 + tau / safe_dt)

    def reset(
        self,
        x0: Optional[float] = None,
        t0: Optional[float] = None,
        dx0: float = 0.0,
    ) -> None:
        """Reset filter internal state (optionally seeding initial sample)."""
        self._x_prev = float(x0) if x0 is not None else None
        self._t_prev = float(t0) if t0 is not None else None
        self._dx_prev = float(dx0)

    def update_params(
        self,
        min_cutoff: Optional[float] = None,
        beta: Optional[float] = None,
        d_cutoff: Optional[float] = None,
        adaptive_exponent: Optional[float] = None,
        adaptive_importance: Optional[float] = None,
    ) -> None:
        """Update filter coefficients in place without clearing filter history."""
        if min_cutoff is not None:
            self.min_cutoff = max(1e-4, float(min_cutoff))
        if beta is not None:
            self.beta = max(0.0, float(beta))
        if d_cutoff is not None:
            self.d_cutoff = max(1e-4, float(d_cutoff))
        if adaptive_exponent is not None:
            self.adaptive_exponent = max(0.1, float(adaptive_exponent))
        if adaptive_importance is not None:
            self.adaptive_importance = _clamp(float(adaptive_importance), 0.0, 0.95)

    def _effective_min_cutoff(self, abs_edx: float) -> float:
        """Apply adaptive steady-state damping when velocity is near zero."""
        if self.adaptive_importance <= 0.0:
            return self.min_cutoff
        speed_norm = _clamp(abs_edx / self.steady_speed_ref, 0.0, 1.0)
        steady_gain = (1.0 - self.adaptive_importance) + (
            self.adaptive_importance * (speed_norm ** self.adaptive_exponent)
        )
        return max(0.05 * self.min_cutoff, self.min_cutoff * steady_gain)

    def filter(self, t: float, x: float) -> float:
        """Filter sample ``x`` at timestamp ``t`` (seconds)."""
        t = float(t)
        x = float(x)

        if not (math.isfinite(t) and math.isfinite(x)):
            return self._x_prev if self._x_prev is not None else 0.0

        if self._t_prev is None or self._x_prev is None:
            self._t_prev = t
            self._x_prev = x
            self._dx_prev = 0.0
            return x

        dt = t - self._t_prev
        if dt <= 1e-6:
            # Non-positive or duplicate timestamp: keep previous filtered estimate safely.
            return self._x_prev

        dx = (x - self._x_prev) / dt
        a_d = self.alpha(dt, self.d_cutoff)
        edx = a_d * dx + (1.0 - a_d) * self._dx_prev

        abs_edx = abs(edx)
        cutoff = self._effective_min_cutoff(abs_edx) + self.beta * abs_edx
        a = self.alpha(dt, cutoff)
        x_filtered = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_filtered
        self._dx_prev = edx
        self._t_prev = t
        return x_filtered

    def __call__(self, t: float, x: float) -> float:
        return self.filter(t, x)


class PoseFilterBank:
    """Bank of 8 OneEuroFilters for ``(x, y, z, yaw, pitch, roll, gaze_x, gaze_y)``."""

    AXES: tuple[str, ...] = ("x", "y", "z", "yaw", "pitch", "roll", "gaze_x", "gaze_y")

    def __init__(
        self,
        mechanics: Optional[MechanicsConfig] = None,
        smoothing: float = 0.5,
    ) -> None:
        from app.config.mechanics_loader import MechanicsConfig

        self._mechanics = mechanics if mechanics is not None else MechanicsConfig()
        self._smoothing = _clamp(float(smoothing), 0.0, 1.0)
        self.filters: dict[str, OneEuroFilter] = {}
        self._init_filters()

    def _cutoff_scale(self, smoothing: float) -> float:
        """Map smoothing in [0.0, 1.0] to cutoff multiplier (0.5 -> 1.0x nominal)."""
        s = _clamp(float(smoothing), 0.0, 1.0)
        return 2.0 ** (1.0 - 2.0 * s)

    def _init_filters(self) -> None:
        m = self._mechanics
        scale = self._cutoff_scale(self._smoothing)

        trans_fc = m.head_tracking_translation_fcmin * scale
        rot_fc = m.head_tracking_rotation_fcmin * scale
        gaze_fc = m.gaze_tracking_fcmin * scale

        for axis in ("x", "y", "z"):
            self.filters[axis] = OneEuroFilter(
                min_cutoff=trans_fc,
                beta=m.head_tracking_translation_beta,
                adaptive_importance=0.0,
            )

        for axis in ("yaw", "pitch", "roll"):
            self.filters[axis] = OneEuroFilter(
                min_cutoff=rot_fc,
                beta=m.head_tracking_rotation_beta,
                adaptive_exponent=m.head_rotation_adaptive_exponent,
                adaptive_importance=m.head_rotation_adaptive_importance,
            )

        for axis in ("gaze_x", "gaze_y"):
            self.filters[axis] = OneEuroFilter(
                min_cutoff=gaze_fc,
                beta=m.gaze_tracking_beta,
                adaptive_importance=0.0,
            )

    @property
    def smoothing(self) -> float:
        return self._smoothing

    def set_smoothing(self, smoothing: float) -> None:
        """Dynamically adjust smoothing level [0.0..1.0] without resetting filter history."""
        self._smoothing = _clamp(float(smoothing), 0.0, 1.0)
        m = self._mechanics
        scale = self._cutoff_scale(self._smoothing)

        for axis in ("x", "y", "z"):
            self.filters[axis].update_params(min_cutoff=m.head_tracking_translation_fcmin * scale)
        for axis in ("yaw", "pitch", "roll"):
            self.filters[axis].update_params(min_cutoff=m.head_tracking_rotation_fcmin * scale)
        for axis in ("gaze_x", "gaze_y"):
            self.filters[axis].update_params(min_cutoff=m.gaze_tracking_fcmin * scale)

    def reset(self) -> None:
        """Reset all 8 filters (e.g. after recenter or face re-acquisition)."""
        for flt in self.filters.values():
            flt.reset()

    def filter_pose(self, t: float, pose: Pose6DoF) -> Pose6DoF:
        """Filter all 8 axes of ``pose`` at timestamp ``t`` and return a new ``Pose6DoF``."""
        return pose.with_axes(
            x=self.filters["x"].filter(t, pose.x),
            y=self.filters["y"].filter(t, pose.y),
            z=self.filters["z"].filter(t, pose.z),
            yaw=self.filters["yaw"].filter(t, pose.yaw),
            pitch=self.filters["pitch"].filter(t, pose.pitch),
            roll=self.filters["roll"].filter(t, pose.roll),
            gaze_x=self.filters["gaze_x"].filter(t, pose.gaze_x),
            gaze_y=self.filters["gaze_y"].filter(t, pose.gaze_y),
        )


class GazeFixationFilter:
    """Adaptive fixation/saccade 2D filter for normalized screen gaze coordinates ``[0..1]``.

    - During steady fixation (low velocity): applies heavy adaptive steady-state damping
      plus a gentle anti-jitter hysteresis deadband so the gaze bubble rests completely still.
    - During fast saccades (> ~3-4% screen jump): high ``beta`` rapidly raises cutoff
      frequency so the indicator snaps to the new target within a few frames.
    """

    def __init__(
        self,
        smoothing: float = 0.5,
        base_min_cutoff: float = 0.55,
        beta: float = 12.0,
        d_cutoff: float = 1.0,
        adaptive_exponent: float = 1.6,
        adaptive_importance: float = 0.78,
        steady_speed_ref: float = 0.25,
        base_deadband: float = 0.004,
    ) -> None:
        self._smoothing: float = _clamp(float(smoothing), 0.0, 1.0)
        self._base_min_cutoff: float = max(0.05, float(base_min_cutoff))
        self._base_beta: float = max(0.0, float(beta))
        self._d_cutoff: float = max(0.1, float(d_cutoff))
        self._adaptive_exponent: float = max(0.5, float(adaptive_exponent))
        self._adaptive_importance: float = _clamp(float(adaptive_importance), 0.0, 0.95)
        self._steady_speed_ref: float = max(0.01, float(steady_speed_ref))
        self._base_deadband: float = max(0.0, float(base_deadband))

        fc, deadband = self._scaled_params(self._smoothing)
        self._deadband: float = deadband
        self._fx = OneEuroFilter(
            min_cutoff=fc,
            beta=self._base_beta,
            d_cutoff=self._d_cutoff,
            adaptive_exponent=self._adaptive_exponent,
            adaptive_importance=self._adaptive_importance,
            steady_speed_ref=self._steady_speed_ref,
        )
        self._fy = OneEuroFilter(
            min_cutoff=fc,
            beta=self._base_beta,
            d_cutoff=self._d_cutoff,
            adaptive_exponent=self._adaptive_exponent,
            adaptive_importance=self._adaptive_importance,
            steady_speed_ref=self._steady_speed_ref,
        )
        self._out_x: Optional[float] = None
        self._out_y: Optional[float] = None

    def _scaled_params(self, smoothing: float) -> tuple[float, float]:
        s = _clamp(float(smoothing), 0.0, 1.0)
        # smoothing=0.5 -> 1.0x nominal; 0.0 -> 2.0x cutoff / lighter deadband; 1.0 -> 0.5x cutoff
        fc_scale = 2.0 ** (1.0 - 2.0 * s)
        fc = self._base_min_cutoff * fc_scale
        deadband = self._base_deadband * (0.4 + 1.2 * s)
        return fc, deadband

    @property
    def smoothing(self) -> float:
        return self._smoothing

    def set_smoothing(self, smoothing: float) -> None:
        """Dynamically adjust smoothing ``[0.0..1.0]`` without clearing filter state."""
        self._smoothing = _clamp(float(smoothing), 0.0, 1.0)
        fc, deadband = self._scaled_params(self._smoothing)
        self._deadband = deadband
        self._fx.update_params(min_cutoff=fc)
        self._fy.update_params(min_cutoff=fc)

    def reset(self) -> None:
        """Reset internal filter and hysteresis state."""
        self._fx.reset()
        self._fy.reset()
        self._out_x = None
        self._out_y = None

    def filter_point(self, t: float, sx: float, sy: float) -> tuple[float, float]:
        """Filter normalized screen gaze point ``(sx, sy)`` at timestamp ``t``."""
        raw_x = float(sx)
        raw_y = float(sy)
        if not (math.isfinite(raw_x) and math.isfinite(raw_y)):
            if self._out_x is not None and self._out_y is not None:
                return (self._out_x, self._out_y)
            return (0.5, 0.5)

        cand_x = self._fx.filter(t, raw_x)
        cand_y = self._fy.filter(t, raw_y)

        if self._out_x is None or self._out_y is None:
            self._out_x = cand_x
            self._out_y = cand_y
            return (self._out_x, self._out_y)

        dist = math.hypot(cand_x - self._out_x, cand_y - self._out_y)
        if dist < self._deadband:
            return (self._out_x, self._out_y)

        self._out_x = cand_x
        self._out_y = cand_y
        return (self._out_x, self._out_y)


def create_gaze_screen_filter(smoothing: float = 0.5) -> GazeFixationFilter:
    """Create a configured ``GazeFixationFilter`` for normalized screen coordinates ``[0..1]``."""
    return GazeFixationFilter(smoothing=smoothing)

"""1-Euro filter with adaptive steady-state damping and 8-axis PoseFilterBank.

Implements the filter equations from ``app/MECHANICS.md`` (decompiled
``TrackerSettingsConfig`` at ``0x141f0e320``).
"""

from __future__ import annotations

import math
from collections import deque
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
    """Two-state Fixation/Saccade 2D filter for normalized screen gaze coordinates ``[0..1]``.

    Pipeline:
    1. 3-frame rolling median (``deque(maxlen=3)``) on ``sx`` and ``sy`` eliminates
       single-frame MediaPipe spikes before any state logic.
    2. Two-state I-DT fixation lock (``LOCKED`` vs ``UNLOCKED``):
       - ``LOCKED``: holds an anchor with slow time-independent EMA drift (``tau_lock``)
         and output deadband while gaze stays within ``lock_radius``. Smoothly unlocks
         after 3 consecutive frames in ``[lock_radius, saccade_radius)`` (pursuit) or
         immediately after 2 consecutive confirmed frames ``>= saccade_radius`` (saccade).
       - ``UNLOCKED``: tracks saccades using ``OneEuroFilter`` (``min_cutoff ~ 1.6 Hz``,
         ``beta ~ 1.8``, ``d_cutoff = 1.5 Hz``) and re-locks after 3 consecutive small
         steps (``< 0.014`` screen units).
    """

    def __init__(
        self,
        smoothing: float = 0.5,
        beta: float = 1.8,
        d_cutoff: float = 1.5,
        relock_step_threshold: float = 0.014,
        relock_frames: int = 3,
        pursuit_confirm_frames: int = 4,
        saccade_confirm_frames: int = 2,
    ) -> None:
        self._smoothing: float = _clamp(float(smoothing), 0.0, 1.0)
        self._beta: float = max(0.0, float(beta))
        self._d_cutoff: float = max(0.1, float(d_cutoff))
        self._relock_step_threshold: float = max(1e-4, float(relock_step_threshold))
        self._relock_frames: int = max(1, int(relock_frames))
        self._pursuit_confirm_frames: int = max(1, int(pursuit_confirm_frames))
        self._saccade_confirm_frames: int = max(1, int(saccade_confirm_frames))

        (
            self._lock_radius,
            self._saccade_radius,
            self._tau_lock,
            self._deadband,
            unlocked_fc,
        ) = self._compute_params(self._smoothing)

        self._med_x: deque[float] = deque(maxlen=3)
        self._med_y: deque[float] = deque(maxlen=3)

        self._fx = OneEuroFilter(
            min_cutoff=unlocked_fc,
            beta=self._beta,
            d_cutoff=self._d_cutoff,
            adaptive_importance=0.0,
        )
        self._fy = OneEuroFilter(
            min_cutoff=unlocked_fc,
            beta=self._beta,
            d_cutoff=self._d_cutoff,
            adaptive_importance=0.0,
        )

        self._locked: bool = True
        self._anchor_x: Optional[float] = None
        self._anchor_y: Optional[float] = None
        self._out_x: Optional[float] = None
        self._out_y: Optional[float] = None
        self._t_prev: Optional[float] = None
        self._outside_count: int = 0
        self._outside_dir: Optional[tuple[float, float]] = None
        self._saccade_count: int = 0
        self._saccade_dir: Optional[tuple[float, float]] = None
        self._still_count: int = 0
        self._frame_count: int = 0

    @staticmethod
    def _compute_params(smoothing: float) -> tuple[float, float, float, float, float]:
        s = _clamp(float(smoothing), 0.0, 1.0)
        if s <= 0.5:
            lock_radius = 0.024 + (0.060 - 0.024) * (s / 0.5)
            tau_lock = 0.25 + (0.65 - 0.25) * (s / 0.5)
        else:
            lock_radius = 0.060 + (0.095 - 0.060) * ((s - 0.5) / 0.5)
            tau_lock = 0.65 + (1.20 - 0.65) * ((s - 0.5) / 0.5)
        saccade_radius = lock_radius * 1.45
        deadband = 0.002 + 0.008 * s
        unlocked_fc = 1.6 * (2.0 ** (0.5 - s))
        return lock_radius, saccade_radius, tau_lock, deadband, unlocked_fc

    @staticmethod
    def _median3(buf: deque[float]) -> float:
        n = len(buf)
        if n == 1:
            return buf[0]
        if n == 2:
            return 0.5 * (buf[0] + buf[1])
        a, b, c = buf[0], buf[1], buf[2]
        if a > b:
            a, b = b, a
        if b > c:
            b, c = c, b
        if a > b:
            a, b = b, a
        return b

    @property
    def smoothing(self) -> float:
        return self._smoothing

    @property
    def is_locked(self) -> bool:
        """Whether the filter is currently holding a fixation lock."""
        return self._locked

    def set_smoothing(self, smoothing: float) -> None:
        """Dynamically adjust smoothing ``[0.0..1.0]`` without clearing filter state."""
        self._smoothing = _clamp(float(smoothing), 0.0, 1.0)
        (
            self._lock_radius,
            self._saccade_radius,
            self._tau_lock,
            self._deadband,
            unlocked_fc,
        ) = self._compute_params(self._smoothing)
        self._fx.update_params(min_cutoff=unlocked_fc)
        self._fy.update_params(min_cutoff=unlocked_fc)

    def reset(self) -> None:
        """Reset median buffers, fixation lock state, and 1-Euro history."""
        self._med_x.clear()
        self._med_y.clear()
        self._fx.reset()
        self._fy.reset()
        self._locked = True
        self._anchor_x = None
        self._anchor_y = None
        self._out_x = None
        self._out_y = None
        self._t_prev = None
        self._outside_count = 0
        self._outside_dir = None
        self._saccade_count = 0
        self._saccade_dir = None
        self._still_count = 0
        self._frame_count = 0

    def _unlock_at(self, t_prev: float, med_x: float, med_y: float, t_now: float) -> tuple[float, float]:
        assert self._out_x is not None and self._out_y is not None
        self._locked = False
        self._outside_count = 0
        self._outside_dir = None
        self._saccade_count = 0
        self._saccade_dir = None
        self._still_count = 0
        # Seed 1-Euro at previous output and previous timestamp so this frame advances cleanly
        self._fx.reset(x0=self._out_x, t0=t_prev)
        self._fy.reset(x0=self._out_y, t0=t_prev)
        nx = self._fx.filter(t_now, med_x)
        ny = self._fy.filter(t_now, med_y)
        self._out_x = nx
        self._out_y = ny
        self._anchor_x = nx
        self._anchor_y = ny
        return (nx, ny)

    def filter_point(self, t: float, sx: float, sy: float) -> tuple[float, float]:
        """Filter normalized screen gaze point ``(sx, sy)`` at timestamp ``t``."""
        t_now = float(t)
        raw_x = float(sx)
        raw_y = float(sy)
        if not (math.isfinite(t_now) and math.isfinite(raw_x) and math.isfinite(raw_y)):
            if self._out_x is not None and self._out_y is not None:
                return (self._out_x, self._out_y)
            return (0.5, 0.5)

        if self._t_prev is None or self._out_x is None or self._out_y is None or self._anchor_x is None or self._anchor_y is None:
            self._med_x.clear()
            self._med_y.clear()
            self._med_x.append(raw_x)
            self._med_y.append(raw_y)
            self._fx.reset(x0=raw_x, t0=t_now)
            self._fy.reset(x0=raw_y, t0=t_now)
            self._locked = True
            self._anchor_x = raw_x
            self._anchor_y = raw_y
            self._out_x = raw_x
            self._out_y = raw_y
            self._t_prev = t_now
            self._outside_count = 0
            self._outside_dir = None
            self._saccade_count = 0
            self._saccade_dir = None
            self._still_count = 0
            self._frame_count = 1
            return (raw_x, raw_y)

        dt = t_now - self._t_prev
        if dt <= 1e-6:
            return (self._out_x, self._out_y)

        t_prev = self._t_prev
        self._t_prev = t_now

        # Stage 1: 3-frame rolling median eliminates 1-frame spikes
        self._med_x.append(raw_x)
        self._med_y.append(raw_y)
        med_x = self._median3(self._med_x)
        med_y = self._median3(self._med_y)

        # Warmup (frames 2..3 while 3-frame median buffer fills): re-anchor to true median
        if self._frame_count < 3:
            self._frame_count += 1
            self._anchor_x = med_x
            self._anchor_y = med_y
            self._fx.reset(x0=med_x, t0=t_now)
            self._fy.reset(x0=med_y, t0=t_now)
            self._outside_count = 0
            self._outside_dir = None
            self._saccade_count = 0
            self._saccade_dir = None
            if math.hypot(med_x - self._out_x, med_y - self._out_y) >= self._deadband:
                self._out_x = med_x
                self._out_y = med_y
            return (self._out_x, self._out_y)

        # Stage 2: Two-state fixation lock / saccade tracking with directional coherence
        if self._locked:
            raw_dx = raw_x - self._anchor_x
            raw_dy = raw_y - self._anchor_y
            raw_dist = math.hypot(raw_dx, raw_dy)

            med_dx = med_x - self._anchor_x
            med_dy = med_y - self._anchor_y
            med_dist = math.hypot(med_dx, med_dy)

            if raw_dist >= self._saccade_radius:
                r_dir = (raw_dx / raw_dist, raw_dy / raw_dist)
                if (
                    self._saccade_count > 0
                    and self._saccade_dir is not None
                    and (r_dir[0] * self._saccade_dir[0] + r_dir[1] * self._saccade_dir[1]) > 0.5
                ):
                    self._saccade_count += 1
                else:
                    self._saccade_count = 1
                self._saccade_dir = r_dir
            else:
                self._saccade_count = 0
                self._saccade_dir = None

            # Confirmed saccade: >= 2 consecutive directionally consistent frames >= saccade_radius
            if (
                self._saccade_count >= self._saccade_confirm_frames
                and med_dist >= self._saccade_radius
                and self._saccade_dir is not None
            ):
                m_dir = (med_dx / med_dist, med_dy / med_dist)
                if (m_dir[0] * self._saccade_dir[0] + m_dir[1] * self._saccade_dir[1]) > 0.5:
                    return self._unlock_at(t_prev, med_x, med_y, t_now)

            if med_dist < self._lock_radius:
                self._outside_count = 0
                self._outside_dir = None
                alpha_lock = 1.0 - math.exp(-dt / self._tau_lock)
                self._anchor_x += alpha_lock * (med_x - self._anchor_x)
                self._anchor_y += alpha_lock * (med_y - self._anchor_y)
                if math.hypot(self._anchor_x - self._out_x, self._anchor_y - self._out_y) >= self._deadband:
                    self._out_x = self._anchor_x
                    self._out_y = self._anchor_y
                return (self._out_x, self._out_y)

            # Outside lock_radius: require directionally consistent excursion (dot > 0.5, angle < 60 deg)
            m_dir = (med_dx / med_dist, med_dy / med_dist)
            if (
                self._outside_count > 0
                and self._outside_dir is not None
                and (m_dir[0] * self._outside_dir[0] + m_dir[1] * self._outside_dir[1]) > 0.5
            ):
                self._outside_count += 1
            else:
                self._outside_count = 1
            self._outside_dir = m_dir

            if self._outside_count >= self._pursuit_confirm_frames:
                return self._unlock_at(t_prev, med_x, med_y, t_now)

            # Still holding anchor while waiting for confirmation
            return (self._out_x, self._out_y)

        # UNLOCKED state: responsive 1-Euro tracking for saccade / pursuit
        prev_x = self._out_x
        prev_y = self._out_y
        nx = self._fx.filter(t_now, med_x)
        ny = self._fy.filter(t_now, med_y)
        self._out_x = nx
        self._out_y = ny

        step_dist = math.hypot(nx - prev_x, ny - prev_y)
        if step_dist < self._relock_step_threshold:
            self._still_count += 1
            if self._still_count >= self._relock_frames:
                self._locked = True
                self._anchor_x = nx
                self._anchor_y = ny
                self._outside_count = 0
                self._outside_dir = None
                self._saccade_count = 0
                self._saccade_dir = None
                self._still_count = 0
        else:
            self._still_count = 0

        return (nx, ny)


def create_gaze_screen_filter(smoothing: float = 0.5) -> GazeFixationFilter:
    """Create a configured 2-state ``GazeFixationFilter`` for normalized screen coordinates ``[0..1]``."""
    return GazeFixationFilter(smoothing=smoothing)

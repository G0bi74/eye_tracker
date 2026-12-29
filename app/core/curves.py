"""Non-linear response curves, Gaze-Assisted 6DoF (Extended View), and per-axis 6DoF controls.

Implements the In-Game Camera response curve from ``app/MECHANICS.md``
(``0x141ef3b90`` - ``0x141ef4350``):
    v_norm = clamp((|input * sensitivity| - deadzone) / (max_input - deadzone), 0, 1)
    output = sign(input) * (v_norm ** exponent) * max_output
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

from app.core.models import Pose6DoF

if TYPE_CHECKING:
    from app.config.mechanics_loader import MechanicsConfig
    from app.config.settings_store import AppSettings


def apply_curve(
    value: float,
    sensitivity: float = 1.0,
    deadzone: float = 2.0,
    max_output: float = 90.0,
    exponent: float = 1.4,
    max_input: Optional[float] = None,
) -> float:
    """Apply sensitivity, deadzone, non-linear power curve, and output clamp to one axis."""
    scaled = float(value) * float(sensitivity)
    dz = max(0.0, float(deadzone))
    out_limit = max(0.0, float(max_output))
    if out_limit <= 0.0:
        return 0.0

    abs_val = abs(scaled)
    if abs_val <= dz:
        return 0.0

    in_limit = out_limit if max_input is None else max(0.0, float(max_input))
    denom = max(1e-6, in_limit - dz)
    norm = min(1.0, max(0.0, (abs_val - dz) / denom))
    exp_val = max(0.1, float(exponent))

    sign = 1.0 if scaled >= 0.0 else -1.0
    return sign * math.pow(norm, exp_val) * out_limit


def compute_gaze_assist_angles(
    sx_norm: float,
    sy_norm: float,
    strength: float = 0.35,
    deadzone: float = 0.12,
    max_yaw_deg: float = 25.0,
    max_pitch_deg: float = 12.0,
    exponent: float = 1.3,
) -> tuple[float, float]:
    """Compute additive ``(add_yaw_deg, add_pitch_deg)`` from normalized screen gaze ``[0..1]``.

    Coordinate convention:
    - Looking RIGHT (``sx_norm > 0.5``) produces ``+add_yaw_deg`` (turn right).
    - Looking DOWN (``sy_norm > 0.5``) produces ``-add_pitch_deg`` (``+pitch`` is up).
    """
    s = max(0.0, min(1.0, float(strength)))
    if s <= 0.0:
        return (0.0, 0.0)

    sx = max(0.0, min(1.0, float(sx_norm)))
    sy = max(0.0, min(1.0, float(sy_norm)))
    dx = (sx - 0.5) * 2.0
    dy = (sy - 0.5) * 2.0

    dz = max(0.0, min(0.95, float(deadzone)))
    exp_val = max(0.1, float(exponent))

    def _axis_angle(delta: float, max_deg: float) -> float:
        lim = max(0.0, float(max_deg))
        ad = abs(delta)
        if ad <= dz or lim <= 0.0:
            return 0.0
        norm = min(1.0, max(0.0, (ad - dz) / max(1e-6, 1.0 - dz)))
        mag = math.pow(norm, exp_val) * s * lim
        return mag if delta >= 0.0 else -mag

    add_yaw = _axis_angle(dx, max_yaw_deg)
    add_pitch = -_axis_angle(dy, max_pitch_deg)
    return (float(add_yaw), float(add_pitch))


def _clamp_sym(val: float, limit: float) -> float:
    lim = max(0.0, float(limit))
    return max(-lim, min(lim, float(val)))


def apply_pose_curves(
    pose: Pose6DoF,
    settings: AppSettings,
    mechanics: Optional[MechanicsConfig] = None,
    gaze_screen_xy: Optional[tuple[float, float]] = None,
) -> Pose6DoF:
    """Apply response curves, optional Gaze-Assisted 6DoF, per-axis config, and output limits.

    Respects per-axis output limits from ``mechanics.json``:
    - yaw: ``head_yaw_max_output`` (default 90.0 deg)
    - pitch: ``head_pitch_max_output`` (default 60.0 deg)
    - roll: ``head_roll_max_output`` (default 45.0 deg)
    """
    from app.config.mechanics_loader import MechanicsConfig

    m = mechanics if mechanics is not None else MechanicsConfig()

    if settings.head_tracking_enabled:
        x_out = float(pose.x)
        y_out = float(pose.y)
        z_out = float(pose.z)
        yaw_out = apply_curve(
            pose.yaw,
            sensitivity=settings.head_sensitivity,
            deadzone=settings.deadzone_rot,
            max_output=m.head_yaw_max_output,
            exponent=settings.curve_exponent,
        )
        pitch_out = apply_curve(
            pose.pitch,
            sensitivity=settings.head_sensitivity,
            deadzone=settings.deadzone_rot,
            max_output=m.head_pitch_max_output,
            exponent=settings.curve_exponent,
        )
        roll_out = apply_curve(
            pose.roll,
            sensitivity=settings.head_sensitivity,
            deadzone=settings.deadzone_rot,
            max_output=m.head_roll_max_output,
            exponent=settings.curve_exponent,
        )
    else:
        x_out = y_out = z_out = 0.0
        yaw_out = pitch_out = roll_out = 0.0

    # Gaze-Assisted 6DoF (Extended View): blend calibrated screen gaze into yaw/pitch
    if (
        getattr(settings, "gaze_assisted_6dof", False)
        and settings.eye_tracking_enabled
        and gaze_screen_xy is not None
    ):
        add_yaw, add_pitch = compute_gaze_assist_angles(
            gaze_screen_xy[0],
            gaze_screen_xy[1],
            strength=getattr(settings, "gaze_assist_strength", 0.35),
            deadzone=getattr(settings, "gaze_assist_deadzone", 0.12),
            max_yaw_deg=getattr(settings, "gaze_assist_max_yaw_deg", 25.0),
            max_pitch_deg=getattr(settings, "gaze_assist_max_pitch_deg", 12.0),
        )
        yaw_out += add_yaw
        pitch_out += add_pitch

    # Apply per-axis enable / scale / invert configuration
    axis_cfgs = getattr(settings, "axis_configs", None)
    if isinstance(axis_cfgs, dict) and axis_cfgs:
        def _apply_axis(val: float, axis_name: str) -> float:
            cfg = axis_cfgs.get(axis_name)
            if cfg is None:
                return val
            if not cfg.enabled:
                return 0.0
            sign = -1.0 if cfg.invert else 1.0
            return val * max(0.0, float(cfg.scale)) * sign

        yaw_out = _apply_axis(yaw_out, "yaw")
        pitch_out = _apply_axis(pitch_out, "pitch")
        roll_out = _apply_axis(roll_out, "roll")
        x_out = _apply_axis(x_out, "x")
        y_out = _apply_axis(y_out, "y")
        z_out = _apply_axis(z_out, "z")

    # Enforce per-axis rotation limits from mechanics.json
    yaw_out = _clamp_sym(yaw_out, m.head_yaw_max_output)
    pitch_out = _clamp_sym(pitch_out, m.head_pitch_max_output)
    roll_out = _clamp_sym(roll_out, m.head_roll_max_output)

    if settings.eye_tracking_enabled:
        gaze_x_out = float(pose.gaze_x) * float(settings.eye_sensitivity)
        gaze_y_out = float(pose.gaze_y) * float(settings.eye_sensitivity)
    else:
        gaze_x_out = 0.0
        gaze_y_out = 0.0

    return pose.with_axes(
        x=x_out,
        y=y_out,
        z=z_out,
        yaw=yaw_out,
        pitch=pitch_out,
        roll=roll_out,
        gaze_x=gaze_x_out,
        gaze_y=gaze_y_out,
    )

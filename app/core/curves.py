"""Non-linear response curves, custom piecewise-linear curves, Gaze-Assisted 6DoF, and per-axis 6DoF controls.

Implements the In-Game Camera response curve from ``app/MECHANICS.md``
(``0x141ef3b90`` - ``0x141ef4350``):
    v_norm = clamp((|input * sensitivity| - deadzone) / (max_input - deadzone), 0, 1)
    output = sign(input) * (v_norm ** exponent) * max_output
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional, Sequence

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


def axis_input_output_limits(
    axis: str,
    mechanics: Optional[MechanicsConfig] = None,
) -> tuple[float, float]:
    """Return ``(max_input, max_output)`` chart & evaluation bounds for one 6DoF axis."""
    from app.config.mechanics_loader import MechanicsConfig

    m = mechanics if mechanics is not None else MechanicsConfig()
    key = str(axis).strip().lower()
    if key == "yaw":
        return (45.0, float(m.head_yaw_max_output))
    if key == "pitch":
        return (35.0, float(m.head_pitch_max_output))
    if key == "roll":
        return (35.0, float(m.head_roll_max_output))
    return (30.0, 50.0)


def evaluate_custom_curve(
    value: float,
    curve_points: Sequence[tuple[float, float]],
    max_output: float,
) -> float:
    """Evaluate a symmetric piecewise-linear custom response curve clamped to ``[-max_output, +max_output]``.

    - Symmetric about zero: ``f(-x) == -f(x)``.
    - Automatically prepends ``(0.0, 0.0)`` when no point exists at ``x == 0``.
    - Holds the final ``y`` constant for inputs beyond the last control point.
    """
    v = float(value)
    lim = max(0.0, float(max_output))
    if not math.isfinite(v) or lim <= 0.0 or not curve_points:
        return 0.0

    cleaned: list[tuple[float, float]] = []
    for pt in curve_points:
        if len(pt) < 2:
            continue
        px, py = float(pt[0]), float(pt[1])
        if math.isfinite(px) and math.isfinite(py) and px >= 0.0 and py >= 0.0:
            cleaned.append((px, py))

    if not cleaned:
        return 0.0

    cleaned.sort(key=lambda p: p[0])
    pts: list[tuple[float, float]] = []
    for px, py in cleaned:
        if pts and abs(px - pts[-1][0]) < 1e-6:
            pts[-1] = (px, py)
        else:
            pts.append((px, py))

    if pts[0][0] > 1e-6:
        pts.insert(0, (0.0, 0.0))

    av = abs(v)
    if av <= pts[0][0]:
        y = pts[0][1]
    elif av >= pts[-1][0]:
        y = pts[-1][1]
    else:
        y = pts[-1][1]
        for idx in range(len(pts) - 1):
            x0, y0 = pts[idx]
            x1, y1 = pts[idx + 1]
            if x0 <= av <= x1:
                t = (av - x0) / max(1e-9, x1 - x0)
                y = y0 + t * (y1 - y0)
                break

    if av == 0.0 and y == 0.0:
        return 0.0
    sign = 1.0 if v >= 0.0 else -1.0
    return max(-lim, min(lim, sign * y))


def _eval_parametric_axis_abs(
    axis: str,
    x_abs: float,
    settings: AppSettings,
    max_out: float,
    scale: float,
) -> float:
    key = str(axis).strip().lower()
    if key in ("yaw", "pitch", "roll"):
        raw_out = apply_curve(
            x_abs,
            sensitivity=settings.head_sensitivity,
            deadzone=settings.deadzone_rot,
            max_output=max_out,
            exponent=settings.curve_exponent,
        )
        return min(max_out, abs(raw_out) * max(0.0, float(scale)))
    return min(max_out, abs(x_abs) * max(0.0, float(scale)))


def sample_axis_curve(
    axis: str,
    settings: AppSettings,
    mechanics: Optional[MechanicsConfig] = None,
    num_samples: int = 60,
) -> tuple[list[float], list[float], float, float]:
    """Sample ``(xs, ys, max_in, max_out)`` across ``[0, max_in]`` for plotting in the curve editor."""
    key = str(axis).strip().lower()
    max_in, max_out = axis_input_output_limits(key, mechanics)
    n = max(2, int(num_samples))
    xs = [max_in * i / (n - 1) for i in range(n)]

    axis_cfgs = getattr(settings, "axis_configs", None)
    cfg = axis_cfgs.get(key) if isinstance(axis_cfgs, dict) else None

    if cfg is not None and not cfg.enabled:
        return (xs, [0.0 for _ in xs], max_in, max_out)

    if cfg is not None and cfg.curve_points:
        ys = [abs(evaluate_custom_curve(x, cfg.curve_points, max_out)) for x in xs]
        return (xs, ys, max_in, max_out)

    scale = max(0.0, float(cfg.scale)) if cfg is not None else 1.0
    ys = [_eval_parametric_axis_abs(key, x, settings, max_out, scale) for x in xs]
    return (xs, ys, max_in, max_out)


def default_control_points_for_axis(
    axis: str,
    settings: AppSettings,
    mechanics: Optional[MechanicsConfig] = None,
    num_points: int = 5,
) -> list[tuple[float, float]]:
    """Generate starter control points from the current parametric curve for smooth editing."""
    key = str(axis).strip().lower()
    max_in, max_out = axis_input_output_limits(key, mechanics)
    n = max(2, min(12, int(num_points)))

    axis_cfgs = getattr(settings, "axis_configs", None)
    cfg = axis_cfgs.get(key) if isinstance(axis_cfgs, dict) else None
    scale = max(0.0, float(cfg.scale)) if cfg is not None else 1.0

    points: list[tuple[float, float]] = []
    for i in range(n):
        x = max_in * i / (n - 1)
        y = 0.0 if i == 0 else _eval_parametric_axis_abs(key, x, settings, max_out, scale)
        points.append((round(x, 2), round(y, 2)))
    return points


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
    """Apply parametric or custom per-axis response curves, optional Gaze-Assisted 6DoF, and limits.

    Respects per-axis output limits from ``mechanics.json``:
    - yaw: ``head_yaw_max_output`` (default 90.0 deg)
    - pitch: ``head_pitch_max_output`` (default 60.0 deg)
    - roll: ``head_roll_max_output`` (default 45.0 deg)
    """
    from app.config.mechanics_loader import MechanicsConfig

    m = mechanics if mechanics is not None else MechanicsConfig()
    raw_cfgs = getattr(settings, "axis_configs", None)
    axis_cfgs = raw_cfgs if isinstance(raw_cfgs, dict) else {}

    def _has_custom(axis_name: str) -> bool:
        cfg = axis_cfgs.get(axis_name)
        return bool(cfg is not None and cfg.enabled and cfg.curve_points)

    if settings.head_tracking_enabled:
        if _has_custom("x"):
            _, x_lim = axis_input_output_limits("x", m)
            x_out = evaluate_custom_curve(pose.x, axis_cfgs["x"].curve_points, x_lim)
        else:
            x_out = float(pose.x)

        if _has_custom("y"):
            _, y_lim = axis_input_output_limits("y", m)
            y_out = evaluate_custom_curve(pose.y, axis_cfgs["y"].curve_points, y_lim)
        else:
            y_out = float(pose.y)

        if _has_custom("z"):
            _, z_lim = axis_input_output_limits("z", m)
            z_out = evaluate_custom_curve(pose.z, axis_cfgs["z"].curve_points, z_lim)
        else:
            z_out = float(pose.z)

        if _has_custom("yaw"):
            yaw_out = evaluate_custom_curve(
                pose.yaw, axis_cfgs["yaw"].curve_points, m.head_yaw_max_output
            )
        else:
            yaw_out = apply_curve(
                pose.yaw,
                sensitivity=settings.head_sensitivity,
                deadzone=settings.deadzone_rot,
                max_output=m.head_yaw_max_output,
                exponent=settings.curve_exponent,
            )

        if _has_custom("pitch"):
            pitch_out = evaluate_custom_curve(
                pose.pitch, axis_cfgs["pitch"].curve_points, m.head_pitch_max_output
            )
        else:
            pitch_out = apply_curve(
                pose.pitch,
                sensitivity=settings.head_sensitivity,
                deadzone=settings.deadzone_rot,
                max_output=m.head_pitch_max_output,
                exponent=settings.curve_exponent,
            )

        if _has_custom("roll"):
            roll_out = evaluate_custom_curve(
                pose.roll, axis_cfgs["roll"].curve_points, m.head_roll_max_output
            )
        else:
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

    # Apply per-axis enable / scale (parametric only) / invert configuration
    if axis_cfgs:
        def _apply_axis(val: float, axis_name: str) -> float:
            cfg = axis_cfgs.get(axis_name)
            if cfg is None:
                return val
            if not cfg.enabled:
                return 0.0
            out = val if cfg.curve_points else (val * max(0.0, float(cfg.scale)))
            return -out if cfg.invert else out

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

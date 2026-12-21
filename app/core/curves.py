"""Non-linear response curves with deadzone and per-axis output limits.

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


def apply_pose_curves(
    pose: Pose6DoF,
    settings: AppSettings,
    mechanics: Optional[MechanicsConfig] = None,
) -> Pose6DoF:
    """Apply per-axis response curves and sensitivity scaling to a ``Pose6DoF``.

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

    if settings.eye_tracking_enabled:
        gaze_x_out = float(pose.gaze_x) * float(settings.eye_sensitivity)
        gaze_y_out = float(pose.gaze_y) * float(settings.eye_sensitivity)
    else:
        gaze_x_out = 0.0
        gaze_y_out = 0.0

    return Pose6DoF(
        x=x_out,
        y=y_out,
        z=z_out,
        yaw=yaw_out,
        pitch=pitch_out,
        roll=roll_out,
        gaze_x=gaze_x_out,
        gaze_y=gaze_y_out,
        face_detected=pose.face_detected,
        confidence=pose.confidence,
        face_rect=pose.face_rect,
        left_eye_rect=pose.left_eye_rect,
        right_eye_rect=pose.right_eye_rect,
        left_pupil=pose.left_pupil,
        right_pupil=pose.right_pupil,
        landmarks=list(pose.landmarks) if pose.landmarks is not None else None,
    )

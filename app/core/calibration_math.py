"""Gaze calibration least-squares affine regression and raw-pose recenter math."""

from __future__ import annotations

import math
from typing import Mapping, Optional, Sequence

import numpy as np

from app.core.models import (
    DEFAULT_GAZE_AX,
    DEFAULT_GAZE_BY,
    CalibrationProfile,
    Pose6DoF,
    default_recenter_offsets,
)


def trim_saccade_samples(
    samples: Sequence[tuple[float, float]],
    trim_ratio: float = 0.25,
) -> list[tuple[float, float]]:
    """Drop initial saccade transition samples collected when moving to a new target.

    Always retains at least 1 sample if ``samples`` is non-empty.
    """
    sample_list = [(float(gx), float(gy)) for gx, gy in samples]
    n = len(sample_list)
    if n <= 1:
        return sample_list

    ratio = max(0.0, float(trim_ratio))
    if ratio <= 0.0:
        return sample_list

    drop = min(n - 1, int(n * ratio))
    return sample_list[drop:]


def fit_gaze_calibration(
    target_samples: Mapping[tuple[float, float], Sequence[tuple[float, float]]],
    trim_ratio: float = 0.25,
    screen_fov_deg_x: float = 50.0,
    screen_fov_deg_y: float = 30.0,
    recenter_offsets: Optional[dict[str, float]] = None,
) -> CalibrationProfile:
    """Fit least-squares affine regression mapping raw ``(gx, gy)`` -> screen ``(sx, sy)``.

    Falls back gracefully to independent 1D offset+scale regression when target
    samples are degenerate, collinear, or fewer than 3 targets are provided.
    Computes true ``rmse_norm`` (normalized screen Euclidean error) and estimated
    angular ``rmse_deg`` over all trimmed samples.
    """
    offsets = (
        dict(recenter_offsets)
        if recenter_offsets is not None
        else default_recenter_offsets()
    )

    gx_vals: list[float] = []
    gy_vals: list[float] = []
    sx_vals: list[float] = []
    sy_vals: list[float] = []
    valid_targets = 0

    for (target_sx, target_sy), raw_samples in target_samples.items():
        if not raw_samples:
            continue
        trimmed = trim_saccade_samples(raw_samples, trim_ratio=trim_ratio)
        if not trimmed:
            continue
        valid_targets += 1
        for gx, gy in trimmed:
            gx_vals.append(float(gx))
            gy_vals.append(float(gy))
            sx_vals.append(float(target_sx))
            sy_vals.append(float(target_sy))

    if valid_targets == 0 or not gx_vals:
        return CalibrationProfile(calibrated=False, recenter_offsets=offsets)

    gx_arr = np.asarray(gx_vals, dtype=np.float64)
    gy_arr = np.asarray(gy_vals, dtype=np.float64)
    sx_arr = np.asarray(sx_vals, dtype=np.float64)
    sy_arr = np.asarray(sy_vals, dtype=np.float64)

    # Check whether 2D affine design matrix [gx, gy, 1] is well-conditioned
    use_full_affine = False
    if valid_targets >= 3 and len(gx_arr) >= 3:
        centered = np.column_stack((gx_arr - np.mean(gx_arr), gy_arr - np.mean(gy_arr)))
        singular_values = np.linalg.svd(centered, compute_uv=False)
        if len(singular_values) == 2 and singular_values[0] > 1e-6:
            if (singular_values[1] / singular_values[0]) > 1e-4:
                use_full_affine = True

    if use_full_affine:
        design = np.column_stack((gx_arr, gy_arr, np.ones_like(gx_arr)))
        coef_x, *_ = np.linalg.lstsq(design, sx_arr, rcond=None)
        coef_y, *_ = np.linalg.lstsq(design, sy_arr, rcond=None)
        ax, bx, cx = (float(coef_x[0]), float(coef_x[1]), float(coef_x[2]))
        ay, by, cy = (float(coef_y[0]), float(coef_y[1]), float(coef_y[2]))
    else:
        # Degenerate / collinear / < 3 target fallback: independent 1D scale + offset
        gx_mean = float(np.mean(gx_arr))
        gy_mean = float(np.mean(gy_arr))
        sx_mean = float(np.mean(sx_arr))
        sy_mean = float(np.mean(sy_arr))

        gx_var = float(np.mean((gx_arr - gx_mean) ** 2))
        gy_var = float(np.mean((gy_arr - gy_mean) ** 2))

        if gx_var > 1e-6:
            gx_cov = float(np.mean((gx_arr - gx_mean) * (sx_arr - sx_mean)))
            ax = gx_cov / gx_var
        else:
            ax = DEFAULT_GAZE_AX
        bx = 0.0
        cx = sx_mean - ax * gx_mean

        if gy_var > 1e-6:
            gy_cov = float(np.mean((gy_arr - gy_mean) * (sy_arr - sy_mean)))
            by = gy_cov / gy_var
        else:
            by = DEFAULT_GAZE_BY
        ay = 0.0
        cy = sy_mean - by * gy_mean

    # Compute true residuals across all trimmed samples
    pred_x = ax * gx_arr + bx * gy_arr + cx
    pred_y = ay * gx_arr + by * gy_arr + cy
    err_x = pred_x - sx_arr
    err_y = pred_y - sy_arr

    rmse_norm = float(math.sqrt(float(np.mean(err_x ** 2 + err_y ** 2))))
    rmse_deg = float(
        math.sqrt(
            float(
                np.mean(
                    (err_x * float(screen_fov_deg_x)) ** 2
                    + (err_y * float(screen_fov_deg_y)) ** 2
                )
            )
        )
    )

    return CalibrationProfile(
        ax=ax,
        bx=bx,
        cx=cx,
        ay=ay,
        by=by,
        cy=cy,
        rmse_norm=rmse_norm,
        rmse_deg=rmse_deg,
        point_count=valid_targets,
        calibrated=True,
        recenter_offsets=offsets,
    )


def apply_gaze_calibration(
    raw_gx: float,
    raw_gy: float,
    profile: Optional[CalibrationProfile] = None,
    clamp: bool = True,
) -> tuple[float, float]:
    """Map raw gaze ``(raw_gx, raw_gy)`` to normalized screen coords ``(sx, sy)`` in ``[0..1]``."""
    prof = profile if profile is not None else CalibrationProfile()
    gx = float(raw_gx)
    gy = float(raw_gy)

    sx = prof.ax * gx + prof.bx * gy + prof.cx
    sy = prof.ay * gx + prof.by * gy + prof.cy

    if clamp:
        sx = max(0.0, min(1.0, sx))
        sy = max(0.0, min(1.0, sy))

    return (float(sx), float(sy))


def compute_recenter_offsets(raw_pose: Pose6DoF) -> dict[str, float]:
    """Compute zero-reference recenter offsets strictly from a RAW ``Pose6DoF``.

    Because offsets are replaced from the un-offset raw pose rather than accumulated
    from already-recentered/filtered pose values, repeated recentering exhibits zero drift.
    """
    return {
        "x": float(raw_pose.x),
        "y": float(raw_pose.y),
        "z": float(raw_pose.z),
        "yaw": float(raw_pose.yaw),
        "pitch": float(raw_pose.pitch),
        "roll": float(raw_pose.roll),
        "gaze_x": float(raw_pose.gaze_x),
        "gaze_y": float(raw_pose.gaze_y),
    }


def apply_recenter_offsets(
    raw_pose: Pose6DoF,
    offsets: Optional[Mapping[str, float]],
) -> Pose6DoF:
    """Subtract ``offsets`` from ``raw_pose`` and return a new ``Pose6DoF``."""
    if not offsets:
        return raw_pose.copy()

    return Pose6DoF(
        x=float(raw_pose.x) - float(offsets.get("x", 0.0)),
        y=float(raw_pose.y) - float(offsets.get("y", 0.0)),
        z=float(raw_pose.z) - float(offsets.get("z", 0.0)),
        yaw=float(raw_pose.yaw) - float(offsets.get("yaw", 0.0)),
        pitch=float(raw_pose.pitch) - float(offsets.get("pitch", 0.0)),
        roll=float(raw_pose.roll) - float(offsets.get("roll", 0.0)),
        gaze_x=float(raw_pose.gaze_x) - float(offsets.get("gaze_x", 0.0)),
        gaze_y=float(raw_pose.gaze_y) - float(offsets.get("gaze_y", 0.0)),
        face_detected=raw_pose.face_detected,
        confidence=raw_pose.confidence,
        face_rect=raw_pose.face_rect,
        left_eye_rect=raw_pose.left_eye_rect,
        right_eye_rect=raw_pose.right_eye_rect,
        left_pupil=raw_pose.left_pupil,
        right_pupil=raw_pose.right_pupil,
        landmarks=list(raw_pose.landmarks) if raw_pose.landmarks is not None else None,
    )

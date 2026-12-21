"""Gaze calibration regression (affine, linear head-compensated, polynomial ridge) and recenter math."""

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

CALIBRATION_TARGETS_5PT: tuple[tuple[float, float], ...] = (
    (0.50, 0.50),
    (0.10, 0.10),
    (0.90, 0.10),
    (0.10, 0.90),
    (0.90, 0.90),
)

CALIBRATION_TARGETS_9PT: tuple[tuple[float, float], ...] = (
    (0.50, 0.50),
    (0.10, 0.10),
    (0.50, 0.10),
    (0.90, 0.10),
    (0.10, 0.50),
    (0.90, 0.50),
    (0.10, 0.90),
    (0.50, 0.90),
    (0.90, 0.90),
)


def get_calibration_targets(num_points: int = 9) -> list[tuple[float, float]]:
    """Return normalized screen target coordinates starting from center.

    - ``5``: center + 4 corners (``0.10`` / ``0.90``)
    - ``9``: full 3x3 grid (``0.10``, ``0.50``, ``0.90``) starting at center ``(0.50, 0.50)``
    """
    if int(num_points) <= 5:
        return list(CALIBRATION_TARGETS_5PT)
    return list(CALIBRATION_TARGETS_9PT)


def trim_saccade_samples(
    samples: Sequence[Sequence[float]],
    trim_ratio: float = 0.25,
) -> list[tuple[float, ...]]:
    """Drop initial saccade transition samples collected when moving to a new target.

    Preserves sample tuple arity (supports both 2-tuples ``(gx, gy)`` and
    4-tuples ``(gx, gy, yaw, pitch)``). Always retains at least 1 sample if non-empty.
    """
    sample_list = [tuple(float(v) for v in sample) for sample in samples]
    n = len(sample_list)
    if n <= 1:
        return sample_list

    ratio = max(0.0, float(trim_ratio))
    if ratio <= 0.0:
        return sample_list

    drop = min(n - 1, int(n * ratio))
    return sample_list[drop:]


def _solve_ridge(design: np.ndarray, target: np.ndarray, ridge_alpha: float) -> np.ndarray:
    """Solve ridge regression ``min ||Phi w - y||^2 + alpha ||w[1:]||^2`` (unpenalized bias w[0])."""
    num_features = design.shape[1]
    reg = np.zeros((num_features, num_features), dtype=np.float64)
    if num_features > 1 and ridge_alpha > 0.0:
        for i in range(1, num_features):
            reg[i, i] = float(ridge_alpha)

    gram = design.T @ design + reg
    rhs = design.T @ target
    try:
        weights = np.linalg.solve(gram, rhs)
        if np.all(np.isfinite(weights)):
            return weights
    except np.linalg.LinAlgError:
        pass

    weights, *_ = np.linalg.lstsq(gram, rhs, rcond=None)
    return weights


def _build_head_features(
    gx: np.ndarray,
    gy: np.ndarray,
    yaw: np.ndarray,
    pitch: np.ndarray,
    model_type: str,
) -> np.ndarray:
    ones = np.ones_like(gx)
    if model_type == "poly_head":
        return np.column_stack((ones, gx, gy, yaw, pitch, gx * gx, gy * gy, gx * gy))
    return np.column_stack((ones, gx, gy, yaw, pitch))


def fit_gaze_calibration(
    target_samples: Mapping[tuple[float, float], Sequence[Sequence[float]]],
    trim_ratio: float = 0.25,
    screen_fov_deg_x: float = 50.0,
    screen_fov_deg_y: float = 30.0,
    recenter_offsets: Optional[dict[str, float]] = None,
    ridge_alpha: float = 1e-3,
) -> CalibrationProfile:
    """Fit gaze-to-screen calibration model from per-target samples.

    Accepts either:
    - 2-tuples ``(gx, gy)`` -> 2D least-squares ``"affine"`` (with 1D offset+scale fallback)
    - 4-tuples ``(gx, gy, yaw, pitch)``:
      - ``>= 8`` targets (9-pt): regularized 8-feature polynomial ``"poly_head"``
        ``[1, gx, gy, yaw, pitch, gx^2, gy^2, gx*gy]``
      - ``4..7`` targets (5-pt): regularized 5-feature linear ``"linear_head"``
        ``[1, gx, gy, yaw, pitch]``
      - ``< 4`` targets: graceful fallback to ``"affine"`` / 1D offset+scale.

    Computes true ``rmse_norm`` and estimated angular ``rmse_deg`` over all trimmed samples.
    """
    offsets = (
        dict(recenter_offsets)
        if recenter_offsets is not None
        else default_recenter_offsets()
    )

    gx_vals: list[float] = []
    gy_vals: list[float] = []
    yaw_vals: list[float] = []
    pitch_vals: list[float] = []
    sx_vals: list[float] = []
    sy_vals: list[float] = []
    valid_targets = 0
    has_head_pose = True

    for (target_sx, target_sy), raw_samples in target_samples.items():
        if not raw_samples:
            continue
        trimmed = trim_saccade_samples(raw_samples, trim_ratio=trim_ratio)
        if not trimmed:
            continue
        valid_targets += 1
        for sample in trimmed:
            if len(sample) < 2:
                continue
            gx_vals.append(float(sample[0]))
            gy_vals.append(float(sample[1]))
            if len(sample) >= 4:
                yaw_vals.append(float(sample[2]))
                pitch_vals.append(float(sample[3]))
            else:
                has_head_pose = False
                yaw_vals.append(0.0)
                pitch_vals.append(0.0)
            sx_vals.append(float(target_sx))
            sy_vals.append(float(target_sy))

    if valid_targets == 0 or not gx_vals:
        return CalibrationProfile(calibrated=False, recenter_offsets=offsets)

    gx_arr = np.asarray(gx_vals, dtype=np.float64)
    gy_arr = np.asarray(gy_vals, dtype=np.float64)
    yaw_arr = np.asarray(yaw_vals, dtype=np.float64)
    pitch_arr = np.asarray(pitch_vals, dtype=np.float64)
    sx_arr = np.asarray(sx_vals, dtype=np.float64)
    sy_arr = np.asarray(sy_vals, dtype=np.float64)

    calibration_mode = "9pt" if valid_targets >= 8 else "5pt"

    # Head-compensated polynomial / linear ridge regression for 4-tuple samples
    if has_head_pose and valid_targets >= 4:
        model_type = "poly_head" if valid_targets >= 8 else "linear_head"
        phi = _build_head_features(gx_arr, gy_arr, yaw_arr, pitch_arr, model_type)
        w_x = _solve_ridge(phi, sx_arr, ridge_alpha=ridge_alpha)
        w_y = _solve_ridge(phi, sy_arr, ridge_alpha=ridge_alpha)

        pred_x = phi @ w_x
        pred_y = phi @ w_y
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
            ax=float(w_x[1]),
            bx=float(w_x[2]),
            cx=float(w_x[0]),
            ay=float(w_y[1]),
            by=float(w_y[2]),
            cy=float(w_y[0]),
            rmse_norm=rmse_norm,
            rmse_deg=rmse_deg,
            point_count=valid_targets,
            calibrated=True,
            recenter_offsets=offsets,
            model_type=model_type,
            calibration_mode=calibration_mode,
            feature_weights_x=[float(v) for v in w_x],
            feature_weights_y=[float(v) for v in w_y],
        )

    # Classic 2D affine least-squares regression (2-tuple samples or <4 targets)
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
        model_type="affine",
        calibration_mode=calibration_mode,
        feature_weights_x=None,
        feature_weights_y=None,
    )


def apply_gaze_calibration(
    raw_gx: float,
    raw_gy: float,
    profile: Optional[CalibrationProfile] = None,
    clamp: bool = True,
    yaw: float = 0.0,
    pitch: float = 0.0,
) -> tuple[float, float]:
    """Map raw gaze ``(raw_gx, raw_gy)`` (and optional head ``yaw``, ``pitch``) to screen ``[0..1]``."""
    prof = profile if profile is not None else CalibrationProfile()
    gx = float(raw_gx)
    gy = float(raw_gy)
    yaw_f = float(yaw)
    pitch_f = float(pitch)

    if (
        prof.model_type == "poly_head"
        and prof.feature_weights_x is not None
        and prof.feature_weights_y is not None
        and len(prof.feature_weights_x) == 8
        and len(prof.feature_weights_y) == 8
    ):
        feats = (1.0, gx, gy, yaw_f, pitch_f, gx * gx, gy * gy, gx * gy)
        sx = sum(w * f for w, f in zip(prof.feature_weights_x, feats))
        sy = sum(w * f for w, f in zip(prof.feature_weights_y, feats))
    elif (
        prof.model_type == "linear_head"
        and prof.feature_weights_x is not None
        and prof.feature_weights_y is not None
        and len(prof.feature_weights_x) == 5
        and len(prof.feature_weights_y) == 5
    ):
        feats = (1.0, gx, gy, yaw_f, pitch_f)
        sx = sum(w * f for w, f in zip(prof.feature_weights_x, feats))
        sy = sum(w * f for w, f in zip(prof.feature_weights_y, feats))
    else:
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
    """Subtract ``offsets`` from ``raw_pose`` and return a new ``Pose6DoF`` preserving metadata."""
    if not offsets:
        return raw_pose.copy()

    return raw_pose.with_axes(
        x=float(raw_pose.x) - float(offsets.get("x", 0.0)),
        y=float(raw_pose.y) - float(offsets.get("y", 0.0)),
        z=float(raw_pose.z) - float(offsets.get("z", 0.0)),
        yaw=float(raw_pose.yaw) - float(offsets.get("yaw", 0.0)),
        pitch=float(raw_pose.pitch) - float(offsets.get("pitch", 0.0)),
        roll=float(raw_pose.roll) - float(offsets.get("roll", 0.0)),
        gaze_x=float(raw_pose.gaze_x) - float(offsets.get("gaze_x", 0.0)),
        gaze_y=float(raw_pose.gaze_y) - float(offsets.get("gaze_y", 0.0)),
    )

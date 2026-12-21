"""Gaze calibration regression (affine, head-compensated, 6-feature polynomial LOOCV ridge) and recenter math."""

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

LOOCV_RIDGE_CANDIDATES: tuple[float, ...] = (0.05, 0.2, 0.8, 2.5, 8.0)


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

    Preserves sample tuple arity (supports 2-tuples, 4-tuples, and 6-tuples).
    Always retains at least 1 sample if non-empty.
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


def reject_outliers_mad(
    samples: Sequence[Sequence[float]],
    z_thresh: float = 2.8,
) -> list[tuple[float, ...]]:
    """Reject outlier frames per calibration target using median and MAD.

    Uses robust scale ``max(1.4826 * mad, 1e-4)`` per feature column. Retains at
    least 3 samples (the 3 closest to the median) whenever the input has ``>= 3``
    samples, and returns the input unchanged when ``len(samples) <= 3``.
    """
    sample_list = [tuple(float(v) for v in sample) for sample in samples]
    n = len(sample_list)
    if n <= 3:
        return sample_list

    thresh = max(0.5, float(z_thresh))
    arr = np.asarray(sample_list, dtype=np.float64)
    med = np.median(arr, axis=0)
    abs_dev = np.abs(arr - med)
    mad = np.median(abs_dev, axis=0)
    scale = np.maximum(1.4826 * mad, 1e-4)
    max_z = np.max(abs_dev / scale, axis=1)

    kept_indices = [i for i in range(n) if float(max_z[i]) <= thresh]
    if len(kept_indices) >= 3:
        return [sample_list[i] for i in kept_indices]

    best_three = sorted(int(i) for i in np.argsort(max_z)[:3])
    return [sample_list[i] for i in best_three]


def _solve_ridge(
    design: np.ndarray,
    target: np.ndarray,
    ridge_alpha: float,
    penalty_multipliers: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Solve anisotropic ridge regression ``min ||Phi w - y||^2 + sum_j (alpha * m_j) w_j^2``.

    Bias column ``0`` is always unpenalized (``m_0 = 0``).
    """
    num_features = design.shape[1]
    reg = np.zeros((num_features, num_features), dtype=np.float64)
    if num_features > 1 and ridge_alpha > 0.0:
        for i in range(1, num_features):
            mult = (
                float(penalty_multipliers[i])
                if (penalty_multipliers is not None and i < len(penalty_multipliers))
                else 1.0
            )
            reg[i, i] = float(ridge_alpha) * max(0.0, mult)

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


def _min_feature_stds(model_type: str) -> tuple[float, ...]:
    """Return minimum std floors per feature column.

    Uses large floors (``>= 5.0`` deg) for head yaw/pitch so a stationary head during
    calibration never amplifies live head micro-motion, while keeping small floors
    (``0.25`` deg / ``0.02`` blend) for eye signals so natural narrow vertical eye range
    is never penalized away onto cross-axis channels.
    """
    if model_type == "eye_vor_linear":
        # [1, ex, ey, bx, by]
        return (1.0, 0.25, 0.25, 0.02, 0.02)
    if model_type == "eye_head_poly":
        return (1.0, 0.25, 0.25, 5.0, 5.0, 0.02, 0.02, 12.0, 12.0, 12.0)
    if model_type == "eye_head_linear":
        return (1.0, 0.25, 0.25, 5.0, 5.0, 0.02, 0.02)
    if model_type == "poly_head":
        return (1.0, 0.25, 0.25, 5.0, 5.0, 12.0, 12.0, 12.0)
    if model_type == "linear_head":
        return (1.0, 0.25, 0.25, 5.0, 5.0)
    return ()


def _axis_ridge_multipliers(model_type: str, axis: str) -> tuple[float, ...]:
    """Return per-feature ridge penalty multipliers with cross-axis damping.

    - ``eye_vor_linear`` (``[1, ex, ey, bx, by]``): 5x penalty on cross-axis eye channels
      (``ey``/``by`` in X equation; ``ex``/``bx`` in Y equation).
    - Head-coupled models: 10x penalty on cross-axis head rotation (``pitch`` in X, ``yaw`` in Y).
    """
    is_x = axis == "x"
    if model_type == "eye_vor_linear":
        # [1, ex, ey, bx, by]
        if is_x:
            return (0.0, 1.0, 5.0, 1.0, 5.0)
        return (0.0, 5.0, 1.0, 5.0, 1.0)

    yaw_mult = 1.0 if is_x else 10.0
    pitch_mult = 10.0 if is_x else 1.0

    if model_type == "eye_head_linear":
        # [1, ex, ey, yaw, pitch, bx, by]
        return (0.0, 1.0, 1.0, yaw_mult, pitch_mult, 1.0, 1.0)
    if model_type == "eye_head_poly":
        # [1, ex, ey, yaw, pitch, bx, by, ex^2, ey^2, ex*ey]
        return (0.0, 1.0, 1.0, yaw_mult, pitch_mult, 1.0, 1.0, 1.0, 1.0, 1.0)
    if model_type == "linear_head":
        # [1, gx, gy, yaw, pitch]
        return (0.0, 1.0, 1.0, yaw_mult, pitch_mult)
    if model_type == "poly_head":
        # [1, gx, gy, yaw, pitch, gx^2, gy^2, gx*gy]
        return (0.0, 1.0, 1.0, yaw_mult, pitch_mult, 1.0, 1.0, 1.0)
    return ()


def _standardize_design(
    design_raw: np.ndarray,
    min_stds: Optional[Sequence[float]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score standardize columns ``1..P-1`` with per-feature std floors (bias col ``0`` untouched)."""
    num_features = design_raw.shape[1]
    means = np.zeros(num_features, dtype=np.float64)
    stds = np.ones(num_features, dtype=np.float64)
    standardized = design_raw.copy()

    for j in range(1, num_features):
        col = design_raw[:, j]
        m = float(np.mean(col))
        s = float(np.std(col))
        floor = float(min_stds[j]) if (min_stds is not None and j < len(min_stds)) else 1e-6
        effective_std = max(s, floor)
        means[j] = m
        stds[j] = effective_std if effective_std > 1e-6 else 1.0
        standardized[:, j] = (col - m) / stds[j]

    return standardized, means, stds


def _select_ridge_alpha_loocv_1d(
    design_std: np.ndarray,
    target_arr: np.ndarray,
    target_ids: np.ndarray,
    num_targets: int,
    penalty_multipliers: Optional[Sequence[float]] = None,
    candidates: Sequence[float] = LOOCV_RIDGE_CANDIDATES,
) -> float:
    """Pick per-axis ridge alpha minimizing Leave-One-Target-Out CV MSE."""
    if num_targets < 2:
        return float(candidates[0])

    best_alpha = float(candidates[0])
    best_mse = float("inf")

    for cand in candidates:
        alpha = float(cand)
        sq_err_sum = 0.0
        val_count = 0
        for tid in range(num_targets):
            val_mask = target_ids == tid
            train_mask = ~val_mask
            if not np.any(val_mask) or not np.any(train_mask):
                continue
            w = _solve_ridge(
                design_std[train_mask],
                target_arr[train_mask],
                alpha,
                penalty_multipliers=penalty_multipliers,
            )
            err = design_std[val_mask] @ w - target_arr[val_mask]
            sq_err_sum += float(np.sum(err * err))
            val_count += int(np.sum(val_mask))

        mse = sq_err_sum / max(1, val_count)
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha

    return best_alpha


def _build_features_4tuple(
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


def _build_features_eye_only(
    ex: np.ndarray,
    ey: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
) -> np.ndarray:
    ones = np.ones_like(ex)
    return np.column_stack((ones, ex, ey, bx, by))


def _build_features_6tuple(
    ex: np.ndarray,
    ey: np.ndarray,
    yaw: np.ndarray,
    pitch: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    model_type: str,
) -> np.ndarray:
    ones = np.ones_like(ex)
    if model_type == "eye_head_poly":
        return np.column_stack((ones, ex, ey, yaw, pitch, bx, by, ex * ex, ey * ey, ex * ey))
    return np.column_stack((ones, ex, ey, yaw, pitch, bx, by))


def _compute_rmse_metrics(
    pred_x: np.ndarray,
    pred_y: np.ndarray,
    sx_arr: np.ndarray,
    sy_arr: np.ndarray,
    target_ids: np.ndarray,
    target_coords: list[tuple[float, float]],
    fov_x: float,
    fov_y: float,
) -> tuple[float, float, float, float]:
    """Compute both per-sample RMSE and per-target centroid RMSE (norm and deg)."""
    err_x = pred_x - sx_arr
    err_y = pred_y - sy_arr
    rmse_norm = float(math.sqrt(float(np.mean(err_x ** 2 + err_y ** 2))))
    rmse_deg = float(
        math.sqrt(float(np.mean((err_x * fov_x) ** 2 + (err_y * fov_y) ** 2)))
    )

    target_sq_norm: list[float] = []
    target_sq_deg: list[float] = []
    for tid, (tsx, tsy) in enumerate(target_coords):
        mask = target_ids == tid
        if not np.any(mask):
            continue
        tex = float(np.mean(pred_x[mask])) - tsx
        tey = float(np.mean(pred_y[mask])) - tsy
        target_sq_norm.append(tex * tex + tey * tey)
        target_sq_deg.append((tex * fov_x) ** 2 + (tey * fov_y) ** 2)

    if target_sq_norm:
        target_rmse_norm = float(math.sqrt(sum(target_sq_norm) / len(target_sq_norm)))
        target_rmse_deg = float(math.sqrt(sum(target_sq_deg) / len(target_sq_deg)))
    else:
        target_rmse_norm = rmse_norm
        target_rmse_deg = rmse_deg

    return rmse_norm, rmse_deg, target_rmse_norm, target_rmse_deg


def _fit_vor_axis_gain_robust(
    eye_vals: np.ndarray,
    angle_delta_deg: np.ndarray,
    fov_deg: float,
    sign: float,
    max_gain: float,
    resid_z_thresh: float = 3.5,
) -> float:
    """Fit ``eye_vals + sign * gain * (angle_delta / fov) ~= const`` with 1-step residual MAD IRLS.

    - ``sign = +1.0`` for X (``sx = sx_eye + gain_x * dyaw / fov_x``)
    - ``sign = -1.0`` for Y (``sy = sy_eye - gain_y * dpitch / fov_y``)
    """
    u = angle_delta_deg / fov_deg

    def _slope(mask: np.ndarray) -> float:
        u_m = u[mask]
        e_m = eye_vals[mask]
        du = u_m - float(np.mean(u_m))
        de = e_m - float(np.mean(e_m))
        var_u = float(np.mean(du * du))
        cov_eu = float(np.mean(de * du))
        raw_gain = (-sign * cov_eu) / (var_u + 1e-4)
        return max(0.0, min(max_gain, float(raw_gain)))

    all_mask = np.ones(len(u), dtype=bool)
    gain_init = _slope(all_mask)

    # 1-iteration residual MAD rejection (preserves sequential nod-then-turn head motion)
    du_all = u - float(np.mean(u))
    de_all = eye_vals - float(np.mean(eye_vals))
    resid = de_all + sign * gain_init * du_all
    med_r = float(np.median(resid))
    abs_r = np.abs(resid - med_r)
    mad_r = float(np.median(abs_r))
    scale_r = max(1.4826 * mad_r, 1e-3)
    inliers = abs_r <= (resid_z_thresh * scale_r)

    if int(np.sum(inliers)) >= 5 and float(np.std(angle_delta_deg[inliers])) > 1e-3:
        return _slope(inliers)
    return gain_init


def fit_vor_head_gains(
    profile: CalibrationProfile,
    vor_samples: Sequence[Sequence[float]],
    target_xy: tuple[float, float] = (0.5, 0.5),
    min_angle_std_deg: float = 1.5,
    max_gain: float = 2.5,
    mad_z_thresh: float = 3.5,
) -> CalibrationProfile:
    """Empirically calibrate independent horizontal (yaw) and vertical (pitch) VOR head gains.

    Accepts 6-tuple samples ``(eye_x, eye_y, yaw, pitch, blend_x, blend_y)`` collected
    while the user fixates a stationary point (e.g. center ``target_xy=(0.5, 0.5)``) and
    gently nods/turns their head. Fits centered covariance slopes with 1-step residual MAD
    outlier rejection (never rejecting valid sequential nod-then-turn head motion):
    - ``sx = sx_eye + gain_x * (dyaw / fov_x)`` -> ``gain_x = -cov(dx_eye, u_x) / (var(u_x) + 1e-4)``
    - ``sy = sy_eye - gain_y * (dpitch / fov_y)`` -> ``gain_y = +cov(dy_eye, u_y) / (var(u_y) + 1e-4)``

    Leaves an axis's gain unchanged if head motion std on that axis is ``< min_angle_std_deg``.
    """
    _ = target_xy  # Mean-centered slope fit is invariant to constant offset from target_xy
    updated = CalibrationProfile.from_dict(profile.to_dict())

    if not updated.calibrated or updated.model_type != "eye_vor_linear":
        return updated

    cleaned = [
        tuple(float(v) for v in s[:6])
        for s in vor_samples
        if len(s) >= 6 and all(math.isfinite(float(v)) for v in s[:6])
    ]
    if len(cleaned) < 5:
        return updated

    # Evaluate pure-eye baseline prediction (head compensation & offset disabled)
    eye_only_profile = CalibrationProfile.from_dict(updated.to_dict())
    eye_only_profile.head_comp_gain = 0.0
    eye_only_profile.head_comp_gain_x = 0.0
    eye_only_profile.head_comp_gain_y = 0.0
    eye_only_profile.gaze_offset_x = 0.0
    eye_only_profile.gaze_offset_y = 0.0

    sx_eye_list: list[float] = []
    sy_eye_list: list[float] = []
    dyaw_list: list[float] = []
    dpitch_list: list[float] = []

    ref_yaw = float(updated.ref_yaw)
    ref_pitch = float(updated.ref_pitch)
    fov_x = max(10.0, float(updated.screen_fov_deg_x))
    fov_y = max(10.0, float(updated.screen_fov_deg_y))

    for ex, ey, yaw, pitch, bx, by in cleaned:
        sx_e, sy_e = apply_gaze_calibration(
            ex,
            ey,
            eye_only_profile,
            clamp=False,
            yaw=yaw,
            pitch=pitch,
            eye_x=ex,
            eye_y=ey,
            blend_x=bx,
            blend_y=by,
        )
        sx_eye_list.append(sx_e)
        sy_eye_list.append(sy_e)
        dyaw_list.append(yaw - ref_yaw)
        dpitch_list.append(pitch - ref_pitch)

    sx_eye_arr = np.asarray(sx_eye_list, dtype=np.float64)
    sy_eye_arr = np.asarray(sy_eye_list, dtype=np.float64)
    dyaw_arr = np.asarray(dyaw_list, dtype=np.float64)
    dpitch_arr = np.asarray(dpitch_list, dtype=np.float64)

    gain_limit = max(0.0, float(max_gain))
    min_std = max(0.1, float(min_angle_std_deg))
    resid_thresh = max(1.0, float(mad_z_thresh))

    gain_x = updated.effective_head_comp_gain_x()
    gain_y = updated.effective_head_comp_gain_y()
    measured_any = False

    if float(np.std(dyaw_arr)) >= min_std:
        gain_x = _fit_vor_axis_gain_robust(
            sx_eye_arr, dyaw_arr, fov_x, sign=1.0, max_gain=gain_limit, resid_z_thresh=resid_thresh
        )
        measured_any = True

    if float(np.std(dpitch_arr)) >= min_std:
        gain_y = _fit_vor_axis_gain_robust(
            sy_eye_arr, dpitch_arr, fov_y, sign=-1.0, max_gain=gain_limit, resid_z_thresh=resid_thresh
        )
        measured_any = True

    if measured_any:
        updated.head_comp_gain_x = float(gain_x)
        updated.head_comp_gain_y = float(gain_y)
        updated.vor_calibrated = True

    return updated


def fit_gaze_calibration(
    target_samples: Mapping[tuple[float, float], Sequence[Sequence[float]]],
    trim_ratio: float = 0.25,
    screen_fov_deg_x: float = 50.0,
    screen_fov_deg_y: float = 30.0,
    recenter_offsets: Optional[dict[str, float]] = None,
    ridge_alpha: Optional[float] = None,
    mad_z_thresh: float = 2.8,
    head_comp_gain: float = 0.85,
    vor_samples: Optional[Sequence[Sequence[float]]] = None,
) -> CalibrationProfile:
    """Fit gaze-to-screen calibration model from per-target samples.

    Accepts:
    - 2-tuples ``(gx, gy)`` -> 2D least-squares ``"affine"`` (with 1D offset+scale fallback)
    - 4-tuples ``(gx, gy, yaw, pitch)``:
      - ``>= 8`` targets (9-pt): z-score standardized ridge ``"poly_head"`` (8 features)
      - ``4..7`` targets (5-pt): z-score standardized ridge ``"linear_head"`` (5 features)
    - 6-tuples ``(eye_x, eye_y, yaw, pitch, blend_x, blend_y)``:
      - ``>= 8`` targets (9-pt): z-score standardized ridge ``"eye_head_poly"`` (10 features)
      - ``4..7`` targets (5-pt): z-score standardized ridge ``"eye_head_linear"`` (7 features)

    Applies ``trim_saccade_samples`` followed by ``reject_outliers_mad``.
    When ``ridge_alpha is None``, selects optimal regularization via Leave-One-Target-Out
    Cross-Validation (LOOCV) over ``(0.01, 0.05, 0.2, 0.8, 2.5)``.
    Computes both per-sample ``rmse_norm``/``rmse_deg`` and per-target centroid
    ``target_rmse_norm``/``target_rmse_deg``.
    """
    offsets = (
        dict(recenter_offsets)
        if recenter_offsets is not None
        else default_recenter_offsets()
    )

    c0_vals: list[float] = []
    c1_vals: list[float] = []
    yaw_vals: list[float] = []
    pitch_vals: list[float] = []
    bx_vals: list[float] = []
    by_vals: list[float] = []
    sx_vals: list[float] = []
    sy_vals: list[float] = []
    target_id_vals: list[int] = []
    target_coords: list[tuple[float, float]] = []

    has_head_pose = True
    has_blend_channels = True

    for (target_sx, target_sy), raw_samples in target_samples.items():
        if not raw_samples:
            continue
        trimmed = trim_saccade_samples(raw_samples, trim_ratio=trim_ratio)
        cleaned = reject_outliers_mad(trimmed, z_thresh=mad_z_thresh)
        if not cleaned:
            continue

        tid = len(target_coords)
        target_coords.append((float(target_sx), float(target_sy)))
        for sample in cleaned:
            if len(sample) < 2:
                continue
            c0_vals.append(float(sample[0]))
            c1_vals.append(float(sample[1]))
            if len(sample) >= 4:
                yaw_vals.append(float(sample[2]))
                pitch_vals.append(float(sample[3]))
            else:
                has_head_pose = False
                has_blend_channels = False
                yaw_vals.append(0.0)
                pitch_vals.append(0.0)

            if len(sample) >= 6:
                bx_vals.append(float(sample[4]))
                by_vals.append(float(sample[5]))
            else:
                has_blend_channels = False
                bx_vals.append(0.0)
                by_vals.append(0.0)

            sx_vals.append(float(target_sx))
            sy_vals.append(float(target_sy))
            target_id_vals.append(tid)

    valid_targets = len(target_coords)
    if valid_targets == 0 or not c0_vals:
        return CalibrationProfile(calibrated=False, recenter_offsets=offsets)

    c0_arr = np.asarray(c0_vals, dtype=np.float64)
    c1_arr = np.asarray(c1_vals, dtype=np.float64)
    yaw_arr = np.asarray(yaw_vals, dtype=np.float64)
    pitch_arr = np.asarray(pitch_vals, dtype=np.float64)
    bx_arr = np.asarray(bx_vals, dtype=np.float64)
    by_arr = np.asarray(by_vals, dtype=np.float64)
    sx_arr = np.asarray(sx_vals, dtype=np.float64)
    sy_arr = np.asarray(sy_vals, dtype=np.float64)
    target_ids = np.asarray(target_id_vals, dtype=np.int64)

    fov_x = float(screen_fov_deg_x)
    fov_y = float(screen_fov_deg_y)
    calibration_mode = "9pt" if valid_targets >= 8 else "5pt"

    # Standardized anisotropic ridge models:
    # - 6-tuple (eye_x, eye_y, yaw, pitch, blend_x, blend_y): physical VOR model (eye_vor_linear)
    # - 4-tuple (gx, gy, yaw, pitch): poly_head / linear_head
    if has_head_pose and valid_targets >= 4:
        if has_blend_channels:
            model_type = "eye_vor_linear"
            safe_fov_x = max(10.0, fov_x)
            safe_fov_y = max(10.0, fov_y)
            gain = max(0.0, min(2.0, float(head_comp_gain)))
            ref_yaw = float(np.median(yaw_arr))
            ref_pitch = float(np.median(pitch_arr))

            # Physical VOR head rotation contribution (+yaw right -> +sx, +pitch up -> -sy)
            sx_head = gain * (yaw_arr - ref_yaw) / safe_fov_x
            sy_head = -gain * (pitch_arr - ref_pitch) / safe_fov_y
            sx_eye_target = sx_arr - sx_head
            sy_eye_target = sy_arr - sy_head

            phi_raw = _build_features_eye_only(c0_arr, c1_arr, bx_arr, by_arr)
            phi_std, means, stds = _standardize_design(
                phi_raw, min_stds=_min_feature_stds(model_type)
            )
            mults_x = _axis_ridge_multipliers(model_type, "x")
            mults_y = _axis_ridge_multipliers(model_type, "y")

            if ridge_alpha is None:
                alpha_x = _select_ridge_alpha_loocv_1d(
                    phi_std, sx_eye_target, target_ids, valid_targets, penalty_multipliers=mults_x
                )
                alpha_y = _select_ridge_alpha_loocv_1d(
                    phi_std, sy_eye_target, target_ids, valid_targets, penalty_multipliers=mults_y
                )
            else:
                alpha_x = max(0.0, float(ridge_alpha))
                alpha_y = alpha_x

            w_x = _solve_ridge(phi_std, sx_eye_target, alpha_x, penalty_multipliers=mults_x)
            w_y = _solve_ridge(phi_std, sy_eye_target, alpha_y, penalty_multipliers=mults_y)

            pred_x = (phi_std @ w_x) + sx_head
            pred_y = (phi_std @ w_y) + sy_head
            rmse_norm, rmse_deg, target_rmse_norm, target_rmse_deg = _compute_rmse_metrics(
                pred_x, pred_y, sx_arr, sy_arr, target_ids, target_coords, fov_x, fov_y
            )

            ax_lin = float(w_x[1] / stds[1])
            bx_lin = float(w_x[2] / stds[2])
            cx_lin = float(w_x[0] - ax_lin * means[1] - bx_lin * means[2])
            ay_lin = float(w_y[1] / stds[1])
            by_lin = float(w_y[2] / stds[2])
            cy_lin = float(w_y[0] - ay_lin * means[1] - by_lin * means[2])

            profile = CalibrationProfile(
                ax=ax_lin,
                bx=bx_lin,
                cx=cx_lin,
                ay=ay_lin,
                by=by_lin,
                cy=cy_lin,
                rmse_norm=rmse_norm,
                rmse_deg=rmse_deg,
                point_count=valid_targets,
                calibrated=True,
                recenter_offsets=offsets,
                model_type=model_type,
                calibration_mode=calibration_mode,
                feature_weights_x=[float(v) for v in w_x],
                feature_weights_y=[float(v) for v in w_y],
                feature_means=[float(v) for v in means],
                feature_stds=[float(v) for v in stds],
                target_rmse_norm=target_rmse_norm,
                target_rmse_deg=target_rmse_deg,
                ref_yaw=ref_yaw,
                ref_pitch=ref_pitch,
                screen_fov_deg_x=safe_fov_x,
                screen_fov_deg_y=safe_fov_y,
                head_comp_gain=gain,
            )
            if vor_samples:
                profile = fit_vor_head_gains(profile, vor_samples)
            return profile

        model_type = "poly_head" if valid_targets >= 8 else "linear_head"
        phi_raw = _build_features_4tuple(c0_arr, c1_arr, yaw_arr, pitch_arr, model_type)

        phi_std, means, stds = _standardize_design(
            phi_raw, min_stds=_min_feature_stds(model_type)
        )
        mults_x = _axis_ridge_multipliers(model_type, "x")
        mults_y = _axis_ridge_multipliers(model_type, "y")

        if ridge_alpha is None:
            alpha_x = _select_ridge_alpha_loocv_1d(
                phi_std, sx_arr, target_ids, valid_targets, penalty_multipliers=mults_x
            )
            alpha_y = _select_ridge_alpha_loocv_1d(
                phi_std, sy_arr, target_ids, valid_targets, penalty_multipliers=mults_y
            )
        else:
            alpha_x = max(0.0, float(ridge_alpha))
            alpha_y = alpha_x

        w_x = _solve_ridge(phi_std, sx_arr, alpha_x, penalty_multipliers=mults_x)
        w_y = _solve_ridge(phi_std, sy_arr, alpha_y, penalty_multipliers=mults_y)

        pred_x = phi_std @ w_x
        pred_y = phi_std @ w_y
        rmse_norm, rmse_deg, target_rmse_norm, target_rmse_deg = _compute_rmse_metrics(
            pred_x, pred_y, sx_arr, sy_arr, target_ids, target_coords, fov_x, fov_y
        )

        # Equivalent linear terms for legacy inspection
        ax_lin = float(w_x[1] / stds[1])
        bx_lin = float(w_x[2] / stds[2])
        cx_lin = float(w_x[0] - ax_lin * means[1] - bx_lin * means[2])
        ay_lin = float(w_y[1] / stds[1])
        by_lin = float(w_y[2] / stds[2])
        cy_lin = float(w_y[0] - ay_lin * means[1] - by_lin * means[2])

        return CalibrationProfile(
            ax=ax_lin,
            bx=bx_lin,
            cx=cx_lin,
            ay=ay_lin,
            by=by_lin,
            cy=cy_lin,
            rmse_norm=rmse_norm,
            rmse_deg=rmse_deg,
            point_count=valid_targets,
            calibrated=True,
            recenter_offsets=offsets,
            model_type=model_type,
            calibration_mode=calibration_mode,
            feature_weights_x=[float(v) for v in w_x],
            feature_weights_y=[float(v) for v in w_y],
            feature_means=[float(v) for v in means],
            feature_stds=[float(v) for v in stds],
            target_rmse_norm=target_rmse_norm,
            target_rmse_deg=target_rmse_deg,
        )

    # Classic 2D affine least-squares regression (2-tuple samples or <4 targets)
    use_full_affine = False
    if valid_targets >= 3 and len(c0_arr) >= 3:
        centered = np.column_stack((c0_arr - np.mean(c0_arr), c1_arr - np.mean(c1_arr)))
        singular_values = np.linalg.svd(centered, compute_uv=False)
        if len(singular_values) == 2 and singular_values[0] > 1e-6:
            if (singular_values[1] / singular_values[0]) > 1e-4:
                use_full_affine = True

    if use_full_affine:
        design = np.column_stack((c0_arr, c1_arr, np.ones_like(c0_arr)))
        coef_x, *_ = np.linalg.lstsq(design, sx_arr, rcond=None)
        coef_y, *_ = np.linalg.lstsq(design, sy_arr, rcond=None)
        ax, bx, cx = (float(coef_x[0]), float(coef_x[1]), float(coef_x[2]))
        ay, by, cy = (float(coef_y[0]), float(coef_y[1]), float(coef_y[2]))
    else:
        # Degenerate / collinear / < 3 target fallback: independent 1D scale + offset
        gx_mean = float(np.mean(c0_arr))
        gy_mean = float(np.mean(c1_arr))
        sx_mean = float(np.mean(sx_arr))
        sy_mean = float(np.mean(sy_arr))

        gx_var = float(np.mean((c0_arr - gx_mean) ** 2))
        gy_var = float(np.mean((c1_arr - gy_mean) ** 2))

        if gx_var > 1e-6:
            gx_cov = float(np.mean((c0_arr - gx_mean) * (sx_arr - sx_mean)))
            ax = gx_cov / gx_var
        else:
            ax = DEFAULT_GAZE_AX
        bx = 0.0
        cx = sx_mean - ax * gx_mean

        if gy_var > 1e-6:
            gy_cov = float(np.mean((c1_arr - gy_mean) * (sy_arr - sy_mean)))
            by = gy_cov / gy_var
        else:
            by = DEFAULT_GAZE_BY
        ay = 0.0
        cy = sy_mean - by * gy_mean

    pred_x = ax * c0_arr + bx * c1_arr + cx
    pred_y = ay * c0_arr + by * c1_arr + cy
    rmse_norm, rmse_deg, target_rmse_norm, target_rmse_deg = _compute_rmse_metrics(
        pred_x, pred_y, sx_arr, sy_arr, target_ids, target_coords, fov_x, fov_y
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
        feature_means=None,
        feature_stds=None,
        target_rmse_norm=target_rmse_norm,
        target_rmse_deg=target_rmse_deg,
    )


def apply_gaze_calibration(
    raw_gx: float,
    raw_gy: float,
    profile: Optional[CalibrationProfile] = None,
    clamp: bool = True,
    yaw: float = 0.0,
    pitch: float = 0.0,
    eye_x: Optional[float] = None,
    eye_y: Optional[float] = None,
    blend_x: float = 0.0,
    blend_y: float = 0.0,
) -> tuple[float, float]:
    """Map raw gaze features (and optional head pose / eye / blendshape channels) to screen ``[0..1]``."""
    prof = profile if profile is not None else CalibrationProfile()
    gx = float(raw_gx)
    gy = float(raw_gy)
    yaw_f = float(yaw)
    pitch_f = float(pitch)
    ex = float(eye_x) if eye_x is not None else gx
    ey = float(eye_y) if eye_y is not None else gy
    bx = float(blend_x)
    by = float(blend_y)

    feats: Optional[tuple[float, ...]] = None
    wx = prof.feature_weights_x
    wy = prof.feature_weights_y

    if wx is not None and wy is not None:
        if prof.model_type == "eye_vor_linear" and len(wx) == 5 and len(wy) == 5:
            feats = (1.0, ex, ey, bx, by)
        elif prof.model_type == "eye_head_poly" and len(wx) == 10 and len(wy) == 10:
            feats = (1.0, ex, ey, yaw_f, pitch_f, bx, by, ex * ex, ey * ey, ex * ey)
        elif prof.model_type == "eye_head_linear" and len(wx) == 7 and len(wy) == 7:
            feats = (1.0, ex, ey, yaw_f, pitch_f, bx, by)
        elif prof.model_type == "poly_head" and len(wx) == 8 and len(wy) == 8:
            feats = (1.0, gx, gy, yaw_f, pitch_f, gx * gx, gy * gy, gx * gy)
        elif prof.model_type == "linear_head" and len(wx) == 5 and len(wy) == 5:
            feats = (1.0, gx, gy, yaw_f, pitch_f)

    if feats is not None and wx is not None and wy is not None:
        means = prof.feature_means
        stds = prof.feature_stds
        if (
            means is not None
            and stds is not None
            and len(means) == len(feats)
            and len(stds) == len(feats)
        ):
            eval_feats = [feats[0]] + [
                (feats[j] - means[j]) / (stds[j] if abs(stds[j]) > 1e-12 else 1.0)
                for j in range(1, len(feats))
            ]
        else:
            eval_feats = list(feats)

        sx = sum(w * f for w, f in zip(wx, eval_feats))
        sy = sum(w * f for w, f in zip(wy, eval_feats))

        if prof.model_type == "eye_vor_linear":
            gain_x = prof.effective_head_comp_gain_x()
            gain_y = prof.effective_head_comp_gain_y()
            fov_x = max(10.0, float(prof.screen_fov_deg_x))
            fov_y = max(10.0, float(prof.screen_fov_deg_y))
            sx += gain_x * (yaw_f - float(prof.ref_yaw)) / fov_x
            sy -= gain_y * (pitch_f - float(prof.ref_pitch)) / fov_y
    else:
        sx = prof.ax * gx + prof.bx * gy + prof.cx
        sy = prof.ay * gx + prof.by * gy + prof.cy

    sx += float(prof.gaze_offset_x)
    sy += float(prof.gaze_offset_y)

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

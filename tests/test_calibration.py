"""Unit tests for gaze calibration math, saccade trimming, RMSE, and recentering."""

from __future__ import annotations

import math
import unittest

import numpy as np

from app.core.calibration_math import (
    apply_gaze_calibration,
    apply_recenter_offsets,
    compute_recenter_offsets,
    fit_gaze_calibration,
    get_calibration_targets,
    reject_outliers_mad,
    trim_saccade_samples,
)
from app.core.models import CalibrationProfile, Pose6DoF

FIVE_TARGETS: list[tuple[float, float]] = [
    (0.5, 0.5),
    (0.1, 0.1),
    (0.9, 0.1),
    (0.9, 0.9),
    (0.1, 0.9),
]


def _invert_affine(
    sx: float,
    sy: float,
    ax: float,
    bx: float,
    cx: float,
    ay: float,
    by: float,
    cy: float,
) -> tuple[float, float]:
    mat = np.array([[ax, bx], [ay, by]], dtype=np.float64)
    rhs = np.array([sx - cx, sy - cy], dtype=np.float64)
    gx, gy = np.linalg.solve(mat, rhs)
    return (float(gx), float(gy))


class TestCalibrationMath(unittest.TestCase):
    def test_trim_saccade_samples(self) -> None:
        samples = [(float(i), float(-i)) for i in range(20)]
        trimmed = trim_saccade_samples(samples, trim_ratio=0.25)
        self.assertEqual(len(trimmed), 15)
        self.assertEqual(trimmed[0], (5.0, -5.0))
        self.assertEqual(trimmed[-1], (19.0, -19.0))

        # Edge cases
        self.assertEqual(trim_saccade_samples([], trim_ratio=0.25), [])
        self.assertEqual(trim_saccade_samples([(1.0, 2.0)], trim_ratio=0.25), [(1.0, 2.0)])
        self.assertEqual(trim_saccade_samples(samples, trim_ratio=0.0), samples)
        # Never drops the last remaining sample even for large trim_ratio
        self.assertEqual(trim_saccade_samples(samples, trim_ratio=0.99), [(19.0, -19.0)])

    def test_five_point_affine_regression_with_saccade_outliers(self) -> None:
        true_ax, true_bx, true_cx = 0.012, 0.0012, 0.48
        true_ay, true_by, true_cy = -0.0009, 0.018, 0.52

        target_samples: dict[tuple[float, float], list[tuple[float, float]]] = {}
        for sx, sy in FIVE_TARGETS:
            gx, gy = _invert_affine(
                sx, sy, true_ax, true_bx, true_cx, true_ay, true_by, true_cy
            )
            # First 5 of 20 samples (25%) are wild saccade transition outliers
            outliers = [(999.0, -999.0)] * 5
            steady = [(gx, gy)] * 15
            target_samples[(sx, sy)] = outliers + steady

        profile = fit_gaze_calibration(target_samples, trim_ratio=0.25)
        self.assertTrue(profile.calibrated)
        self.assertEqual(profile.point_count, 5)
        self.assertAlmostEqual(profile.ax, true_ax, places=9)
        self.assertAlmostEqual(profile.bx, true_bx, places=9)
        self.assertAlmostEqual(profile.cx, true_cx, places=9)
        self.assertAlmostEqual(profile.ay, true_ay, places=9)
        self.assertAlmostEqual(profile.by, true_by, places=9)
        self.assertAlmostEqual(profile.cy, true_cy, places=9)
        self.assertLess(profile.rmse_norm, 1e-9)
        self.assertLess(profile.rmse_deg, 1e-9)

    def test_five_point_noisy_regression_and_real_rmse(self) -> None:
        true_ax, true_bx, true_cx = 0.011, 0.0005, 0.50
        true_ay, true_by, true_cy = -0.0004, 0.016, 0.50
        fov_x, fov_y = 50.0, 30.0

        def _make_dataset(noise_sigma: float, seed: int) -> dict[tuple[float, float], list[tuple[float, float]]]:
            rng = np.random.default_rng(seed)
            ds: dict[tuple[float, float], list[tuple[float, float]]] = {}
            for sx, sy in FIVE_TARGETS:
                gx0, gy0 = _invert_affine(
                    sx, sy, true_ax, true_bx, true_cx, true_ay, true_by, true_cy
                )
                samples = [
                    (
                        gx0 + float(rng.normal(0.0, noise_sigma)),
                        gy0 + float(rng.normal(0.0, noise_sigma)),
                    )
                    for _ in range(40)
                ]
                ds[(sx, sy)] = samples
            return ds

        low_noise_ds = _make_dataset(noise_sigma=0.5, seed=101)
        high_noise_ds = _make_dataset(noise_sigma=3.0, seed=101)

        low_prof = fit_gaze_calibration(
            low_noise_ds, trim_ratio=0.25, screen_fov_deg_x=fov_x, screen_fov_deg_y=fov_y
        )
        high_prof = fit_gaze_calibration(
            high_noise_ds, trim_ratio=0.25, screen_fov_deg_x=fov_x, screen_fov_deg_y=fov_y
        )

        self.assertTrue(low_prof.calibrated)
        self.assertEqual(low_prof.point_count, 5)
        self.assertGreater(low_prof.rmse_norm, 0.0)
        self.assertGreater(low_prof.rmse_deg, 0.0)
        # Higher noise must produce genuinely higher RMSE
        self.assertGreater(high_prof.rmse_norm, low_prof.rmse_norm * 2.0)
        self.assertGreater(high_prof.rmse_deg, low_prof.rmse_deg * 2.0)

        # Independently verify exact RMSE calculation over trimmed + MAD-cleaned samples
        sq_norm_errs: list[float] = []
        sq_deg_errs: list[float] = []
        for (sx, sy), raw_samples in low_noise_ds.items():
            cleaned = reject_outliers_mad(trim_saccade_samples(raw_samples, trim_ratio=0.25))
            for gx, gy in cleaned:
                px, py = apply_gaze_calibration(gx, gy, low_prof, clamp=False)
                ex = px - sx
                ey = py - sy
                sq_norm_errs.append(ex * ex + ey * ey)
                sq_deg_errs.append((ex * fov_x) ** 2 + (ey * fov_y) ** 2)

        expected_rmse_norm = math.sqrt(sum(sq_norm_errs) / len(sq_norm_errs))
        expected_rmse_deg = math.sqrt(sum(sq_deg_errs) / len(sq_deg_errs))
        self.assertAlmostEqual(low_prof.rmse_norm, expected_rmse_norm, places=9)
        self.assertAlmostEqual(low_prof.rmse_deg, expected_rmse_deg, places=9)

        # Accuracy on true target gaze centers
        for sx, sy in FIVE_TARGETS:
            gx0, gy0 = _invert_affine(
                sx, sy, true_ax, true_bx, true_cx, true_ay, true_by, true_cy
            )
            pred_sx, pred_sy = apply_gaze_calibration(gx0, gy0, low_prof, clamp=True)
            self.assertAlmostEqual(pred_sx, sx, delta=0.02)
            self.assertAlmostEqual(pred_sy, sy, delta=0.02)

    def test_degenerate_and_empty_inputs_handled_gracefully(self) -> None:
        empty_prof = fit_gaze_calibration({})
        self.assertFalse(empty_prof.calibrated)
        self.assertEqual(empty_prof.point_count, 0)

        # Collinear samples (only horizontal sweep, constant gy)
        collinear = {
            (0.2, 0.5): [(-20.0, 0.0)] * 8,
            (0.5, 0.5): [(0.0, 0.0)] * 8,
            (0.8, 0.5): [(20.0, 0.0)] * 8,
        }
        prof = fit_gaze_calibration(collinear, trim_ratio=0.25)
        self.assertTrue(prof.calibrated)
        self.assertTrue(math.isfinite(prof.ax) and math.isfinite(prof.by))
        sx, sy = apply_gaze_calibration(20.0, 0.0, prof)
        self.assertAlmostEqual(sx, 0.8, places=6)
        self.assertAlmostEqual(sy, 0.5, places=6)

    def test_apply_gaze_calibration_unified_y_down_and_clamping(self) -> None:
        default_prof = CalibrationProfile()
        # Center maps to (0.5, 0.5)
        self.assertEqual(apply_gaze_calibration(0.0, 0.0, default_prof), (0.5, 0.5))
        # +gaze_x is right -> sx increases
        sx_right, _ = apply_gaze_calibration(20.0, 0.0, default_prof)
        self.assertGreater(sx_right, 0.5)
        # +gaze_y is down -> sy increases
        _, sy_down = apply_gaze_calibration(0.0, 15.0, default_prof)
        self.assertGreater(sy_down, 0.5)
        # Clamping vs unclamped
        self.assertEqual(apply_gaze_calibration(500.0, -500.0, default_prof, clamp=True), (1.0, 0.0))
        unclamped_x, unclamped_y = apply_gaze_calibration(500.0, -500.0, default_prof, clamp=False)
        self.assertGreater(unclamped_x, 1.0)
        self.assertLess(unclamped_y, 0.0)

    def test_repeated_recenter_zero_drift(self) -> None:
        raw_baseline = Pose6DoF(
            x=3.5,
            y=-2.25,
            z=55.0,
            yaw=12.5,
            pitch=-7.75,
            roll=4.25,
            gaze_x=8.5,
            gaze_y=-3.25,
            face_detected=True,
        )

        # Repeatedly recentering on the raw pose must never accumulate drift
        prev_offsets = None
        for _ in range(15):
            offsets = compute_recenter_offsets(raw_baseline)
            if prev_offsets is not None:
                self.assertEqual(offsets, prev_offsets)
            prev_offsets = offsets

            centered = apply_recenter_offsets(raw_baseline, offsets)
            self.assertAlmostEqual(centered.x, 0.0, places=12)
            self.assertAlmostEqual(centered.y, 0.0, places=12)
            self.assertAlmostEqual(centered.z, 0.0, places=12)
            self.assertAlmostEqual(centered.yaw, 0.0, places=12)
            self.assertAlmostEqual(centered.pitch, 0.0, places=12)
            self.assertAlmostEqual(centered.roll, 0.0, places=12)
            self.assertAlmostEqual(centered.gaze_x, 0.0, places=12)
            self.assertAlmostEqual(centered.gaze_y, 0.0, places=12)

        # Relative motion after repeated recenter remains exact
        moved_raw = raw_baseline.copy()
        moved_raw.yaw += 6.5
        moved_raw.pitch -= 4.0
        moved_centered = apply_recenter_offsets(moved_raw, prev_offsets)
        self.assertAlmostEqual(moved_centered.yaw, 6.5, places=12)
        self.assertAlmostEqual(moved_centered.pitch, -4.0, places=12)

    def test_get_calibration_targets_5pt_and_9pt(self) -> None:
        t5 = get_calibration_targets(5)
        self.assertEqual(len(t5), 5)
        self.assertEqual(t5[0], (0.50, 0.50))
        self.assertEqual(len(set(t5)), 5)

        t9 = get_calibration_targets(9)
        self.assertEqual(len(t9), 9)
        self.assertEqual(t9[0], (0.50, 0.50))
        self.assertEqual(len(set(t9)), 9)
        xs = sorted({p[0] for p in t9})
        ys = sorted({p[1] for p in t9})
        self.assertEqual(xs, [0.10, 0.50, 0.90])
        self.assertEqual(ys, [0.10, 0.50, 0.90])

    def test_nine_point_poly_head_calibration_with_noise_and_real_rmse(self) -> None:
        """9-point calibration with 4-tuple (gx, gy, yaw, pitch) samples and head movement."""
        targets = get_calibration_targets(9)
        fov_x, fov_y = 50.0, 30.0
        rng = np.random.default_rng(2026)

        # Synthetic head-coupled ground-truth sensor model:
        #   sx ~= 0.50 + 0.012*gx + 0.004*yaw + 0.00003*gx^2
        #   sy ~= 0.50 + 0.016*gy - 0.005*pitch + 0.00002*gy^2
        def _synth_gaze(sx: float, sy: float, yaw: float, pitch: float) -> tuple[float, float]:
            gx = (sx - 0.50 - 0.004 * yaw) / 0.012
            gy = (sy - 0.50 + 0.005 * pitch) / 0.016
            # Refine 4 fixed-point iterations so quadratic term matches exact ground truth
            for _ in range(4):
                gx = (sx - 0.50 - 0.004 * yaw - 0.00003 * gx * gx) / 0.012
                gy = (sy - 0.50 + 0.005 * pitch - 0.00002 * gy * gy) / 0.016
            return (gx, gy)

        dataset: dict[tuple[float, float], list[tuple[float, float, float, float]]] = {}
        for sx, sy in targets:
            samples: list[tuple[float, float, float, float]] = []
            # First 8 of 32 samples (25%) are saccade transition outliers
            for _ in range(8):
                samples.append((88.0, -77.0, 0.0, 0.0))
            for _ in range(24):
                yaw = float(rng.uniform(-12.0, 12.0))
                pitch = float(rng.uniform(-8.0, 8.0))
                gx0, gy0 = _synth_gaze(sx, sy, yaw, pitch)
                samples.append(
                    (
                        gx0 + float(rng.normal(0.0, 0.35)),
                        gy0 + float(rng.normal(0.0, 0.35)),
                        yaw,
                        pitch,
                    )
                )
            dataset[(sx, sy)] = samples

        profile = fit_gaze_calibration(
            dataset,
            trim_ratio=0.25,
            screen_fov_deg_x=fov_x,
            screen_fov_deg_y=fov_y,
        )
        self.assertTrue(profile.calibrated)
        self.assertEqual(profile.model_type, "poly_head")
        self.assertEqual(profile.calibration_mode, "9pt")
        self.assertEqual(profile.point_count, 9)
        self.assertIsNotNone(profile.feature_weights_x)
        self.assertIsNotNone(profile.feature_weights_y)
        self.assertEqual(len(profile.feature_weights_x), 8)
        self.assertEqual(len(profile.feature_weights_y), 8)
        self.assertGreater(profile.rmse_norm, 0.0)
        self.assertGreater(profile.rmse_deg, 0.0)

        # Independently verify exact RMSE computation over trimmed + MAD-cleaned 4-tuple samples
        sq_norm_errs: list[float] = []
        sq_deg_errs: list[float] = []
        for (sx, sy), raw_samples in dataset.items():
            cleaned = reject_outliers_mad(trim_saccade_samples(raw_samples, trim_ratio=0.25))
            for gx, gy, yaw, pitch in cleaned:
                px, py = apply_gaze_calibration(gx, gy, profile, clamp=False, yaw=yaw, pitch=pitch)
                ex = px - sx
                ey = py - sy
                sq_norm_errs.append(ex * ex + ey * ey)
                sq_deg_errs.append((ex * fov_x) ** 2 + (ey * fov_y) ** 2)

        self.assertAlmostEqual(
            profile.rmse_norm, math.sqrt(sum(sq_norm_errs) / len(sq_norm_errs)), places=9
        )
        self.assertAlmostEqual(
            profile.rmse_deg, math.sqrt(sum(sq_deg_errs) / len(sq_deg_errs)), places=9
        )

        # Check accurate predictions across all 9 targets under non-zero head pose
        for sx, sy in targets:
            gx0, gy0 = _synth_gaze(sx, sy, yaw=10.0, pitch=-6.0)
            pred_x, pred_y = apply_gaze_calibration(gx0, gy0, profile, clamp=True, yaw=10.0, pitch=-6.0)
            self.assertAlmostEqual(pred_x, sx, delta=0.025)
            self.assertAlmostEqual(pred_y, sy, delta=0.025)

    def test_five_point_linear_head_calibration(self) -> None:
        targets = get_calibration_targets(5)
        rng = np.random.default_rng(77)
        dataset: dict[tuple[float, float], list[tuple[float, float, float, float]]] = {}
        for sx, sy in targets:
            samples: list[tuple[float, float, float, float]] = []
            for _ in range(20):
                yaw = float(rng.uniform(-10.0, 10.0))
                pitch = float(rng.uniform(-8.0, 8.0))
                gx = (sx - 0.50 - 0.005 * yaw) / 0.012
                gy = (sy - 0.50 + 0.004 * pitch) / 0.016
                samples.append((gx, gy, yaw, pitch))
            dataset[(sx, sy)] = samples

        profile = fit_gaze_calibration(dataset, trim_ratio=0.25)
        self.assertTrue(profile.calibrated)
        self.assertEqual(profile.model_type, "linear_head")
        self.assertEqual(profile.calibration_mode, "5pt")
        self.assertEqual(profile.point_count, 5)
        self.assertEqual(len(profile.feature_weights_x or []), 5)
        self.assertEqual(len(profile.feature_weights_y or []), 5)

        for sx, sy in targets:
            gx = (sx - 0.50 - 0.005 * 8.0) / 0.012
            gy = (sy - 0.50 + 0.004 * -5.0) / 0.016
            px, py = apply_gaze_calibration(gx, gy, profile, clamp=True, yaw=8.0, pitch=-5.0)
            self.assertAlmostEqual(px, sx, delta=0.01)
            self.assertAlmostEqual(py, sy, delta=0.01)

    def test_reject_outliers_mad(self) -> None:
        rng = np.random.default_rng(99)
        clean = [
            (10.0 + float(rng.normal(0.0, 0.3)), -5.0 + float(rng.normal(0.0, 0.3)))
            for _ in range(15)
        ]
        outliers = [(95.0, -80.0), (-60.0, 70.0)]
        mixed = clean[:5] + [outliers[0]] + clean[5:10] + [outliers[1]] + clean[10:]

        kept = reject_outliers_mad(mixed, z_thresh=2.8)
        self.assertNotIn(outliers[0], kept)
        self.assertNotIn(outliers[1], kept)
        self.assertGreaterEqual(len(kept), 12)

        # Edge cases: <= 3 samples preserved; tight threshold still keeps >= 3 samples
        small = [(1.0, 2.0), (1.1, 2.1), (99.0, -99.0)]
        self.assertEqual(reject_outliers_mad(small), small)
        self.assertGreaterEqual(len(reject_outliers_mad(mixed, z_thresh=0.5)), 3)

    def test_nine_point_eye_head_poly_loocv_generalizes_to_unseen_points(self) -> None:
        """9-point 6-tuple eye_head_poly with z-score standardization, MAD rejection, and LOOCV ridge."""
        targets = get_calibration_targets(9)
        rng = np.random.default_rng(2505)

        # Realistic coupled eye + blendshape + head + quadratic ground truth:
        #   sx = 0.50 + 0.011*ex + 0.004*yaw + 0.12*bx + 0.000025*ex^2   (bx ~= ex/35)
        #   sy = 0.50 + 0.014*ey - 0.005*pitch + 0.14*by + 0.000020*ey^2 (by ~= ey/25)
        def _synth_6tuple(sx: float, sy: float, yaw: float, pitch: float) -> tuple[float, float, float, float]:
            ex = (sx - 0.50 - 0.004 * yaw) / (0.011 + 0.12 / 35.0)
            ey = (sy - 0.50 + 0.005 * pitch) / (0.014 + 0.14 / 25.0)
            for _ in range(5):
                bx = max(-1.0, min(1.0, ex / 35.0))
                by = max(-1.0, min(1.0, ey / 25.0))
                ex = (sx - 0.50 - 0.004 * yaw - 0.12 * bx - 0.000025 * ex * ex) / 0.011
                ey = (sy - 0.50 + 0.005 * pitch - 0.14 * by - 0.000020 * ey * ey) / 0.014
            bx = max(-1.0, min(1.0, ex / 35.0))
            by = max(-1.0, min(1.0, ey / 25.0))
            return (ex, ey, bx, by)

        dataset: dict[tuple[float, float], list[tuple[float, float, float, float, float, float]]] = {}
        for sx, sy in targets:
            samples: list[tuple[float, float, float, float, float, float]] = []
            # 6 initial saccade transition outliers (dropped by trim_ratio=0.20)
            for _ in range(6):
                samples.append((70.0, -60.0, 0.0, 0.0, 1.0, -1.0))
            for i in range(26):
                yaw = float(rng.uniform(-12.0, 12.0))
                pitch = float(rng.uniform(-8.0, 8.0))
                ex0, ey0, bx0, by0 = _synth_6tuple(sx, sy, yaw, pitch)
                if i in (5, 17):
                    # Inject 2 mid-fixation blink/glitch outliers to verify MAD rejection
                    samples.append((ex0 + 45.0, ey0 - 40.0, yaw, pitch, -0.95, 0.95))
                else:
                    samples.append(
                        (
                            ex0 + float(rng.normal(0.0, 0.35)),
                            ey0 + float(rng.normal(0.0, 0.35)),
                            yaw,
                            pitch,
                            max(-1.0, min(1.0, bx0 + float(rng.normal(0.0, 0.012)))),
                            max(-1.0, min(1.0, by0 + float(rng.normal(0.0, 0.012)))),
                        )
                    )
            dataset[(sx, sy)] = samples

        # ridge_alpha=None activates per-axis Leave-One-Target-Out CV
        profile = fit_gaze_calibration(dataset, trim_ratio=0.20, ridge_alpha=None)

        self.assertTrue(profile.calibrated)
        self.assertEqual(profile.model_type, "eye_head_linear")
        self.assertEqual(profile.calibration_mode, "9pt")
        self.assertEqual(profile.point_count, 9)
        self.assertEqual(len(profile.feature_weights_x or []), 7)
        self.assertEqual(len(profile.feature_weights_y or []), 7)
        self.assertEqual(len(profile.feature_means or []), 7)
        self.assertEqual(len(profile.feature_stds or []), 7)
        self.assertGreater(profile.target_rmse_norm, 0.0)
        self.assertLess(profile.target_rmse_norm, 0.025)
        self.assertGreater(profile.target_rmse_deg, 0.0)

        # Evaluate generalization on UNSEEN screen points under non-zero head rotations
        unseen_points = [
            (0.30, 0.30, 9.0, -5.0),
            (0.70, 0.30, -8.0, 4.0),
            (0.30, 0.70, -6.0, -6.0),
            (0.70, 0.70, 10.0, 6.0),
            (0.25, 0.50, 5.0, 0.0),
            (0.75, 0.50, -5.0, 3.0),
        ]
        for sx, sy, yaw, pitch in unseen_points:
            ex0, ey0, bx0, by0 = _synth_6tuple(sx, sy, yaw, pitch)
            pred_x, pred_y = apply_gaze_calibration(
                ex0 + yaw,
                ey0 - pitch,
                profile,
                clamp=True,
                yaw=yaw,
                pitch=pitch,
                eye_x=ex0,
                eye_y=ey0,
                blend_x=bx0,
                blend_y=by0,
            )
            err = math.hypot(pred_x - sx, pred_y - sy)
            self.assertLess(err, 0.03, f"Unseen target ({sx}, {sy}) error {err:.4f} >= 0.03")

        # Backwards compatibility: saved legacy 10-feature eye_head_poly profile still evaluates cleanly
        legacy_poly = CalibrationProfile(
            model_type="eye_head_poly",
            calibration_mode="9pt",
            calibrated=True,
            point_count=9,
            feature_weights_x=[0.5, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0],
            feature_weights_y=[0.5, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0],
            feature_means=[0.0] * 10,
            feature_stds=[1.0, 10.0, 10.0, 5.0, 5.0, 0.5, 0.5, 100.0, 100.0, 100.0],
        )
        lx, ly = apply_gaze_calibration(
            10.0, -10.0, legacy_poly, clamp=False, eye_x=10.0, eye_y=-10.0
        )
        self.assertAlmostEqual(lx, 0.5 + 0.2 * 1.0 + 0.01 * 1.0, places=9)
        self.assertAlmostEqual(ly, 0.5 + 0.2 * (-1.0) + 0.01 * 1.0, places=9)

    def test_stationary_head_calibration_prevents_live_yaw_explosion(self) -> None:
        """When head stays nearly still during calibration (std ~ 0.15 deg), live 3 deg yaw must not explode."""
        targets = get_calibration_targets(9)
        rng = np.random.default_rng(2606)

        dataset: dict[tuple[float, float], list[tuple[float, float, float, float, float, float]]] = {}
        for sx, sy in targets:
            ex_base = (sx - 0.50) / 0.015
            ey_base = (sy - 0.50) / 0.020
            samples: list[tuple[float, float, float, float, float, float]] = []
            for _ in range(25):
                # Stationary head with tiny ~0.15 deg jitter during calibration
                yaw = float(rng.normal(0.0, 0.15))
                pitch = float(rng.normal(0.0, 0.15))
                ex = ex_base + float(rng.normal(0.0, 0.4))
                ey = ey_base + float(rng.normal(0.0, 0.4))
                bx = max(-1.0, min(1.0, ex / 35.0 + float(rng.normal(0.0, 0.015))))
                by = max(-1.0, min(1.0, ey / 25.0 + float(rng.normal(0.0, 0.015))))
                samples.append((ex, ey, yaw, pitch, bx, by))
            dataset[(sx, sy)] = samples

        profile = fit_gaze_calibration(dataset, trim_ratio=0.20, ridge_alpha=None)
        self.assertTrue(profile.calibrated)
        self.assertEqual(profile.model_type, "eye_head_linear")
        self.assertIsNotNone(profile.feature_stds)
        # Yaw (index 3) and pitch (index 4) stds must be floored at >= 5.0 deg
        self.assertGreaterEqual(profile.feature_stds[3], 5.0)
        self.assertGreaterEqual(profile.feature_stds[4], 5.0)

        # Baseline center gaze vs live +3 deg yaw shift must stay stable (no explosion)
        base_x, base_y = apply_gaze_calibration(
            0.0, 0.0, profile, clamp=False, yaw=0.0, pitch=0.0, eye_x=0.0, eye_y=0.0, blend_x=0.0, blend_y=0.0
        )
        moved_x, moved_y = apply_gaze_calibration(
            3.0, 0.0, profile, clamp=False, yaw=3.0, pitch=0.0, eye_x=0.0, eye_y=0.0, blend_x=0.0, blend_y=0.0
        )
        self.assertAlmostEqual(base_x, 0.50, delta=0.03)
        self.assertAlmostEqual(base_y, 0.50, delta=0.03)
        # Unclamped prediction must remain well-behaved (shift < 0.12 screen units)
        self.assertLess(abs(moved_x - base_x), 0.12)
        self.assertLess(abs(moved_y - base_y), 0.12)

    def test_side_mounted_camera_vertical_stability_no_upward_drift(self) -> None:
        """Regression test for right-mounted camera (yaw~-16, narrow vertical ey~-7): no upward runaway."""
        targets = get_calibration_targets(9)
        rng = np.random.default_rng(2707)

        dataset: dict[tuple[float, float], list[tuple[float, float, float, float, float, float]]] = {}
        for sx, sy in targets:
            # Horizontal spans ~+-14 deg (std ~ 11 deg), bx spans ~+-0.55 (std ~ 0.45)
            ex_base = (sx - 0.50) / 0.028
            bx_base = (sx - 0.50) / 0.72
            # Vertical has realistic narrow range around ey=-7.2 deg (std ~ 1.2 deg), by std ~ 0.08
            ey_base = -7.2 + (sy - 0.50) / 0.26
            by_base = -0.18 + (sy - 0.50) / 4.0

            samples: list[tuple[float, float, float, float, float, float]] = []
            for _ in range(28):
                yaw = -16.3 + float(rng.normal(0.0, 0.30))
                pitch = 0.5 + float(rng.normal(0.0, 0.30))
                ex = ex_base + float(rng.normal(0.0, 0.45))
                ey = ey_base + float(rng.normal(0.0, 0.22))
                bx = max(-1.0, min(1.0, bx_base + float(rng.normal(0.0, 0.02))))
                by = max(-1.0, min(1.0, by_base + float(rng.normal(0.0, 0.012))))
                samples.append((ex, ey, yaw, pitch, bx, by))
            dataset[(sx, sy)] = samples

        profile = fit_gaze_calibration(dataset, trim_ratio=0.20, ridge_alpha=None)
        self.assertTrue(profile.calibrated)
        self.assertEqual(profile.model_type, "eye_head_linear")
        self.assertEqual(profile.calibration_mode, "9pt")
        self.assertIsNotNone(profile.feature_weights_y)

        # 1) Cross-axis head yaw must NOT hijack vertical screen prediction sy
        self.assertLess(abs(profile.feature_weights_y[3]), 0.05)

        # 2) Looking at center (0.5, 0.5) with live yaw shift (-16.3 -> -21.3) and slight ey drop (-7.2 -> -8.2)
        #    must stay near center [0.35, 0.65] rather than running away to the top edge (0.0)
        _sx_pred, sy_pred = apply_gaze_calibration(
            0.0,
            -8.2,
            profile,
            clamp=False,
            yaw=-21.3,
            pitch=0.5,
            eye_x=0.0,
            eye_y=-8.2,
            blend_x=0.0,
            blend_y=-0.18,
        )
        self.assertGreaterEqual(sy_pred, 0.35)
        self.assertLessEqual(sy_pred, 0.65)

    def test_gaze_offset_correction_in_apply_gaze_calibration(self) -> None:
        base_prof = CalibrationProfile(calibrated=True)
        offset_prof = CalibrationProfile(
            calibrated=True, gaze_offset_x=0.08, gaze_offset_y=-0.12
        )

        bx, by = apply_gaze_calibration(0.0, 0.0, base_prof, clamp=False)
        ox, oy = apply_gaze_calibration(0.0, 0.0, offset_prof, clamp=False)
        self.assertAlmostEqual(ox - bx, 0.08, places=9)
        self.assertAlmostEqual(oy - by, -0.12, places=9)

        # Offset is applied before clamping
        high_offset = CalibrationProfile(calibrated=True, gaze_offset_x=0.80, gaze_offset_y=-0.80)
        cx, cy = apply_gaze_calibration(0.0, 0.0, high_offset, clamp=True)
        self.assertEqual((cx, cy), (1.0, 0.0))


if __name__ == "__main__":
    unittest.main()

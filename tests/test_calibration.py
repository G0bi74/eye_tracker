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

        # Independently verify exact RMSE calculation over trimmed samples
        sq_norm_errs: list[float] = []
        sq_deg_errs: list[float] = []
        for (sx, sy), raw_samples in low_noise_ds.items():
            for gx, gy in trim_saccade_samples(raw_samples, trim_ratio=0.25):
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

        # Independently verify exact RMSE computation over trimmed 4-tuple samples
        sq_norm_errs: list[float] = []
        sq_deg_errs: list[float] = []
        for (sx, sy), raw_samples in dataset.items():
            for gx, gy, yaw, pitch in trim_saccade_samples(raw_samples, trim_ratio=0.25):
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


if __name__ == "__main__":
    unittest.main()

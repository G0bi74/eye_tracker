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
    fit_vor_head_gains,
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

    def test_nine_point_eye_vor_linear_loocv_generalizes_to_unseen_points(self) -> None:
        """9-point 6-tuple eye_vor_linear with z-score standardization, MAD rejection, and LOOCV ridge."""
        targets = get_calibration_targets(9)
        fov_x, fov_y = 50.0, 30.0
        gain = 0.85
        rng = np.random.default_rng(2505)

        # Physical VOR + coupled eye/blendshape ground truth:
        #   sx = 0.50 + (0.6*ex + 0.4*bx*35)/fov_x + gain*(yaw - ref_yaw)/fov_x
        #   sy = 0.50 + (0.35*ey + 0.65*by*25)/fov_y - gain*(pitch - ref_pitch)/fov_y
        ref_yaw, ref_pitch = 2.0, -1.5

        def _synth_6tuple(sx: float, sy: float, yaw: float, pitch: float) -> tuple[float, float, float, float]:
            sx_head = gain * (yaw - ref_yaw) / fov_x
            sy_head = -gain * (pitch - ref_pitch) / fov_y
            ex = (sx - 0.50 - sx_head) * fov_x
            ey = (sy - 0.50 - sy_head) * fov_y
            bx = max(-1.0, min(1.0, ex / 35.0))
            by = max(-1.0, min(1.0, ey / 25.0))
            return (ex, ey, bx, by)

        dataset: dict[tuple[float, float], list[tuple[float, float, float, float, float, float]]] = {}
        for sx, sy in targets:
            samples: list[tuple[float, float, float, float, float, float]] = []
            # 6 initial saccade transition outliers (dropped by trim_ratio=0.20)
            for _ in range(6):
                samples.append((70.0, -60.0, ref_yaw, ref_pitch, 1.0, -1.0))
            for i in range(26):
                yaw = ref_yaw + float(rng.uniform(-4.0, 4.0))
                pitch = ref_pitch + float(rng.uniform(-3.0, 3.0))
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
        profile = fit_gaze_calibration(
            dataset,
            trim_ratio=0.20,
            screen_fov_deg_x=fov_x,
            screen_fov_deg_y=fov_y,
            ridge_alpha=None,
            head_comp_gain=gain,
        )

        self.assertTrue(profile.calibrated)
        self.assertEqual(profile.model_type, "eye_vor_linear")
        self.assertEqual(profile.calibration_mode, "9pt")
        self.assertEqual(profile.point_count, 9)
        self.assertEqual(len(profile.feature_weights_x or []), 5)
        self.assertEqual(len(profile.feature_weights_y or []), 5)
        self.assertEqual(len(profile.feature_means or []), 5)
        self.assertEqual(len(profile.feature_stds or []), 5)
        self.assertAlmostEqual(profile.ref_yaw, ref_yaw, delta=1.0)
        self.assertAlmostEqual(profile.ref_pitch, ref_pitch, delta=1.0)
        self.assertAlmostEqual(profile.head_comp_gain, gain, places=6)
        self.assertGreater(profile.target_rmse_norm, 0.0)
        self.assertLess(profile.target_rmse_norm, 0.025)
        self.assertGreater(profile.target_rmse_deg, 0.0)

        # Evaluate generalization on UNSEEN screen points under non-zero head rotations
        unseen_points = [
            (0.30, 0.30, ref_yaw + 7.0, ref_pitch - 4.0),
            (0.70, 0.30, ref_yaw - 6.0, ref_pitch + 3.0),
            (0.30, 0.70, ref_yaw - 5.0, ref_pitch - 5.0),
            (0.70, 0.70, ref_yaw + 8.0, ref_pitch + 4.0),
            (0.25, 0.50, ref_yaw + 4.0, ref_pitch),
            (0.75, 0.50, ref_yaw - 4.0, ref_pitch + 2.0),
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

        # Backwards compatibility: saved legacy eye_head_linear (7) & eye_head_poly (10) profiles still evaluate
        legacy_linear = CalibrationProfile(
            model_type="eye_head_linear",
            calibration_mode="9pt",
            calibrated=True,
            point_count=9,
            feature_weights_x=[0.5, 0.2, 0.0, 0.05, 0.0, 0.0, 0.0],
            feature_weights_y=[0.5, 0.0, 0.2, 0.0, -0.05, 0.0, 0.0],
            feature_means=[0.0] * 7,
            feature_stds=[1.0, 10.0, 10.0, 5.0, 5.0, 0.5, 0.5],
        )
        llx, lly = apply_gaze_calibration(
            10.0, -10.0, legacy_linear, clamp=False, yaw=5.0, pitch=-5.0, eye_x=10.0, eye_y=-10.0
        )
        self.assertAlmostEqual(llx, 0.5 + 0.2 + 0.05, places=9)
        self.assertAlmostEqual(lly, 0.5 - 0.2 + 0.05, places=9)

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
        self.assertEqual(profile.model_type, "eye_vor_linear")
        self.assertEqual(len(profile.feature_weights_x or []), 5)
        self.assertEqual(len(profile.feature_stds or []), 5)

        # Baseline center gaze vs live +3 deg yaw shift produces bounded physical VOR shift (zero blow-up)
        base_x, base_y = apply_gaze_calibration(
            0.0, 0.0, profile, clamp=False, yaw=profile.ref_yaw, pitch=profile.ref_pitch,
            eye_x=0.0, eye_y=0.0, blend_x=0.0, blend_y=0.0,
        )
        moved_x, moved_y = apply_gaze_calibration(
            3.0, 0.0, profile, clamp=False, yaw=profile.ref_yaw + 3.0, pitch=profile.ref_pitch,
            eye_x=0.0, eye_y=0.0, blend_x=0.0, blend_y=0.0,
        )
        self.assertAlmostEqual(base_x, 0.50, delta=0.03)
        self.assertAlmostEqual(base_y, 0.50, delta=0.03)
        # Exact physical VOR shift = 0.85 * 3.0 / 50.0 = 0.051 on X, and 0.0 on Y
        self.assertAlmostEqual(moved_x - base_x, 0.85 * 3.0 / 50.0, places=6)
        self.assertAlmostEqual(moved_y - base_y, 0.0, places=9)

    def test_side_mounted_camera_vertical_stability_no_upward_drift(self) -> None:
        """Regression test for right-mounted camera (yaw~-16, narrow vertical ey~-7): no upward runaway."""
        targets = get_calibration_targets(9)
        rng = np.random.default_rng(2707)

        dataset: dict[tuple[float, float], list[tuple[float, float, float, float, float, float]]] = {}
        for sx, sy in targets:
            ex_base = (sx - 0.50) / 0.028
            bx_base = (sx - 0.50) / 0.72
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
        self.assertEqual(profile.model_type, "eye_vor_linear")
        self.assertEqual(profile.calibration_mode, "9pt")
        self.assertAlmostEqual(profile.ref_yaw, -16.3, delta=0.5)

        # Looking at center (0.5, 0.5) with live yaw shift (-16.3 -> -21.3) and slight ey drop (-7.2 -> -8.2)
        # must stay near center [0.35, 0.65] (zero cross-axis yaw-to-Y coupling!)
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

    def test_vor_head_nod_and_turn_keeps_gaze_pinned(self) -> None:
        """Physical VOR test: nodding +-6 deg or turning +-8 deg while fixating center keeps gaze pinned."""
        targets = get_calibration_targets(9)
        fov_x, fov_y = 50.0, 30.0
        cal_yaw, cal_pitch = -6.0, 6.0
        rng = np.random.default_rng(2808)

        dataset: dict[tuple[float, float], list[tuple[float, float, float, float, float, float]]] = {}
        for sx, sy in targets:
            samples: list[tuple[float, float, float, float, float, float]] = []
            for _ in range(28):
                # Stationary head during calibration (std ~ 0.3 deg, matching real user session)
                dyaw = float(rng.normal(0.0, 0.30))
                dpitch = float(rng.normal(0.0, 0.30))
                yaw = cal_yaw + dyaw
                pitch = cal_pitch + dpitch
                # Physical VOR: eye angle in head offsets small head jitter
                ex = (sx - 0.50) * fov_x - dyaw + float(rng.normal(0.0, 0.25))
                ey = (sy - 0.50) * fov_y + dpitch + float(rng.normal(0.0, 0.20))
                bx = max(-1.0, min(1.0, ex / 35.0 + float(rng.normal(0.0, 0.01))))
                by = max(-1.0, min(1.0, ey / 25.0 + float(rng.normal(0.0, 0.01))))
                samples.append((ex, ey, yaw, pitch, bx, by))
            dataset[(sx, sy)] = samples

        profile = fit_gaze_calibration(
            dataset,
            trim_ratio=0.20,
            screen_fov_deg_x=fov_x,
            screen_fov_deg_y=fov_y,
            head_comp_gain=0.85,
        )
        self.assertEqual(profile.model_type, "eye_vor_linear")
        self.assertAlmostEqual(profile.ref_yaw, cal_yaw, delta=0.5)
        self.assertAlmostEqual(profile.ref_pitch, cal_pitch, delta=0.5)

        # 1) Head nod down (-6 deg) and tilt up (+6 deg) while fixating center (0.5, 0.5):
        #    eyes counter-rotate via VOR (delta_ey = +delta_pitch, delta_by = delta_pitch / 25.0)
        for dpitch in (-6.0, 6.0):
            with self.subTest(dpitch=dpitch):
                ey = dpitch
                by = dpitch / 25.0
                _sx, sy = apply_gaze_calibration(
                    0.0, ey - (cal_pitch + dpitch), profile, clamp=False,
                    yaw=cal_yaw, pitch=cal_pitch + dpitch,
                    eye_x=0.0, eye_y=ey, blend_x=0.0, blend_y=by,
                )
                self.assertGreaterEqual(sy, 0.42)
                self.assertLessEqual(sy, 0.58)

        # 2) Head turn left (-8 deg) and right (+8 deg) while fixating center (0.5, 0.5):
        #    eyes counter-rotate via VOR (delta_ex = -delta_yaw, delta_bx = -delta_yaw / 35.0)
        for dyaw in (-8.0, 8.0):
            with self.subTest(dyaw=dyaw):
                ex = -dyaw
                bx = -dyaw / 35.0
                sx, _sy = apply_gaze_calibration(
                    ex + (cal_yaw + dyaw), 0.0, profile, clamp=False,
                    yaw=cal_yaw + dyaw, pitch=cal_pitch,
                    eye_x=ex, eye_y=0.0, blend_x=bx, blend_y=0.0,
                )
                self.assertGreaterEqual(sx, 0.42)
                self.assertLessEqual(sx, 0.58)

        # 3) Setting head_comp_gain = 0.0 disables head compensation completely
        profile.head_comp_gain = 0.0
        sx0, sy0 = apply_gaze_calibration(
            0.0, 0.0, profile, clamp=False,
            yaw=cal_yaw, pitch=cal_pitch, eye_x=0.0, eye_y=0.0, blend_x=0.0, blend_y=0.0,
        )
        sx1, sy1 = apply_gaze_calibration(
            0.0, 0.0, profile, clamp=False,
            yaw=cal_yaw + 15.0, pitch=cal_pitch - 12.0, eye_x=0.0, eye_y=0.0, blend_x=0.0, blend_y=0.0,
        )
        self.assertAlmostEqual(sx1, sx0, places=9)
        self.assertAlmostEqual(sy1, sy0, places=9)

    def test_fit_vor_head_gains_cancels_strong_bottom_cam_pitch_coupling(self) -> None:
        """Bottom-mounted camera with narrow by/ey (~3x pitch sensitivity): VOR auto-cal measures gain_y ~2.6."""
        targets = get_calibration_targets(9)
        fov_x, fov_y = 50.0, 30.0
        cal_yaw, cal_pitch = -5.0, -8.0
        rng = np.random.default_rng(2909)

        # Calibration with narrow vertical eye/blend range (std(by) ~ 0.08, matching real bottom-cam session)
        dataset: dict[tuple[float, float], list[tuple[float, float, float, float, float, float]]] = {}
        for sx, sy in targets:
            ex_base = (sx - 0.50) * 45.0
            bx_base = ex_base / 35.0
            ey_base = -3.0 + (sy - 0.50) * 11.5
            by_base = -0.10 + (sy - 0.50) * 0.24
            samples: list[tuple[float, float, float, float, float, float]] = []
            for _ in range(26):
                yaw = cal_yaw + float(rng.normal(0.0, 0.25))
                pitch = cal_pitch + float(rng.normal(0.0, 0.25))
                ex = ex_base + float(rng.normal(0.0, 0.30))
                ey = ey_base + float(rng.normal(0.0, 0.15))
                bx = max(-1.0, min(1.0, bx_base + float(rng.normal(0.0, 0.01))))
                by = max(-1.0, min(1.0, by_base + float(rng.normal(0.0, 0.008))))
                samples.append((ex, ey, yaw, pitch, bx, by))
            dataset[(sx, sy)] = samples

        # Synthetic 4-second VOR nod+turn step while user fixates center (0.50, 0.50):
        # - Vertical: nodding pitch +-8 deg shifts eye signals by ~2.6x nominal (30.0 / 11.5 ~= 2.61)
        # - Horizontal: turning yaw +-10 deg shifts eye signals by ~0.9x nominal
        vor_samples: list[tuple[float, float, float, float, float, float]] = []
        for k in range(80):
            phase = 2.0 * math.pi * (k / 40.0)
            dyaw = 10.0 * math.sin(phase) if k >= 40 else float(rng.normal(0.0, 0.3))
            dpitch = 8.0 * math.sin(phase) if k < 40 else float(rng.normal(0.0, 0.3))
            yaw = cal_yaw + dyaw
            pitch = cal_pitch + dpitch
            ex = -0.90 * (45.0 / fov_x) * dyaw + float(rng.normal(0.0, 0.25))
            bx = max(-1.0, min(1.0, ex / 35.0 + float(rng.normal(0.0, 0.008))))
            ey = -3.0 + dpitch + float(rng.normal(0.0, 0.12))
            by = max(-1.0, min(1.0, -0.10 + 0.24 * (dpitch / 11.5) + float(rng.normal(0.0, 0.006))))
            vor_samples.append((ex, ey, yaw, pitch, bx, by))

        profile = fit_gaze_calibration(
            dataset,
            trim_ratio=0.20,
            screen_fov_deg_x=fov_x,
            screen_fov_deg_y=fov_y,
            vor_samples=vor_samples,
        )

        self.assertTrue(profile.calibrated)
        self.assertEqual(profile.model_type, "eye_vor_linear")
        self.assertTrue(profile.vor_calibrated)
        self.assertIsNotNone(profile.head_comp_gain_x)
        self.assertIsNotNone(profile.head_comp_gain_y)
        # Safe default auto-VOR ceiling max_gain=2.5 bounds gain_y <= 2.5
        self.assertGreaterEqual(profile.head_comp_gain_y, 2.2)
        self.assertLessEqual(profile.head_comp_gain_y, 2.5)
        self.assertGreaterEqual(profile.head_comp_gain_x, 0.6)
        self.assertLessEqual(profile.head_comp_gain_x, 1.3)

        # Live head nods dpitch = -7 deg and +7 deg while fixating center stay pinned in [0.43, 0.57]
        for dpitch in (-7.0, 7.0):
            with self.subTest(dpitch=dpitch):
                ey = -3.0 + dpitch
                by = -0.10 + 0.24 * (dpitch / 11.5)
                _sx, sy = apply_gaze_calibration(
                    0.0, ey, profile, clamp=False,
                    yaw=cal_yaw, pitch=cal_pitch + dpitch,
                    eye_x=0.0, eye_y=ey, blend_x=0.0, blend_y=by,
                )
                self.assertGreaterEqual(sy, 0.43)
                self.assertLessEqual(sy, 0.57)

        # Extreme 5x pitch coupling (e.g. looking down at text during VOR step) must clamp safely to <= 2.5
        extreme_vor = []
        for k in range(60):
            dpitch = 6.0 * math.sin(2.0 * math.pi * (k / 30.0))
            ey = -3.0 + 2.0 * dpitch
            by = max(-1.0, min(1.0, -0.10 + 0.24 * (2.0 * dpitch / 11.5)))
            extreme_vor.append((0.0, ey, cal_yaw, cal_pitch + dpitch, 0.0, by))
        clamped = fit_vor_head_gains(profile, extreme_vor)
        self.assertIsNotNone(clamped.head_comp_gain_y)
        self.assertLessEqual(clamped.head_comp_gain_y, 2.5)
        self.assertAlmostEqual(clamped.head_comp_gain_y, 2.5, places=6)

        # Explicit max_gain override still works cleanly
        custom_cap = fit_vor_head_gains(profile, extreme_vor, max_gain=3.2)
        self.assertAlmostEqual(custom_cap.head_comp_gain_y, 3.2, places=6)

    def test_fit_vor_head_gains_stationary_head_keeps_defaults(self) -> None:
        """When user holds head still during VOR step (std < 1.5 deg), default gains must not change."""
        targets = get_calibration_targets(9)
        rng = np.random.default_rng(2910)
        dataset: dict[tuple[float, float], list[tuple[float, float, float, float, float, float]]] = {}
        for sx, sy in targets:
            ex = (sx - 0.50) * 50.0
            ey = (sy - 0.50) * 30.0
            dataset[(sx, sy)] = [
                (
                    ex + float(rng.normal(0.0, 0.2)),
                    ey + float(rng.normal(0.0, 0.2)),
                    float(rng.normal(0.0, 0.2)),
                    float(rng.normal(0.0, 0.2)),
                    ex / 35.0,
                    ey / 25.0,
                )
                for _ in range(16)
            ]

        base = fit_gaze_calibration(dataset, trim_ratio=0.20, head_comp_gain=0.85)
        self.assertFalse(base.vor_calibrated)

        stationary_vor = [
            (
                float(rng.normal(0.0, 0.5)),
                float(rng.normal(0.0, 0.5)),
                float(rng.normal(0.0, 0.3)),
                float(rng.normal(0.0, 0.3)),
                float(rng.normal(0.0, 0.02)),
                float(rng.normal(0.0, 0.02)),
            )
            for _ in range(40)
        ]
        updated = fit_vor_head_gains(base, stationary_vor, min_angle_std_deg=1.5)
        self.assertFalse(updated.vor_calibrated)
        self.assertAlmostEqual(updated.effective_head_comp_gain_x(), 0.85, places=9)
        self.assertAlmostEqual(updated.effective_head_comp_gain_y(), 0.85, places=9)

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

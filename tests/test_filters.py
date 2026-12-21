"""Unit tests for OneEuroFilter and PoseFilterBank (app/core/filters.py)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from app.config.mechanics_loader import load_mechanics
from app.core.filters import OneEuroFilter, PoseFilterBank
from app.core.models import Pose6DoF


class TestOneEuroFilter(unittest.TestCase):
    def test_constant_signal_returns_exact_and_converges(self) -> None:
        flt = OneEuroFilter(min_cutoff=1.0, beta=0.05)
        # First sample initializes filter directly
        self.assertEqual(flt.filter(0.0, 42.0), 42.0)
        for i in range(1, 30):
            out = flt.filter(i / 60.0, 42.0)
            self.assertAlmostEqual(out, 42.0, places=9)

        # Converges from 0.0 to constant 42.0
        flt.reset()
        flt.filter(0.0, 0.0)
        out = 0.0
        for i in range(1, 240):
            out = flt.filter(i / 60.0, 42.0)
        self.assertAlmostEqual(out, 42.0, delta=0.05)

    def test_noise_attenuation(self) -> None:
        rng = np.random.default_rng(42)
        raw = 10.0 + rng.normal(0.0, 2.0, size=360)
        flt = OneEuroFilter(min_cutoff=1.0, beta=0.02)

        filtered = [flt.filter(i / 60.0, float(v)) for i, v in enumerate(raw)]
        # Skip initial 60 frames of warmup
        raw_std = float(np.std(raw[60:]))
        flt_std = float(np.std(filtered[60:]))

        self.assertLess(flt_std, 0.5 * raw_std)
        self.assertAlmostEqual(float(np.mean(filtered[60:])), 10.0, delta=0.5)

    def test_step_response_monotonic_and_beta_responsiveness(self) -> None:
        slow = OneEuroFilter(min_cutoff=1.0, beta=0.0)
        fast = OneEuroFilter(min_cutoff=1.0, beta=0.2)

        # Settle at 0.0 for 0.5 s
        for i in range(30):
            t = i / 60.0
            slow.filter(t, 0.0)
            fast.filter(t, 0.0)

        prev_slow = 0.0
        slow_after_5 = 0.0
        fast_after_5 = 0.0
        for step_idx in range(1, 61):
            t = (30 + step_idx) / 60.0
            s_out = slow.filter(t, 30.0)
            f_out = fast.filter(t, 30.0)

            self.assertGreaterEqual(s_out, prev_slow - 1e-9)
            self.assertLessEqual(s_out, 30.0 + 1e-9)
            self.assertLessEqual(f_out, 30.0 + 1e-9)
            prev_slow = s_out

            if step_idx == 5:
                slow_after_5 = s_out
                fast_after_5 = f_out

        # Higher beta reacts faster to rapid movement
        self.assertGreater(fast_after_5, slow_after_5)

    def test_dt_non_positive_and_non_finite_guards(self) -> None:
        flt = OneEuroFilter(min_cutoff=1.0, beta=0.05)
        self.assertEqual(flt.filter(1.0, 5.0), 5.0)

        # Duplicate timestamp (dt == 0) must keep previous value safely
        self.assertEqual(flt.filter(1.0, 99.0), 5.0)
        # Backwards timestamp (dt < 0) must keep previous value safely
        self.assertEqual(flt.filter(0.5, -99.0), 5.0)
        # Non-finite values must not corrupt filter state
        self.assertEqual(flt.filter(1.1, math.nan), 5.0)
        self.assertEqual(flt.filter(1.2, math.inf), 5.0)
        self.assertEqual(flt.filter(math.nan, 10.0), 5.0)

        # Next valid sample resumes smoothly from 5.0
        nxt = flt.filter(1.05, 15.0)
        self.assertTrue(math.isfinite(nxt))
        self.assertGreater(nxt, 5.0)
        self.assertLess(nxt, 15.0)

    def test_reset_clears_history(self) -> None:
        flt = OneEuroFilter(min_cutoff=1.0, beta=0.05)
        flt.filter(5.0, 50.0)
        flt.filter(5.1, 60.0)

        flt.reset()
        # Earlier timestamp after reset must seed cleanly without dt<=0 rejection
        self.assertEqual(flt.filter(0.0, -12.5), -12.5)

    def test_adaptive_steady_damping_reduces_micro_jitter(self) -> None:
        rng = np.random.default_rng(7)
        jitter = rng.normal(0.0, 0.15, size=300)

        plain = OneEuroFilter(min_cutoff=1.2, beta=0.08, adaptive_importance=0.0)
        steady = OneEuroFilter(
            min_cutoff=1.2,
            beta=0.08,
            adaptive_exponent=1.5,
            adaptive_importance=0.5,
        )

        out_plain = [plain.filter(i / 60.0, float(v)) for i, v in enumerate(jitter)]
        out_steady = [steady.filter(i / 60.0, float(v)) for i, v in enumerate(jitter)]

        self.assertLess(float(np.std(out_steady[60:])), float(np.std(out_plain[60:])))


class TestPoseFilterBank(unittest.TestCase):
    def test_filters_all_eight_axes_and_preserves_metadata(self) -> None:
        mechanics = load_mechanics()
        bank = PoseFilterBank(mechanics=mechanics, smoothing=0.5)
        self.assertEqual(set(bank.filters.keys()), set(PoseFilterBank.AXES))
        self.assertEqual(len(bank.filters), 8)

        p0 = Pose6DoF(face_detected=True, confidence=0.9)
        bank.filter_pose(0.0, p0)

        landmarks = [(10.0, 20.0), (30.0, 40.0)]
        p1 = Pose6DoF(
            x=10.0,
            y=-8.0,
            z=60.0,
            yaw=25.0,
            pitch=-15.0,
            roll=12.0,
            gaze_x=18.0,
            gaze_y=-9.0,
            face_detected=True,
            confidence=0.95,
            face_rect=(10, 20, 100, 120),
            left_eye_rect=(25, 40, 20, 15),
            right_eye_rect=(65, 40, 20, 15),
            left_pupil=(35, 47),
            right_pupil=(75, 47),
            landmarks=landmarks,
        )
        out = bank.filter_pose(1.0 / 30.0, p1)

        # Each axis should move smoothly partway toward target
        self.assertGreater(out.x, 0.0)
        self.assertLess(out.x, 10.0)
        self.assertLess(out.y, 0.0)
        self.assertGreater(out.y, -8.0)
        self.assertGreater(out.z, 0.0)
        self.assertLess(out.z, 60.0)
        self.assertGreater(out.yaw, 0.0)
        self.assertLess(out.yaw, 25.0)
        self.assertLess(out.pitch, 0.0)
        self.assertGreater(out.pitch, -15.0)
        self.assertGreater(out.roll, 0.0)
        self.assertLess(out.roll, 12.0)
        self.assertGreater(out.gaze_x, 0.0)
        self.assertLess(out.gaze_x, 18.0)
        self.assertLess(out.gaze_y, 0.0)
        self.assertGreater(out.gaze_y, -9.0)

        # Metadata preserved and landmarks copied safely
        self.assertTrue(out.face_detected)
        self.assertEqual(out.face_rect, p1.face_rect)
        self.assertEqual(out.left_pupil, p1.left_pupil)
        self.assertEqual(out.right_pupil, p1.right_pupil)
        self.assertEqual(out.landmarks, landmarks)
        landmarks.append((99.0, 99.0))
        self.assertEqual(len(out.landmarks), 2)

    def test_reset_and_smoothing_update(self) -> None:
        bank = PoseFilterBank(mechanics=load_mechanics(), smoothing=0.5)
        bank.filter_pose(1.0, Pose6DoF(x=5.0, yaw=30.0, gaze_y=12.0))
        bank.filter_pose(1.05, Pose6DoF(x=10.0, yaw=40.0, gaze_y=20.0))

        bank.reset()
        fresh = Pose6DoF(x=-3.0, y=2.0, z=45.0, yaw=-10.0, pitch=7.0, roll=-4.0, gaze_x=5.0, gaze_y=-6.0)
        out = bank.filter_pose(0.0, fresh)
        for axis in PoseFilterBank.AXES:
            self.assertEqual(getattr(out, axis), getattr(fresh, axis))

        bank.set_smoothing(0.1)
        low_smooth_fc = bank.filters["yaw"].min_cutoff
        bank.set_smoothing(0.9)
        high_smooth_fc = bank.filters["yaw"].min_cutoff
        self.assertLess(high_smooth_fc, low_smooth_fc)


if __name__ == "__main__":
    unittest.main()

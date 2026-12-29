"""Unit tests for mechanics.json loader and per-axis response curves."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from app.config.mechanics_loader import MECHANICS_KEYS, MechanicsConfig, load_mechanics
from app.config.settings_store import AppSettings, AxisConfig, SIXDOF_AXES, apply_gaming_preset
from app.core.curves import (
    apply_curve,
    apply_pose_curves,
    axis_input_output_limits,
    compute_gaze_assist_angles,
    default_control_points_for_axis,
    evaluate_custom_curve,
    sample_axis_curve,
)
from app.core.models import Pose6DoF


class TestMechanicsLoader(unittest.TestCase):
    def test_loads_all_19_sourced_constants_from_mechanics_json(self) -> None:
        cfg = load_mechanics()
        self.assertEqual(len(MECHANICS_KEYS), 19)
        self.assertEqual(len(cfg.sources), 19)
        for key in MECHANICS_KEYS:
            self.assertIn(key, cfg.sources)
            self.assertTrue(
                cfg.sources[key].startswith("0x"),
                f"Expected hex source address for {key}, got {cfg.sources[key]!r}",
            )

        # Verify exact sourced values from app/mechanics.json
        self.assertAlmostEqual(cfg.head_tracking_translation_beta, 0.05)
        self.assertAlmostEqual(cfg.head_tracking_translation_fcmin, 1.0)
        self.assertAlmostEqual(cfg.head_tracking_rotation_beta, 0.08)
        self.assertAlmostEqual(cfg.head_tracking_rotation_fcmin, 1.2)
        self.assertAlmostEqual(cfg.head_rotation_adaptive_exponent, 1.5)
        self.assertAlmostEqual(cfg.head_rotation_adaptive_importance, 0.5)
        self.assertEqual(cfg.opentrack_default_udp_port, 4242)
        self.assertAlmostEqual(cfg.head_yaw_max_output, 90.0)
        self.assertAlmostEqual(cfg.head_pitch_max_output, 60.0)
        self.assertAlmostEqual(cfg.head_roll_max_output, 45.0)
        self.assertAlmostEqual(cfg.head_rotation_deadzone, 2.0)
        self.assertAlmostEqual(cfg.head_rotation_curve_exponent, 1.4)
        self.assertEqual(cfg.gaze_overlay_color_red, 120)
        self.assertEqual(cfg.gaze_overlay_color_green, 90)
        self.assertEqual(cfg.gaze_overlay_color_blue, 230)
        self.assertEqual(cfg.gaze_overlay_color_rgb, (120, 90, 230))
        self.assertEqual(cfg.gaze_overlay_color_alpha, 180)
        self.assertEqual(cfg.gaze_overlay_radius_percentage, 45)
        self.assertIs(cfg.mouse_jump_mode, True)
        self.assertEqual(cfg.blur_intensity, 70)
        self.assertEqual(cfg.dim_intensity, 60)

    def test_missing_and_corrupt_files_fall_back_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist.json"
            cfg_missing = load_mechanics(missing)
            self.assertIsInstance(cfg_missing, MechanicsConfig)
            self.assertEqual(cfg_missing.head_yaw_max_output, 90.0)
            self.assertEqual(cfg_missing.head_pitch_max_output, 60.0)
            self.assertEqual(cfg_missing.head_roll_max_output, 45.0)

            corrupt = Path(tmp) / "corrupt.json"
            corrupt.write_text("{not valid json", encoding="utf-8")
            cfg_corrupt = load_mechanics(corrupt)
            self.assertEqual(cfg_corrupt.opentrack_default_udp_port, 4242)
            self.assertEqual(cfg_corrupt.head_rotation_deadzone, 2.0)


class TestResponseCurves(unittest.TestCase):
    def test_deadzone_behavior(self) -> None:
        for val in (-2.0, -1.2, 0.0, 1.999, 2.0):
            self.assertEqual(
                apply_curve(val, sensitivity=1.0, deadzone=2.0, max_output=90.0, exponent=1.4),
                0.0,
            )
        self.assertGreater(
            apply_curve(2.1, sensitivity=1.0, deadzone=2.0, max_output=90.0, exponent=1.4),
            0.0,
        )
        self.assertLess(
            apply_curve(-2.1, sensitivity=1.0, deadzone=2.0, max_output=90.0, exponent=1.4),
            0.0,
        )

    def test_exponent_1_4_formula_and_symmetry(self) -> None:
        # Midpoint between deadzone=2.0 and max_output=90.0 is 46.0 -> norm = 0.5
        expected = math.pow(0.5, 1.4) * 90.0
        pos = apply_curve(46.0, sensitivity=1.0, deadzone=2.0, max_output=90.0, exponent=1.4)
        neg = apply_curve(-46.0, sensitivity=1.0, deadzone=2.0, max_output=90.0, exponent=1.4)

        self.assertAlmostEqual(pos, expected, places=9)
        self.assertAlmostEqual(neg, -expected, places=9)
        # Exponent 1.4 > 1.0 produces gentle center response (< linear 45.0)
        self.assertLess(pos, 45.0)

    def test_per_axis_output_limits_90_60_45(self) -> None:
        mechanics = load_mechanics()
        settings = AppSettings.from_mechanics(mechanics)

        # Saturation check for all three rotational axes
        extreme = Pose6DoF(
            x=4.0,
            y=-3.0,
            z=50.0,
            yaw=180.0,
            pitch=-180.0,
            roll=180.0,
            gaze_x=15.0,
            gaze_y=-10.0,
            face_detected=True,
        )
        out = apply_pose_curves(extreme, settings, mechanics)
        self.assertAlmostEqual(out.yaw, 90.0, places=9)
        self.assertAlmostEqual(out.pitch, -60.0, places=9)
        self.assertAlmostEqual(out.roll, 45.0, places=9)
        self.assertAlmostEqual(out.x, 4.0, places=9)
        self.assertAlmostEqual(out.y, -3.0, places=9)
        self.assertAlmostEqual(out.z, 50.0, places=9)
        self.assertAlmostEqual(out.gaze_x, 15.0, places=9)
        self.assertAlmostEqual(out.gaze_y, -10.0, places=9)

        # Verify distinct midpoint scaling per axis (deadzone=2.0, exp=1.4)
        mid_pose = Pose6DoF(yaw=30.0, pitch=30.0, roll=30.0, face_detected=True)
        mid_out = apply_pose_curves(mid_pose, settings, mechanics)
        self.assertAlmostEqual(
            mid_out.yaw,
            apply_curve(30.0, 1.0, 2.0, 90.0, 1.4),
            places=9,
        )
        self.assertAlmostEqual(
            mid_out.pitch,
            apply_curve(30.0, 1.0, 2.0, 60.0, 1.4),
            places=9,
        )
        self.assertAlmostEqual(
            mid_out.roll,
            apply_curve(30.0, 1.0, 2.0, 45.0, 1.4),
            places=9,
        )

    def test_disabled_head_or_eye_tracking_zeroes_only_disabled_axes(self) -> None:
        mechanics = load_mechanics()
        pose = Pose6DoF(x=5.0, yaw=25.0, pitch=15.0, roll=10.0, gaze_x=12.0, gaze_y=-8.0, face_detected=True)

        no_head = AppSettings.from_mechanics(mechanics)
        no_head.head_tracking_enabled = False
        out_no_head = apply_pose_curves(pose, no_head, mechanics)
        self.assertEqual(out_no_head.x, 0.0)
        self.assertEqual(out_no_head.yaw, 0.0)
        self.assertEqual(out_no_head.pitch, 0.0)
        self.assertEqual(out_no_head.roll, 0.0)
        self.assertAlmostEqual(out_no_head.gaze_x, 12.0)
        self.assertAlmostEqual(out_no_head.gaze_y, -8.0)

        no_eye = AppSettings.from_mechanics(mechanics)
        no_eye.eye_tracking_enabled = False
        out_no_eye = apply_pose_curves(pose, no_eye, mechanics)
        self.assertGreater(out_no_eye.yaw, 0.0)
        self.assertEqual(out_no_eye.gaze_x, 0.0)
        self.assertEqual(out_no_eye.gaze_y, 0.0)

    def test_compute_gaze_assist_angles_signs_deadzone_and_bounds(self) -> None:
        # Center & inside deadzone (|dx|=0.10 <= 0.12, |dy|=0.10 <= 0.12) -> (0, 0)
        self.assertEqual(compute_gaze_assist_angles(0.50, 0.50, strength=0.5, deadzone=0.12), (0.0, 0.0))
        self.assertEqual(compute_gaze_assist_angles(0.55, 0.45, strength=0.5, deadzone=0.12), (0.0, 0.0))

        # Look right (+yaw), look left (-yaw)
        yaw_r, pitch_r = compute_gaze_assist_angles(0.95, 0.50, strength=0.5, deadzone=0.12)
        yaw_l, pitch_l = compute_gaze_assist_angles(0.05, 0.50, strength=0.5, deadzone=0.12)
        self.assertGreater(yaw_r, 0.0)
        self.assertEqual(pitch_r, 0.0)
        self.assertAlmostEqual(yaw_l, -yaw_r, places=9)
        self.assertEqual(pitch_l, 0.0)

        # Look down (-pitch because +pitch is up), look up (+pitch)
        yaw_d, pitch_d = compute_gaze_assist_angles(0.50, 0.95, strength=0.5, deadzone=0.12)
        yaw_u, pitch_u = compute_gaze_assist_angles(0.50, 0.05, strength=0.5, deadzone=0.12)
        self.assertEqual(yaw_d, 0.0)
        self.assertLess(pitch_d, 0.0)
        self.assertEqual(yaw_u, 0.0)
        self.assertAlmostEqual(pitch_u, -pitch_d, places=9)

        # Zero strength disables gaze assist completely
        self.assertEqual(compute_gaze_assist_angles(1.0, 0.0, strength=0.0), (0.0, 0.0))

        # Output never exceeds max_yaw_deg / max_pitch_deg even for extreme / out-of-range coords
        max_y, max_p = compute_gaze_assist_angles(
            1.0, 0.0, strength=1.0, deadzone=0.12, max_yaw_deg=25.0, max_pitch_deg=12.0
        )
        self.assertAlmostEqual(max_y, 25.0, places=9)
        self.assertAlmostEqual(max_p, 12.0, places=9)
        clamped_y, clamped_p = compute_gaze_assist_angles(
            2.5, -1.5, strength=1.0, deadzone=0.12, max_yaw_deg=25.0, max_pitch_deg=12.0
        )
        self.assertLessEqual(abs(clamped_y), 25.0)
        self.assertLessEqual(abs(clamped_p), 12.0)

    def test_apply_pose_curves_gaze_assisted_6dof_and_mechanics_limits(self) -> None:
        mechanics = load_mechanics()
        settings = AppSettings.from_mechanics(mechanics)
        settings.gaze_assisted_6dof = True
        settings.gaze_assist_strength = 0.5
        settings.gaze_assist_deadzone = 0.12
        settings.gaze_assist_max_yaw_deg = 25.0
        settings.gaze_assist_max_pitch_deg = 12.0

        pose = Pose6DoF(yaw=15.0, pitch=10.0, roll=8.0, face_detected=True)
        base_out = apply_pose_curves(pose, settings, mechanics, gaze_screen_xy=None)
        assist_out = apply_pose_curves(pose, settings, mechanics, gaze_screen_xy=(0.95, 0.10))

        # Looking right (0.95) & up (0.10) increases both yaw (+) and pitch (+)
        self.assertGreater(assist_out.yaw, base_out.yaw)
        self.assertGreater(assist_out.pitch, base_out.pitch)
        self.assertAlmostEqual(assist_out.roll, base_out.roll, places=9)

        # Mechanics rotation caps (90 / 60 / 45) still enforced with gaze assist active
        extreme = Pose6DoF(yaw=90.0, pitch=60.0, roll=45.0, face_detected=True)
        capped = apply_pose_curves(extreme, settings, mechanics, gaze_screen_xy=(1.0, 0.0))
        self.assertAlmostEqual(capped.yaw, 90.0, places=9)
        self.assertAlmostEqual(capped.pitch, 60.0, places=9)
        self.assertAlmostEqual(capped.roll, 45.0, places=9)

    def test_apply_pose_curves_per_axis_enable_scale_invert(self) -> None:
        mechanics = load_mechanics()
        base_settings = AppSettings.from_mechanics(mechanics)
        pose = Pose6DoF(x=4.0, y=-2.0, z=10.0, yaw=20.0, pitch=15.0, roll=12.0, face_detected=True)
        base_out = apply_pose_curves(pose, base_settings, mechanics)

        custom = AppSettings.from_mechanics(mechanics)
        custom.axis_configs["yaw"] = AxisConfig(enabled=True, scale=1.5, invert=False)
        custom.axis_configs["pitch"] = AxisConfig(enabled=True, scale=1.0, invert=True)
        custom.axis_configs["roll"] = AxisConfig(enabled=False, scale=1.0, invert=False)
        custom.axis_configs["x"] = AxisConfig(enabled=True, scale=0.5, invert=True)

        out = apply_pose_curves(pose, custom, mechanics)
        self.assertAlmostEqual(out.yaw, base_out.yaw * 1.5, places=9)
        self.assertAlmostEqual(out.pitch, -base_out.pitch, places=9)
        self.assertEqual(out.roll, 0.0)
        self.assertAlmostEqual(out.x, -pose.x * 0.5, places=9)
        self.assertAlmostEqual(out.y, base_out.y, places=9)
        self.assertAlmostEqual(out.z, base_out.z, places=9)

    def test_apply_gaming_presets_ets2_flight_default(self) -> None:
        base = AppSettings()

        ets2 = apply_gaming_preset(base, "ets2")
        self.assertFalse(base.gaze_assisted_6dof)  # original not mutated
        self.assertTrue(ets2.gaze_assisted_6dof)
        self.assertFalse(ets2.axis_configs["roll"].enabled)
        self.assertAlmostEqual(ets2.axis_configs["yaw"].scale, 1.35, places=9)
        self.assertAlmostEqual(ets2.axis_configs["pitch"].scale, 0.85, places=9)
        self.assertAlmostEqual(ets2.axis_configs["x"].scale, 0.50, places=9)
        self.assertEqual(ets2.lost_face_mode, "hold")

        flight = apply_gaming_preset(base, "flight")
        self.assertTrue(flight.gaze_assisted_6dof)
        self.assertTrue(flight.axis_configs["roll"].enabled)
        self.assertAlmostEqual(flight.axis_configs["roll"].scale, 0.75, places=9)
        self.assertAlmostEqual(flight.gaze_assist_max_pitch_deg, 18.0, places=9)

        default = apply_gaming_preset(ets2, "default")
        self.assertFalse(default.gaze_assisted_6dof)
        for axis in SIXDOF_AXES:
            cfg = default.axis_configs[axis]
            self.assertTrue(cfg.enabled)
            self.assertAlmostEqual(cfg.scale, 1.0, places=9)
            self.assertFalse(cfg.invert)

        with self.assertRaises(ValueError):
            apply_gaming_preset(base, "unknown_preset")

    def test_evaluate_custom_curve_symmetry_interpolation_hold_and_clamp(self) -> None:
        pts = [(0.0, 0.0), (3.0, 0.0), (15.0, 45.0), (30.0, 90.0)]

        # Deadzone & origin
        self.assertEqual(evaluate_custom_curve(0.0, pts, 90.0), 0.0)
        self.assertEqual(evaluate_custom_curve(2.5, pts, 90.0), 0.0)
        self.assertEqual(evaluate_custom_curve(-3.0, pts, 90.0), 0.0)

        # Piecewise-linear interpolation and odd symmetry f(-x) == -f(x)
        self.assertAlmostEqual(evaluate_custom_curve(9.0, pts, 90.0), 22.5, places=9)
        self.assertAlmostEqual(evaluate_custom_curve(-9.0, pts, 90.0), -22.5, places=9)
        self.assertAlmostEqual(evaluate_custom_curve(22.5, pts, 90.0), 67.5, places=9)
        self.assertAlmostEqual(evaluate_custom_curve(-22.5, pts, 90.0), -67.5, places=9)

        # Flat hold beyond last control point
        self.assertAlmostEqual(evaluate_custom_curve(45.0, pts, 90.0), 90.0, places=9)
        self.assertAlmostEqual(evaluate_custom_curve(-45.0, pts, 90.0), -90.0, places=9)

        # Auto-prepends (0, 0) when missing and clamps to max_output
        no_origin = [(10.0, 20.0), (20.0, 120.0)]
        self.assertAlmostEqual(evaluate_custom_curve(5.0, no_origin, 90.0), 10.0, places=9)
        self.assertAlmostEqual(evaluate_custom_curve(20.0, no_origin, 90.0), 90.0, places=9)
        self.assertAlmostEqual(evaluate_custom_curve(-20.0, no_origin, 90.0), -90.0, places=9)

    def test_sample_axis_curve_and_default_control_points(self) -> None:
        mechanics = load_mechanics()
        settings = AppSettings.from_mechanics(mechanics)

        # Rotational axis ("yaw")
        self.assertEqual(axis_input_output_limits("yaw", mechanics), (45.0, 90.0))
        xs_y, ys_y, max_in_y, max_out_y = sample_axis_curve("yaw", settings, mechanics, num_samples=50)
        self.assertEqual(len(xs_y), 50)
        self.assertEqual(len(ys_y), 50)
        self.assertEqual(xs_y[0], 0.0)
        self.assertAlmostEqual(xs_y[-1], 45.0, places=9)
        self.assertEqual((max_in_y, max_out_y), (45.0, 90.0))
        self.assertEqual(ys_y[0], 0.0)
        self.assertGreater(ys_y[-1], 0.0)

        starters_y = default_control_points_for_axis("yaw", settings, mechanics, num_points=5)
        self.assertEqual(len(starters_y), 5)
        self.assertEqual(starters_y[0], (0.0, 0.0))
        self.assertAlmostEqual(starters_y[-1][0], 45.0, places=6)
        self.assertTrue(all(starters_y[i][0] < starters_y[i + 1][0] for i in range(4)))

        # Custom curve_points reflected in sample_axis_curve
        settings.axis_configs["yaw"].curve_points = [(0.0, 0.0), (15.0, 60.0), (45.0, 90.0)]
        _, ys_custom, _, _ = sample_axis_curve("yaw", settings, mechanics, num_samples=10)
        self.assertAlmostEqual(ys_custom[-1], 90.0, places=9)

        # Translational axis ("x")
        self.assertEqual(axis_input_output_limits("x", mechanics), (30.0, 50.0))
        starters_x = default_control_points_for_axis("x", settings, mechanics, num_points=5)
        self.assertEqual(starters_x[0], (0.0, 0.0))
        self.assertAlmostEqual(starters_x[-1][0], 30.0, places=6)
        self.assertAlmostEqual(starters_x[-1][1], 30.0, places=6)

        # Disabled axis samples to all zeros
        settings.axis_configs["roll"].enabled = False
        _, ys_dis, _, _ = sample_axis_curve("roll", settings, mechanics, num_samples=10)
        self.assertEqual(ys_dis, [0.0] * 10)

    def test_apply_pose_curves_with_custom_curve_points_invert_disabled_and_gaze_assist(self) -> None:
        mechanics = load_mechanics()
        settings = AppSettings.from_mechanics(mechanics)
        settings.axis_configs["yaw"] = AxisConfig(
            enabled=True, scale=1.0, invert=False, curve_points=[(0.0, 0.0), (10.0, 30.0), (30.0, 90.0)]
        )
        settings.axis_configs["pitch"] = AxisConfig(
            enabled=True, scale=1.0, invert=True, curve_points=[(0.0, 0.0), (10.0, 20.0), (30.0, 60.0)]
        )
        settings.axis_configs["roll"] = AxisConfig(
            enabled=False, scale=1.0, invert=False, curve_points=[(0.0, 0.0), (10.0, 25.0)]
        )
        settings.axis_configs["x"] = AxisConfig(
            enabled=True, scale=1.0, invert=False, curve_points=[(0.0, 0.0), (10.0, 25.0)]
        )

        pose = Pose6DoF(x=10.0, yaw=10.0, pitch=10.0, roll=10.0, face_detected=True)
        out = apply_pose_curves(pose, settings, mechanics)
        self.assertAlmostEqual(out.yaw, 30.0, places=9)
        self.assertAlmostEqual(out.pitch, -20.0, places=9)
        self.assertEqual(out.roll, 0.0)
        self.assertAlmostEqual(out.x, 25.0, places=9)

        # Gaze-Assisted 6DoF combines cleanly on top of custom curve
        settings.gaze_assisted_6dof = True
        settings.gaze_assist_strength = 0.5
        out_assist = apply_pose_curves(pose, settings, mechanics, gaze_screen_xy=(0.95, 0.50))
        self.assertGreater(out_assist.yaw, 30.0)


if __name__ == "__main__":
    unittest.main()

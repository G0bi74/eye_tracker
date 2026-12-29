"""Unit tests for built-in and custom 6DoF gaming profiles (app/config/profiles.py)."""

from __future__ import annotations

import unittest

from app.config.profiles import (
    BUILTIN_GAME_PROFILES,
    PROFILE_ALIASES,
    apply_game_profile,
    delete_custom_profile,
    get_builtin_profile,
    get_custom_profile_name,
    list_builtin_profiles,
    save_custom_profile,
)
from app.config.settings_store import (
    SIXDOF_AXES,
    AppSettings,
    AxisConfig,
    apply_gaming_preset,
)
from app.core.models import CalibrationProfile

EXPECTED_BUILTIN_IDS: tuple[str, ...] = (
    "default",
    "ets2",
    "racing_drift",
    "flight_civil",
    "flight_combat",
    "space_sim",
    "tactical_fps",
    "offroad_sim",
)


class TestGameProfiles(unittest.TestCase):
    def test_all_eight_builtin_profiles_metadata_and_domain_tuning(self) -> None:
        specs = list_builtin_profiles()
        self.assertEqual(len(specs), 8)
        self.assertEqual(tuple(s.profile_id for s in specs), EXPECTED_BUILTIN_IDS)
        self.assertEqual(tuple(BUILTIN_GAME_PROFILES.keys()), EXPECTED_BUILTIN_IDS)

        base = AppSettings()
        applied: dict[str, AppSettings] = {}
        for spec in specs:
            with self.subTest(profile_id=spec.profile_id):
                self.assertTrue(spec.builtin)
                self.assertTrue(len(spec.name_pl.strip()) > 0)
                self.assertTrue(len(spec.name_en.strip()) > 0)
                self.assertTrue(len(spec.games_hint.strip()) > 0)
                self.assertTrue(len(spec.desc_pl.strip()) > 0)
                self.assertTrue(len(spec.desc_en.strip()) > 0)
                self.assertEqual(spec.display_name("pl"), spec.name_pl)
                self.assertEqual(spec.display_name("en"), spec.name_en)
                self.assertEqual(spec.description("pl"), spec.desc_pl)
                self.assertEqual(spec.description("en"), spec.desc_en)

                s = apply_game_profile(base, spec.profile_id)
                self.assertEqual(s.active_profile_id, spec.profile_id)
                applied[spec.profile_id] = s

        # racing_drift: roll off, low latency, high yaw, low pitch, Extended View on
        drift = applied["racing_drift"]
        self.assertFalse(drift.axis_configs["roll"].enabled)
        self.assertTrue(drift.low_latency_mode)
        self.assertGreaterEqual(drift.axis_configs["yaw"].scale, 1.4)
        self.assertLessEqual(drift.axis_configs["pitch"].scale, 0.5)
        self.assertTrue(drift.gaze_assisted_6dof)

        # flight_combat: highest yaw & pitch for "check six", low latency, full 6DoF
        combat = applied["flight_combat"]
        self.assertTrue(combat.low_latency_mode)
        for axis in SIXDOF_AXES:
            self.assertTrue(combat.axis_configs[axis].enabled)
        self.assertEqual(
            combat.axis_configs["yaw"].scale,
            max(s.axis_configs["yaw"].scale for s in applied.values()),
        )
        self.assertEqual(
            combat.axis_configs["pitch"].scale,
            max(s.axis_configs["pitch"].scale for s in applied.values()),
        )

        # tactical_fps: roll and X/Y/Z disabled, low latency, rotational free-look only
        fps = applied["tactical_fps"]
        self.assertTrue(fps.low_latency_mode)
        self.assertTrue(fps.axis_configs["yaw"].enabled)
        self.assertTrue(fps.axis_configs["pitch"].enabled)
        for disabled_axis in ("roll", "x", "y", "z"):
            self.assertFalse(fps.axis_configs[disabled_axis].enabled)

        # space_sim: full 6DoF + strong Extended View (>= 0.50)
        space = applied["space_sim"]
        for axis in SIXDOF_AXES:
            self.assertTrue(space.axis_configs[axis].enabled)
        self.assertTrue(space.gaze_assisted_6dof)
        self.assertGreaterEqual(space.gaze_assist_strength, 0.50)

        # offroad_sim: roll off, calm smoothing >= 0.50
        offroad = applied["offroad_sim"]
        self.assertFalse(offroad.axis_configs["roll"].enabled)
        self.assertGreaterEqual(offroad.smoothing, 0.50)

        # Alias "flight" -> "flight_civil" in get_builtin_profile, apply_game_profile, apply_gaming_preset
        self.assertEqual(PROFILE_ALIASES.get("flight"), "flight_civil")
        self.assertEqual(get_builtin_profile("flight").profile_id, "flight_civil")
        via_profile = apply_game_profile(base, "flight")
        via_preset = apply_gaming_preset(base, "flight")
        self.assertEqual(via_profile.active_profile_id, "flight_civil")
        self.assertEqual(via_preset.active_profile_id, "flight_civil")
        self.assertEqual(via_profile.to_dict(), via_preset.to_dict())

    def test_apply_game_profile_preserves_camera_calibration_and_udp(self) -> None:
        cal = CalibrationProfile(
            calibrated=True,
            model_type="eye_vor_linear",
            calibration_mode="9pt",
            point_count=9,
            ref_yaw=-8.5,
            ref_pitch=4.2,
            head_comp_gain_x=1.05,
            head_comp_gain_y=1.90,
            vor_calibrated=True,
        )
        original = AppSettings(
            camera_index=3,
            fps=60,
            udp_host="10.0.0.5",
            udp_port=5151,
            freetrack_enabled=True,
            language="en",
            calibration=cal,
        )

        updated = apply_game_profile(original, "racing_drift")
        # Original object not mutated
        self.assertEqual(original.active_profile_id, "default")
        self.assertFalse(original.low_latency_mode)

        # Non-gaming user state preserved verbatim
        self.assertEqual(updated.camera_index, 3)
        self.assertEqual(updated.fps, 60)
        self.assertEqual(updated.udp_host, "10.0.0.5")
        self.assertEqual(updated.udp_port, 5151)
        self.assertTrue(updated.freetrack_enabled)
        self.assertEqual(updated.language, "en")
        self.assertTrue(updated.calibration.calibrated)
        self.assertEqual(updated.calibration.model_type, "eye_vor_linear")
        self.assertAlmostEqual(updated.calibration.ref_yaw, -8.5, places=9)
        self.assertAlmostEqual(updated.calibration.head_comp_gain_y, 1.90, places=9)

    def test_custom_profile_crud_lifecycle_and_builtin_protection(self) -> None:
        settings = AppSettings()
        settings.gaze_assisted_6dof = True
        settings.gaze_assist_strength = 0.62
        settings.low_latency_mode = True
        settings.axis_configs["yaw"] = AxisConfig(enabled=True, scale=1.85, invert=False)
        settings.axis_configs["pitch"] = AxisConfig(enabled=True, scale=0.90, invert=True)

        saved, custom_id = save_custom_profile(settings, "My Drift Rig")
        self.assertTrue(custom_id.startswith("custom:"))
        self.assertEqual(saved.active_profile_id, custom_id)
        self.assertIn(custom_id, saved.custom_profiles)
        self.assertEqual(get_custom_profile_name(saved.custom_profiles[custom_id], custom_id), "My Drift Rig")

        # Switch away to another built-in profile
        switched = apply_game_profile(saved, "offroad_sim")
        self.assertEqual(switched.active_profile_id, "offroad_sim")
        self.assertFalse(switched.low_latency_mode)
        self.assertAlmostEqual(switched.axis_configs["yaw"].scale, 1.25, places=9)

        # Re-apply saved custom profile -> restores exact custom parameters
        restored = apply_game_profile(switched, custom_id)
        self.assertEqual(restored.active_profile_id, custom_id)
        self.assertTrue(restored.gaze_assisted_6dof)
        self.assertAlmostEqual(restored.gaze_assist_strength, 0.62, places=9)
        self.assertTrue(restored.low_latency_mode)
        self.assertAlmostEqual(restored.axis_configs["yaw"].scale, 1.85, places=9)
        self.assertTrue(restored.axis_configs["pitch"].invert)

        # Delete custom profile -> removed and active_profile_id resets to "default"
        after_delete = delete_custom_profile(restored, custom_id)
        self.assertNotIn(custom_id, after_delete.custom_profiles)
        self.assertEqual(after_delete.active_profile_id, "default")

        # Built-ins and unknown IDs cannot be deleted; empty names rejected
        for protected in ("default", "ets2", "flight", "racing_drift", "custom:does_not_exist"):
            with self.assertRaises(ValueError):
                delete_custom_profile(after_delete, protected)
        with self.assertRaises(ValueError):
            save_custom_profile(after_delete, "   ")
        with self.assertRaises(ValueError):
            apply_game_profile(after_delete, "nonexistent_profile")


if __name__ == "__main__":
    unittest.main()

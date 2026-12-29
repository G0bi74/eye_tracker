"""Unit tests for JSON settings persistence (app/config/settings_store.py)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.config.mechanics_loader import load_mechanics
from app.config.settings_store import (
    DEFAULT_HOTKEYS,
    SIXDOF_AXES,
    AppSettings,
    AxisConfig,
    SettingsStore,
    load_settings,
    save_settings,
)
from app.core.models import CalibrationProfile


class TestSettingsStore(unittest.TestCase):
    def test_json_roundtrip_with_calibration_profile(self) -> None:
        mechanics = load_mechanics()
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "nested" / "settings.json"
            store = SettingsStore(path=settings_path, mechanics=mechanics)

            cal = CalibrationProfile(
                ax=0.0125,
                bx=0.0007,
                cx=0.49,
                ay=-0.0005,
                by=0.0175,
                cy=0.51,
                rmse_norm=0.018,
                rmse_deg=0.92,
                point_count=5,
                calibrated=True,
                recenter_offsets={
                    "x": 1.2,
                    "y": -0.8,
                    "z": 52.0,
                    "yaw": 4.5,
                    "pitch": -3.25,
                    "roll": 1.5,
                    "gaze_x": 2.0,
                    "gaze_y": -1.5,
                },
            )

            original = AppSettings(
                camera_index=2,
                fps=60,
                mirror=False,
                camera_position="bottom",
                camera_tilt_deg=-12.5,
                head_tracking_enabled=True,
                eye_tracking_enabled=False,
                head_sensitivity=1.75,
                eye_sensitivity=0.85,
                deadzone_rot=3.5,
                curve_exponent=1.6,
                smoothing=0.72,
                overlay_enabled=False,
                overlay_radius=64,
                overlay_alpha=210,
                overlay_color_rgb=(10, 200, 150),
                overlay_screen_index=1,
                udp_enabled=False,
                udp_host="192.168.1.50",
                udp_port=5555,
                lost_face_mode="center",
                calibration=cal,
            )

            written = store.save(original)
            self.assertEqual(written, settings_path)
            self.assertTrue(settings_path.is_file())

            loaded = store.load()
            self.assertEqual(loaded.camera_index, 2)
            self.assertEqual(loaded.fps, 60)
            self.assertIs(loaded.mirror, False)
            self.assertEqual(loaded.camera_position, "bottom")
            self.assertAlmostEqual(loaded.camera_tilt_deg, -12.5)
            self.assertIs(loaded.head_tracking_enabled, True)
            self.assertIs(loaded.eye_tracking_enabled, False)
            self.assertAlmostEqual(loaded.head_sensitivity, 1.75)
            self.assertAlmostEqual(loaded.eye_sensitivity, 0.85)
            self.assertAlmostEqual(loaded.deadzone_rot, 3.5)
            self.assertAlmostEqual(loaded.curve_exponent, 1.6)
            self.assertAlmostEqual(loaded.smoothing, 0.72)
            self.assertIs(loaded.overlay_enabled, False)
            self.assertEqual(loaded.overlay_radius, 64)
            self.assertEqual(loaded.overlay_alpha, 210)
            self.assertEqual(loaded.overlay_color_rgb, (10, 200, 150))
            self.assertEqual(loaded.overlay_screen_index, 1)
            self.assertIs(loaded.udp_enabled, False)
            self.assertEqual(loaded.udp_host, "192.168.1.50")
            self.assertEqual(loaded.udp_port, 5555)
            self.assertEqual(loaded.lost_face_mode, "center")

            # CalibrationProfile round-trip
            self.assertTrue(loaded.calibration.calibrated)
            self.assertEqual(loaded.calibration.point_count, 5)
            self.assertAlmostEqual(loaded.calibration.ax, 0.0125)
            self.assertAlmostEqual(loaded.calibration.bx, 0.0007)
            self.assertAlmostEqual(loaded.calibration.cx, 0.49)
            self.assertAlmostEqual(loaded.calibration.ay, -0.0005)
            self.assertAlmostEqual(loaded.calibration.by, 0.0175)
            self.assertAlmostEqual(loaded.calibration.cy, 0.51)
            self.assertAlmostEqual(loaded.calibration.rmse_norm, 0.018)
            self.assertAlmostEqual(loaded.calibration.rmse_deg, 0.92)
            self.assertEqual(loaded.calibration.recenter_offsets, cal.recenter_offsets)

    def test_missing_and_corrupt_files_return_mechanics_defaults(self) -> None:
        mechanics = load_mechanics()
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.json"
            loaded_missing = load_settings(missing, mechanics=mechanics)
            self.assertEqual(loaded_missing.udp_port, 4242)
            self.assertAlmostEqual(loaded_missing.deadzone_rot, 2.0)
            self.assertEqual(loaded_missing.overlay_color_rgb, (120, 90, 230))
            self.assertEqual(loaded_missing.lost_face_mode, "hold")

            corrupt = Path(tmp) / "corrupt.json"
            corrupt.write_text("{{{bad-json", encoding="utf-8")
            loaded_corrupt = load_settings(corrupt, mechanics=mechanics)
            self.assertEqual(loaded_corrupt.udp_port, 4242)
            self.assertFalse(loaded_corrupt.calibration.calibrated)

    def test_from_dict_clamps_and_sanitizes_invalid_values(self) -> None:
        mechanics = load_mechanics()
        sanitized = AppSettings.from_dict(
            {
                "udp_port": 99999,
                "udp_host": "   ",
                "lost_face_mode": "explode",
                "camera_position": "sideways",
                "smoothing": 4.2,
                "overlay_color_rgb": [-10, 300, 128],
            },
            mechanics=mechanics,
        )
        self.assertEqual(sanitized.udp_port, 65535)
        self.assertEqual(sanitized.udp_host, "127.0.0.1")
        self.assertEqual(sanitized.lost_face_mode, "hold")
        self.assertEqual(sanitized.camera_position, "top")
        self.assertEqual(sanitized.smoothing, 1.0)
        self.assertEqual(sanitized.overlay_color_rgb, (0, 255, 128))

        # Direct save_settings helper also works cleanly
        with tempfile.TemporaryDirectory() as tmp:
            p = save_settings(sanitized, Path(tmp) / "direct.json")
            self.assertTrue(p.is_file())

    def test_etap2_settings_and_poly_head_calibration_roundtrip(self) -> None:
        mechanics = load_mechanics()
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "etap2_settings.json"
            store = SettingsStore(path=settings_path, mechanics=mechanics)

            wx = [0.5, 0.012, 0.0001, 0.004, -0.0002, 0.00003, 0.0, 0.00001]
            wy = [0.5, -0.0002, 0.016, 0.0001, -0.005, 0.0, 0.00002, 0.0]
            cal = CalibrationProfile(
                ax=wx[1],
                bx=wx[2],
                cx=wx[0],
                ay=wy[1],
                by=wy[2],
                cy=wy[0],
                rmse_norm=0.012,
                rmse_deg=0.58,
                point_count=9,
                calibrated=True,
                model_type="poly_head",
                calibration_mode="9pt",
                feature_weights_x=wx,
                feature_weights_y=wy,
            )

            settings = AppSettings(
                camera_position="left",
                camera_tilt_deg=11.5,
                tracker_backend="haar",
                calibration_points=5,
                show_mesh=False,
                show_gaze_ray=False,
                calibration=cal,
            )

            store.save(settings)
            loaded = store.load()
            self.assertEqual(loaded.camera_position, "left")
            self.assertAlmostEqual(loaded.camera_tilt_deg, 11.5)
            self.assertEqual(loaded.tracker_backend, "haar")
            self.assertEqual(loaded.calibration_points, 5)
            self.assertIs(loaded.show_mesh, False)
            self.assertIs(loaded.show_gaze_ray, False)
            self.assertEqual(loaded.calibration.model_type, "poly_head")
            self.assertEqual(loaded.calibration.calibration_mode, "9pt")
            self.assertEqual(loaded.calibration.feature_weights_x, wx)
            self.assertEqual(loaded.calibration.feature_weights_y, wy)

            # Invalid Etap 2 values fall back safely
            sanitized = AppSettings.from_dict(
                {
                    "tracker_backend": "nonexistent",
                    "calibration_points": 7,
                    "camera_position": "right",
                    "calibration": {"model_type": "invalid_model", "calibration_mode": "99pt"},
                },
                mechanics=mechanics,
            )
            self.assertEqual(sanitized.tracker_backend, "mediapipe")
            self.assertEqual(sanitized.calibration_points, 9)
            self.assertEqual(sanitized.camera_position, "right")
            self.assertEqual(sanitized.calibration.model_type, "affine")
            self.assertEqual(sanitized.calibration.calibration_mode, "5pt")

    def test_etap25_eye_head_poly_standardized_calibration_roundtrip(self) -> None:
        mechanics = load_mechanics()
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "etap25_settings.json"
            store = SettingsStore(path=settings_path, mechanics=mechanics)

            wx = [0.5, 0.18, 0.01, 0.04, -0.01, 0.09, 0.0, 0.005, 0.001, 0.002]
            wy = [0.5, -0.01, 0.21, 0.0, -0.05, 0.01, 0.11, 0.0, 0.004, -0.001]
            means = [0.0, 0.2, -0.1, 1.5, -0.8, 0.01, -0.02, 120.0, 80.0, -3.5]
            stds = [1.0, 14.5, 11.2, 6.4, 4.8, 0.42, 0.38, 110.0, 75.0, 95.0]

            cal = CalibrationProfile(
                ax=0.012,
                bx=0.0005,
                cx=0.50,
                ay=-0.0004,
                by=0.018,
                cy=0.50,
                rmse_norm=0.021,
                rmse_deg=0.95,
                target_rmse_norm=0.011,
                target_rmse_deg=0.49,
                point_count=9,
                calibrated=True,
                model_type="eye_head_poly",
                calibration_mode="9pt",
                feature_weights_x=wx,
                feature_weights_y=wy,
                feature_means=means,
                feature_stds=stds,
                gaze_offset_x=0.075,
                gaze_offset_y=-0.115,
            )

            settings = AppSettings(calibration=cal)
            store.save(settings)
            loaded = store.load()

            self.assertEqual(loaded.calibration.model_type, "eye_head_poly")
            self.assertEqual(loaded.calibration.calibration_mode, "9pt")
            self.assertEqual(loaded.calibration.feature_weights_x, wx)
            self.assertEqual(loaded.calibration.feature_weights_y, wy)
            self.assertEqual(loaded.calibration.feature_means, means)
            self.assertEqual(loaded.calibration.feature_stds, stds)
            self.assertAlmostEqual(loaded.calibration.target_rmse_norm, 0.011, places=9)
            self.assertAlmostEqual(loaded.calibration.target_rmse_deg, 0.49, places=9)
            self.assertAlmostEqual(loaded.calibration.gaze_offset_x, 0.075, places=9)
            self.assertAlmostEqual(loaded.calibration.gaze_offset_y, -0.115, places=9)

    def test_etap28_eye_vor_linear_calibration_roundtrip(self) -> None:
        mechanics = load_mechanics()
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "etap28_settings.json"
            store = SettingsStore(path=settings_path, mechanics=mechanics)

            wx = [0.5, 0.16, 0.005, 0.14, -0.002]
            wy = [0.5, -0.004, 0.19, 0.003, 0.15]
            means = [0.0, 0.1, -6.8, 0.01, -0.17]
            stds = [1.0, 12.0, 1.8, 0.38, 0.11]

            cal = CalibrationProfile(
                ax=0.014,
                bx=0.0003,
                cx=0.50,
                ay=-0.0002,
                by=0.032,
                cy=0.50,
                rmse_norm=0.015,
                rmse_deg=0.68,
                target_rmse_norm=0.009,
                target_rmse_deg=0.41,
                point_count=9,
                calibrated=True,
                model_type="eye_vor_linear",
                calibration_mode="9pt",
                feature_weights_x=wx,
                feature_weights_y=wy,
                feature_means=means,
                feature_stds=stds,
                ref_yaw=-6.25,
                ref_pitch=5.75,
                screen_fov_deg_x=52.0,
                screen_fov_deg_y=31.0,
                head_comp_gain=0.95,
            )

            store.save(AppSettings(calibration=cal))
            loaded = store.load()

            self.assertEqual(loaded.calibration.model_type, "eye_vor_linear")
            self.assertEqual(loaded.calibration.calibration_mode, "9pt")
            self.assertEqual(loaded.calibration.feature_weights_x, wx)
            self.assertEqual(loaded.calibration.feature_weights_y, wy)
            self.assertEqual(loaded.calibration.feature_means, means)
            self.assertEqual(loaded.calibration.feature_stds, stds)
            self.assertAlmostEqual(loaded.calibration.ref_yaw, -6.25, places=9)
            self.assertAlmostEqual(loaded.calibration.ref_pitch, 5.75, places=9)
            self.assertAlmostEqual(loaded.calibration.screen_fov_deg_x, 52.0, places=9)
            self.assertAlmostEqual(loaded.calibration.screen_fov_deg_y, 31.0, places=9)
            self.assertAlmostEqual(loaded.calibration.head_comp_gain, 0.95, places=9)

    def test_etap29_vor_per_axis_gains_and_legacy_json_compat(self) -> None:
        mechanics = load_mechanics()
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "etap29_settings.json"
            store = SettingsStore(path=settings_path, mechanics=mechanics)

            cal = CalibrationProfile(
                calibrated=True,
                model_type="eye_vor_linear",
                calibration_mode="9pt",
                head_comp_gain=0.85,
                head_comp_gain_x=0.92,
                head_comp_gain_y=2.65,
                vor_calibrated=True,
            )
            store.save(AppSettings(calibration=cal))
            loaded = store.load()

            self.assertTrue(loaded.calibration.vor_calibrated)
            self.assertAlmostEqual(loaded.calibration.head_comp_gain_x, 0.92, places=9)
            self.assertAlmostEqual(loaded.calibration.head_comp_gain_y, 2.65, places=9)
            self.assertAlmostEqual(loaded.calibration.effective_head_comp_gain_x(), 0.92, places=9)
            self.assertAlmostEqual(loaded.calibration.effective_head_comp_gain_y(), 2.65, places=9)

            # Legacy JSON without head_comp_gain_x / head_comp_gain_y / vor_calibrated falls back to head_comp_gain
            legacy = CalibrationProfile.from_dict(
                {
                    "calibrated": True,
                    "model_type": "eye_vor_linear",
                    "head_comp_gain": 1.15,
                }
            )
            self.assertFalse(legacy.vor_calibrated)
            self.assertIsNone(legacy.head_comp_gain_x)
            self.assertIsNone(legacy.head_comp_gain_y)
            self.assertAlmostEqual(legacy.effective_head_comp_gain_x(), 1.15, places=9)
            self.assertAlmostEqual(legacy.effective_head_comp_gain_y(), 1.15, places=9)

            # Out-of-range VOR gains clamp safely to [0.0, 3.5]
            clamped = CalibrationProfile.from_dict(
                {
                    "calibrated": True,
                    "model_type": "eye_vor_linear",
                    "head_comp_gain": 6.0,
                    "head_comp_gain_x": -1.0,
                    "head_comp_gain_y": 5.0,
                }
            )
            self.assertAlmostEqual(clamped.head_comp_gain, 3.5, places=9)
            self.assertAlmostEqual(clamped.head_comp_gain_x, 0.0, places=9)
            self.assertAlmostEqual(clamped.head_comp_gain_y, 3.5, places=9)
            self.assertAlmostEqual(clamped.effective_head_comp_gain_x(), 0.0, places=9)
            self.assertAlmostEqual(clamped.effective_head_comp_gain_y(), 3.5, places=9)

    def test_etap3_gaming_tray_hotkeys_and_performance_roundtrip(self) -> None:
        mechanics = load_mechanics()
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "etap3_settings.json"
            store = SettingsStore(path=settings_path, mechanics=mechanics)

            custom_hotkeys = {
                "recenter_6dof": "Ctrl+F12",
                "recenter_gaze": "Alt+G",
                "toggle_pause": "F9",
                "toggle_overlay": "Ctrl+Shift+O",
            }
            settings = AppSettings(
                freetrack_enabled=True,
                minimize_to_tray=True,
                performance_profile="gaming",
                low_latency_mode=True,
                hotkeys=custom_hotkeys,
            )
            store.save(settings)
            loaded = store.load()

            self.assertIs(loaded.freetrack_enabled, True)
            self.assertIs(loaded.minimize_to_tray, True)
            self.assertEqual(loaded.performance_profile, "gaming")
            self.assertIs(loaded.low_latency_mode, True)
            self.assertEqual(loaded.hotkeys, custom_hotkeys)
            # No Windows autostart field on AppSettings
            self.assertFalse(hasattr(loaded, "autostart"))
            self.assertFalse(hasattr(loaded, "start_with_windows"))

        # Performance profile validation ("eco", "balanced", "gaming", invalid -> "balanced")
        for valid_prof in ("eco", "balanced", "gaming"):
            s = AppSettings.from_dict({"performance_profile": valid_prof}, mechanics=mechanics)
            self.assertEqual(s.performance_profile, valid_prof)

        sanitized = AppSettings.from_dict(
            {
                "performance_profile": "turbo_invalid",
                "hotkeys": {
                    "recenter_6dof": "F8",
                    "toggle_pause": "   ",
                },
            },
            mechanics=mechanics,
        )
        self.assertEqual(sanitized.performance_profile, "balanced")
        self.assertEqual(sanitized.hotkeys["recenter_6dof"], "F8")
        # Missing or empty hotkey entries are auto-filled from DEFAULT_HOTKEYS
        self.assertEqual(sanitized.hotkeys["recenter_gaze"], DEFAULT_HOTKEYS["recenter_gaze"])
        self.assertEqual(sanitized.hotkeys["toggle_pause"], DEFAULT_HOTKEYS["toggle_pause"])
        self.assertEqual(sanitized.hotkeys["toggle_overlay"], DEFAULT_HOTKEYS["toggle_overlay"])

    def test_etap4a_gaze_assist_axis_configs_and_obs_hide_roundtrip(self) -> None:
        mechanics = load_mechanics()
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "etap4a_settings.json"
            store = SettingsStore(path=settings_path, mechanics=mechanics)

            axes = {
                "yaw": AxisConfig(enabled=True, scale=1.35, invert=False),
                "pitch": AxisConfig(enabled=True, scale=0.85, invert=True),
                "roll": AxisConfig(enabled=False, scale=0.0, invert=False),
                "x": AxisConfig(enabled=True, scale=0.50, invert=False),
                "y": AxisConfig(enabled=True, scale=0.60, invert=True),
                "z": AxisConfig(enabled=True, scale=0.75, invert=False),
            }
            settings = AppSettings(
                gaze_assisted_6dof=True,
                gaze_assist_strength=0.45,
                gaze_assist_deadzone=0.14,
                gaze_assist_max_yaw_deg=28.0,
                gaze_assist_max_pitch_deg=15.0,
                axis_configs=axes,
                overlay_hide_from_capture=True,
            )

            store.save(settings)
            loaded = store.load()

            self.assertIs(loaded.gaze_assisted_6dof, True)
            self.assertAlmostEqual(loaded.gaze_assist_strength, 0.45, places=9)
            self.assertAlmostEqual(loaded.gaze_assist_deadzone, 0.14, places=9)
            self.assertAlmostEqual(loaded.gaze_assist_max_yaw_deg, 28.0, places=9)
            self.assertAlmostEqual(loaded.gaze_assist_max_pitch_deg, 15.0, places=9)
            self.assertIs(loaded.overlay_hide_from_capture, True)
            self.assertEqual(set(loaded.axis_configs.keys()), set(SIXDOF_AXES))
            for axis, expected_cfg in axes.items():
                actual = loaded.axis_configs[axis]
                self.assertEqual(actual.enabled, expected_cfg.enabled)
                self.assertAlmostEqual(actual.scale, expected_cfg.scale, places=9)
                self.assertEqual(actual.invert, expected_cfg.invert)

        # Clamping & partial axis_configs auto-fill validation
        clamped = AppSettings.from_dict(
            {
                "gaze_assist_strength": 2.5,
                "gaze_assist_deadzone": 0.90,
                "gaze_assist_max_yaw_deg": 120.0,
                "gaze_assist_max_pitch_deg": 80.0,
                "axis_configs": {
                    "yaw": {"enabled": True, "scale": 9.5, "invert": True},
                    "roll": {"enabled": False, "scale": -2.0, "invert": False},
                },
            },
            mechanics=mechanics,
        )
        self.assertAlmostEqual(clamped.gaze_assist_strength, 1.0, places=9)
        self.assertAlmostEqual(clamped.gaze_assist_deadzone, 0.40, places=9)
        self.assertAlmostEqual(clamped.gaze_assist_max_yaw_deg, 60.0, places=9)
        self.assertAlmostEqual(clamped.gaze_assist_max_pitch_deg, 35.0, places=9)
        self.assertEqual(set(clamped.axis_configs.keys()), set(SIXDOF_AXES))
        self.assertAlmostEqual(clamped.axis_configs["yaw"].scale, 3.0, places=9)
        self.assertTrue(clamped.axis_configs["yaw"].invert)
        self.assertAlmostEqual(clamped.axis_configs["roll"].scale, 0.0, places=9)
        self.assertFalse(clamped.axis_configs["roll"].enabled)
        self.assertAlmostEqual(clamped.axis_configs["pitch"].scale, 1.0, places=9)

    def test_etap4b_language_mouse_warp_and_smart_blur_roundtrip(self) -> None:
        mechanics = load_mechanics()
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "etap4b_settings.json"
            store = SettingsStore(path=settings_path, mechanics=mechanics)

            settings = AppSettings(
                language="en",
                mouse_warp_enabled=True,
                mouse_warp_min_distance_px=240,
                mouse_warp_cooldown_sec=0.85,
                smart_blur_enabled=True,
                smart_blur_delay_sec=1.8,
                smart_blur_dim_intensity=0.75,
                smart_blur_away_yaw_deg=40.0,
            )
            store.save(settings)
            loaded = store.load()

            self.assertEqual(loaded.language, "en")
            self.assertIs(loaded.mouse_warp_enabled, True)
            self.assertEqual(loaded.mouse_warp_min_distance_px, 240)
            self.assertAlmostEqual(loaded.mouse_warp_cooldown_sec, 0.85, places=9)
            self.assertIs(loaded.smart_blur_enabled, True)
            self.assertAlmostEqual(loaded.smart_blur_delay_sec, 1.8, places=9)
            self.assertAlmostEqual(loaded.smart_blur_dim_intensity, 0.75, places=9)
            self.assertAlmostEqual(loaded.smart_blur_away_yaw_deg, 40.0, places=9)

        # Validation & clamping checks
        sanitized = AppSettings.from_dict(
            {
                "language": "fr",
                "mouse_warp_min_distance_px": 5,
                "mouse_warp_cooldown_sec": 99.0,
                "smart_blur_delay_sec": 0.0,
                "smart_blur_dim_intensity": 2.0,
                "smart_blur_away_yaw_deg": 5.0,
            },
            mechanics=mechanics,
        )
        self.assertEqual(sanitized.language, "pl")
        self.assertEqual(sanitized.mouse_warp_min_distance_px, 40)
        self.assertAlmostEqual(sanitized.mouse_warp_cooldown_sec, 3.0, places=9)
        self.assertAlmostEqual(sanitized.smart_blur_delay_sec, 0.2, places=9)
        self.assertAlmostEqual(sanitized.smart_blur_dim_intensity, 0.95, places=9)
        self.assertAlmostEqual(sanitized.smart_blur_away_yaw_deg, 15.0, places=9)

        sanitized_hi = AppSettings.from_dict(
            {
                "language": "en",
                "mouse_warp_min_distance_px": 9999,
                "mouse_warp_cooldown_sec": 0.01,
                "smart_blur_delay_sec": 20.0,
                "smart_blur_dim_intensity": 0.01,
                "smart_blur_away_yaw_deg": 120.0,
            },
            mechanics=mechanics,
        )
        self.assertEqual(sanitized_hi.language, "en")
        self.assertEqual(sanitized_hi.mouse_warp_min_distance_px, 600)
        self.assertAlmostEqual(sanitized_hi.mouse_warp_cooldown_sec, 0.1, places=9)
        self.assertAlmostEqual(sanitized_hi.smart_blur_delay_sec, 5.0, places=9)
        self.assertAlmostEqual(sanitized_hi.smart_blur_dim_intensity, 0.1, places=9)
        self.assertAlmostEqual(sanitized_hi.smart_blur_away_yaw_deg, 65.0, places=9)

    def test_etap4c_active_profile_and_custom_profiles_roundtrip(self) -> None:
        from app.config.profiles import apply_game_profile, save_custom_profile

        mechanics = load_mechanics()
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "etap4c_settings.json"
            store = SettingsStore(path=settings_path, mechanics=mechanics)

            base = AppSettings(
                gaze_assisted_6dof=True,
                gaze_assist_strength=0.58,
                low_latency_mode=True,
            )
            base.axis_configs["yaw"] = AxisConfig(enabled=True, scale=1.60, invert=False)
            with_custom, custom_id = save_custom_profile(base, "Moj Kokpit")

            store.save(with_custom)
            loaded = store.load()

            self.assertEqual(loaded.active_profile_id, custom_id)
            self.assertIn(custom_id, loaded.custom_profiles)
            self.assertEqual(loaded.custom_profiles[custom_id]["name"], "Moj Kokpit")

            # Applying the reloaded custom profile restores saved parameters cleanly
            switched = apply_game_profile(loaded, "default")
            self.assertFalse(switched.gaze_assisted_6dof)
            reapplied = apply_game_profile(switched, custom_id)
            self.assertEqual(reapplied.active_profile_id, custom_id)
            self.assertTrue(reapplied.gaze_assisted_6dof)
            self.assertAlmostEqual(reapplied.gaze_assist_strength, 0.58, places=9)
            self.assertAlmostEqual(reapplied.axis_configs["yaw"].scale, 1.60, places=9)

    def test_etap4d_custom_curve_points_sanitization_roundtrip_and_custom_profiles(self) -> None:
        import math
        from app.config.profiles import apply_game_profile, save_custom_profile

        # Sanitization: sorts unsorted, drops negative & non-finite, dedupes near-x (<1e-3), caps at 12
        noisy_pts = [
            [20.0, 60.0],
            [-5.0, 10.0],
            [5.0, -2.0],
            [0.0, 0.0],
            [10.0, 30.0],
            [10.0004, 32.0],
            [math.nan, 1.0],
            [15.0, math.inf],
        ]
        cfg = AxisConfig.from_dict({"enabled": True, "scale": 1.0, "invert": False, "curve_points": noisy_pts})
        self.assertEqual(cfg.curve_points, [(0.0, 0.0), (10.0004, 32.0), (20.0, 60.0)])

        too_many = [[float(i * 2), float(i * 3)] for i in range(20)]
        cfg_cap = AxisConfig.from_dict({"curve_points": too_many})
        self.assertEqual(len(cfg_cap.curve_points), 12)

        # Round-trip in settings.json AND preserved inside custom_profiles
        mechanics = load_mechanics()
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "etap4d_settings.json"
            store = SettingsStore(path=settings_path, mechanics=mechanics)

            custom_curve = [(0.0, 0.0), (4.0, 2.0), (18.0, 50.0), (45.0, 90.0)]
            settings = AppSettings()
            settings.axis_configs["yaw"] = AxisConfig(
                enabled=True, scale=1.0, invert=False, curve_points=custom_curve
            )
            with_prof, custom_id = save_custom_profile(settings, "Custom Curve Rig")
            store.save(with_prof)

            loaded = store.load()
            self.assertEqual(loaded.axis_configs["yaw"].curve_points, custom_curve)

            # Switch to default (clears custom curve), then re-apply custom profile -> curve returns!
            reset_to_default = apply_game_profile(loaded, "default")
            self.assertEqual(reset_to_default.axis_configs["yaw"].curve_points, [])
            restored = apply_game_profile(reset_to_default, custom_id)
            self.assertEqual(restored.axis_configs["yaw"].curve_points, custom_curve)


if __name__ == "__main__":
    unittest.main()

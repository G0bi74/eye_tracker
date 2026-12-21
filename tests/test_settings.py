"""Unit tests for JSON settings persistence (app/config/settings_store.py)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.config.mechanics_loader import load_mechanics
from app.config.settings_store import AppSettings, SettingsStore, load_settings, save_settings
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


if __name__ == "__main__":
    unittest.main()

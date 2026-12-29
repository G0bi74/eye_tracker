"""Unit tests for SmartBlurController, MouseGazeWarper, i18n PL/EN, and build_exe."""

from __future__ import annotations

import unittest

from app.config.i18n import TRANSLATIONS, tr
from app.core.privacy import SmartBlurController
from app.system.mouse_warp import MouseGazeWarper
from scripts.build_exe import build_pyinstaller_command


class TestSmartBlurController(unittest.TestCase):
    def test_looking_at_screen_keeps_zero_opacity(self) -> None:
        ctrl = SmartBlurController(
            enabled=True,
            away_delay_sec=1.0,
            fade_in_sec=0.4,
            fade_out_sec=0.2,
            dim_intensity=0.65,
            away_yaw_deg=32.0,
        )
        for i in range(20):
            op = ctrl.update(i * 0.25, face_detected=True, yaw_deg=5.0, pitch_deg=-3.0)
            self.assertEqual(op, 0.0)
            self.assertFalse(ctrl.is_away)
            self.assertFalse(ctrl.is_active)

    def test_away_delay_smooth_fade_in_and_fade_out(self) -> None:
        ctrl = SmartBlurController(
            enabled=True,
            away_delay_sec=1.0,
            fade_in_sec=0.4,
            fade_out_sec=0.2,
            dim_intensity=0.65,
            away_yaw_deg=32.0,
        )
        # Looking at screen initially
        self.assertEqual(ctrl.update(0.0, face_detected=True, yaw_deg=0.0, pitch_deg=0.0), 0.0)

        # Look away (yaw = 40 deg > 32 deg): stays 0.0 throughout away_delay_sec (1.0s)
        self.assertEqual(ctrl.update(0.5, face_detected=True, yaw_deg=40.0, pitch_deg=0.0), 0.0)
        self.assertTrue(ctrl.is_away)
        self.assertEqual(ctrl.update(1.4, face_detected=True, yaw_deg=40.0, pitch_deg=0.0), 0.0)
        self.assertFalse(ctrl.is_active)

        # 0.2s past delay (half of fade_in_sec=0.4) -> half of dim_intensity
        mid_in = ctrl.update(1.7, face_detected=True, yaw_deg=40.0, pitch_deg=0.0)
        self.assertAlmostEqual(mid_in, 0.325, places=6)
        self.assertTrue(ctrl.is_active)

        # Reaches full dim_intensity
        full_in = ctrl.update(2.0, face_detected=True, yaw_deg=40.0, pitch_deg=0.0)
        self.assertAlmostEqual(full_in, 0.65, places=6)

        # User looks back: fades smoothly down over fade_out_sec=0.2
        mid_out = ctrl.update(2.1, face_detected=True, yaw_deg=2.0, pitch_deg=0.0)
        self.assertAlmostEqual(mid_out, 0.325, places=6)
        self.assertFalse(ctrl.is_away)

        done_out = ctrl.update(2.25, face_detected=True, yaw_deg=2.0, pitch_deg=0.0)
        self.assertEqual(done_out, 0.0)
        self.assertFalse(ctrl.is_active)

        # Lost face also triggers SmartBlur after delay
        self.assertEqual(ctrl.update(3.0, face_detected=False), 0.0)
        self.assertTrue(ctrl.is_away)
        self.assertGreater(ctrl.update(4.5, face_detected=False), 0.60)

    def test_disabled_immediately_zeroes_opacity_and_reset(self) -> None:
        ctrl = SmartBlurController(
            enabled=True, away_delay_sec=0.5, fade_in_sec=0.2, dim_intensity=0.70
        )
        ctrl.update(0.0, face_detected=False)
        ctrl.update(1.0, face_detected=False)
        self.assertAlmostEqual(ctrl.opacity, 0.70, places=6)

        ctrl.configure(enabled=False)
        self.assertEqual(ctrl.opacity, 0.0)
        self.assertFalse(ctrl.is_active)
        self.assertEqual(ctrl.update(2.0, face_detected=False), 0.0)

        ctrl.configure(enabled=True)
        ctrl.reset()
        self.assertEqual(ctrl.opacity, 0.0)
        self.assertFalse(ctrl.is_away)


class TestMouseGazeWarper(unittest.TestCase):
    def _make_warper(
        self,
        *,
        enabled: bool = True,
        move_threshold_px: float = 12.0,
        min_warp_distance_px: float = 180.0,
        cooldown_sec: float = 0.6,
        initial_pos: tuple[int, int] = (100, 100),
    ) -> tuple[MouseGazeWarper, list[int], list[tuple[int, int]]]:
        cursor = [initial_pos[0], initial_pos[1]]
        warps: list[tuple[int, int]] = []

        def _get() -> tuple[int, int]:
            return (cursor[0], cursor[1])

        def _set(x: int, y: int) -> bool:
            cursor[0], cursor[1] = x, y
            warps.append((x, y))
            return True

        warper = MouseGazeWarper(
            enabled=enabled,
            move_threshold_px=move_threshold_px,
            min_warp_distance_px=min_warp_distance_px,
            cooldown_sec=cooldown_sec,
            get_cursor_pos=_get,
            set_cursor_pos=_set,
        )
        return warper, cursor, warps

    def test_no_warp_without_movement_or_when_gaze_is_close(self) -> None:
        warper, cursor, warps = self._make_warper()
        # First tick seeds previous cursor position
        self.assertFalse(warper.update(0.0, (900, 500), face_detected=True))

        # No movement -> no warp
        self.assertFalse(warper.update(1.0, (900, 500), face_detected=True))
        # Sub-threshold movement (5 px < 12 px) -> no warp
        cursor[0], cursor[1] = 104, 103
        self.assertFalse(warper.update(1.5, (900, 500), face_detected=True))

        # Intentional movement (30 px >= 12 px), but gaze too close (73 px < 180 px) -> no warp
        cursor[0], cursor[1] = 134, 103
        self.assertFalse(warper.update(2.0, (200, 130), face_detected=True))
        self.assertEqual(warps, [])
        self.assertEqual(warper.warp_count, 0)

    def test_intentional_move_warps_respects_cooldown_and_no_self_retrigger(self) -> None:
        warper, cursor, warps = self._make_warper(cooldown_sec=0.6)
        self.assertFalse(warper.update(0.0, (900, 500), face_detected=True))

        # Intentional mouse move -> warps to gaze location (900, 500)
        cursor[0], cursor[1] = 125, 100
        self.assertTrue(warper.update(1.0, (900, 500), face_detected=True))
        self.assertEqual(warps, [(900, 500)])
        self.assertEqual(cursor, [900, 500])
        self.assertEqual(warper.warp_count, 1)

        # Next tick without new user move: own jump must NOT retrigger warp even if gaze moved away
        self.assertFalse(warper.update(2.0, (200, 200), face_detected=True))
        self.assertEqual(warper.warp_count, 1)

        # Another intentional move within cooldown (0.3s < 0.6s after a fresh warp) is suppressed
        cursor[0], cursor[1] = 925, 500
        self.assertTrue(warper.update(2.5, (200, 200), face_detected=True))
        self.assertEqual(warper.warp_count, 2)

        cursor[0], cursor[1] = 230, 200
        self.assertFalse(warper.update(2.8, (900, 500), face_detected=True))
        self.assertEqual(warper.warp_count, 2)

        # Once cooldown elapses (3.2 - 2.5 = 0.7s >= 0.6s), intentional move warps again
        cursor[0], cursor[1] = 260, 200
        self.assertTrue(warper.update(3.2, (900, 500), face_detected=True))
        self.assertEqual(warper.warp_count, 3)
        self.assertEqual(cursor, [900, 500])

    def test_blink_lost_face_and_disabled_suppress_warp(self) -> None:
        warper, cursor, warps = self._make_warper()
        warper.update(0.0, (900, 500), face_detected=True)

        # Blinking suppresses warp
        cursor[0] = 140
        self.assertFalse(warper.update(1.0, (900, 500), face_detected=True, is_blinking=True))

        # Lost face suppresses warp
        cursor[0] = 180
        self.assertFalse(warper.update(2.0, (900, 500), face_detected=False, is_blinking=False))

        # Disabled suppresses warp
        warper.configure(enabled=False)
        cursor[0] = 220
        self.assertFalse(warper.update(3.0, (900, 500), face_detected=True, is_blinking=False))
        self.assertEqual(warps, [])


class TestI18nAndBuildScript(unittest.TestCase):
    def test_i18n_pl_en_symmetry_formatting_and_fallbacks(self) -> None:
        pl_keys = set(TRANSLATIONS["pl"].keys())
        en_keys = set(TRANSLATIONS["en"].keys())
        self.assertEqual(pl_keys, en_keys)
        self.assertGreaterEqual(len(pl_keys), 30)

        for lang in ("pl", "en"):
            for k, val in TRANSLATIONS[lang].items():
                self.assertIsInstance(val, str)
                self.assertTrue(len(val.strip()) > 0, f"Empty translation for {lang}.{k}")

        self.assertEqual(tr("btn_recenter", "pl", key="F12"), "Wyśrodkuj (F12)")
        en_recenter = tr("btn_recenter", "en", key="F12")
        self.assertIn("F12", en_recenter)
        self.assertNotEqual(en_recenter, "Wyśrodkuj (F12)")

        # Unknown language falls back to Polish; unknown key falls back to key name
        self.assertEqual(tr("subtab_camera", "de"), TRANSLATIONS["pl"]["subtab_camera"])
        self.assertEqual(tr("nonexistent_i18n_key", "en"), "nonexistent_i18n_key")

    def test_build_pyinstaller_command_onedir_and_onefile(self) -> None:
        cmd_dir = build_pyinstaller_command(onefile=False, include_model=True)
        self.assertIn("PyInstaller", cmd_dir)
        self.assertIn("--onedir", cmd_dir)
        self.assertIn("--windowed", cmd_dir)
        self.assertTrue(cmd_dir[-1].endswith("main.py"))
        self.assertTrue(any("mechanics.json" in part for part in cmd_dir))

        cmd_one = build_pyinstaller_command(onefile=True, include_model=False)
        self.assertIn("--onefile", cmd_one)
        self.assertNotIn("--onedir", cmd_one)
        self.assertTrue(cmd_one[-1].endswith("main.py"))
        self.assertTrue(any("mechanics.json" in part for part in cmd_one))
        self.assertFalse(any("face_landmarker.task" in part for part in cmd_one))


if __name__ == "__main__":
    unittest.main()

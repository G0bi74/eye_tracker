"""Unit tests for global hotkey parser and headless GlobalHotkeyManager."""

from __future__ import annotations

import unittest

from app.system.global_hotkeys import (
    MOD_ALT,
    MOD_CONTROL,
    MOD_NOREPEAT,
    MOD_SHIFT,
    GlobalHotkeyManager,
    parse_hotkey_string,
)


class TestGlobalHotkeys(unittest.TestCase):
    def test_parse_hotkey_string_valid_sequences(self) -> None:
        self.assertEqual(parse_hotkey_string("F10"), (MOD_NOREPEAT, 0x79))
        self.assertEqual(parse_hotkey_string("F11"), (MOD_NOREPEAT, 0x7A))
        self.assertEqual(parse_hotkey_string("F12"), (MOD_NOREPEAT, 0x7B))
        self.assertEqual(
            parse_hotkey_string("Shift+F12"),
            (MOD_SHIFT | MOD_NOREPEAT, 0x7B),
        )
        self.assertEqual(
            parse_hotkey_string("Ctrl+Alt+R"),
            (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("R")),
        )
        self.assertEqual(
            parse_hotkey_string("Alt+P"),
            (MOD_ALT | MOD_NOREPEAT, ord("P")),
        )
        self.assertEqual(
            parse_hotkey_string("Ctrl+Shift+Space"),
            (MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT, 0x20),
        )
        # Case-insensitivity & extra whitespace
        self.assertEqual(
            parse_hotkey_string("  ctrl + alt + r  "),
            (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("R")),
        )
        # Named keys & numpad
        self.assertEqual(parse_hotkey_string("Home"), (MOD_NOREPEAT, 0x24))
        self.assertEqual(parse_hotkey_string("End"), (MOD_NOREPEAT, 0x23))
        self.assertEqual(parse_hotkey_string("Pause"), (MOD_NOREPEAT, 0x13))
        self.assertEqual(parse_hotkey_string("Num5"), (MOD_NOREPEAT, 0x65))

        # Full F1..F24 range
        for n in range(1, 25):
            with self.subTest(fn=f"F{n}"):
                self.assertEqual(
                    parse_hotkey_string(f"F{n}"),
                    (MOD_NOREPEAT, 0x70 + (n - 1)),
                )

    def test_parse_hotkey_string_invalid_raises_value_error(self) -> None:
        invalid_cases = [
            "",
            "   ",
            "Ctrl+",
            "+F12",
            "Ctrl+Shift",
            "F0",
            "F25",
            "A+B",
            "Ctrl+NotAValidKey",
            "Shift++F12",
        ]
        for bad in invalid_cases:
            with self.subTest(seq=bad):
                with self.assertRaises(ValueError):
                    parse_hotkey_string(bad)

    def test_manager_headless_disabled_mode_no_os_calls(self) -> None:
        mgr = GlobalHotkeyManager(enabled=False)
        self.assertFalse(mgr.enabled)

        ok, msg = mgr.register_hotkey("recenter_6dof", "F12")
        self.assertFalse(ok)
        self.assertTrue(len(msg) > 0)
        self.assertFalse(mgr.is_registered_globally("recenter_6dof"))

        statuses = mgr.set_hotkeys(
            {
                "recenter_6dof": "F12",
                "recenter_gaze": "Shift+F12",
                "toggle_pause": "F11",
                "bad_action": "InvalidKeyName",
            }
        )
        self.assertEqual(len(statuses), 4)
        self.assertFalse(statuses["recenter_6dof"][0])
        self.assertFalse(statuses["recenter_gaze"][0])
        self.assertFalse(statuses["bad_action"][0])
        self.assertIn("Nieprawidłowy", statuses["bad_action"][1])

        snap = mgr.get_status()
        self.assertEqual(set(snap.keys()), set(statuses.keys()))

        # Unregister is safe and idempotent in headless mode
        mgr.unregister_all()
        mgr.unregister_all()
        self.assertEqual(mgr.get_status(), {})


if __name__ == "__main__":
    unittest.main()

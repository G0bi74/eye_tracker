"""OS integration utilities (Windows global hotkeys)."""

from app.system.global_hotkeys import (
    MOD_ALT,
    MOD_CONTROL,
    MOD_NOREPEAT,
    MOD_SHIFT,
    MOD_WIN,
    WM_HOTKEY,
    GlobalHotkeyManager,
    parse_hotkey_string,
)

__all__ = [
    "GlobalHotkeyManager",
    "MOD_ALT",
    "MOD_CONTROL",
    "MOD_NOREPEAT",
    "MOD_SHIFT",
    "MOD_WIN",
    "WM_HOTKEY",
    "parse_hotkey_string",
]

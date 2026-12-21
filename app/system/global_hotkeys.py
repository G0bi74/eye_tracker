"""OS-wide global hotkeys via Win32 ``RegisterHotKey`` / ``WM_HOTKEY`` and PySide6 native event filter."""

from __future__ import annotations

import ctypes
import sys
from typing import Mapping, Optional

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication, QObject, Signal

if sys.platform == "win32":
    from ctypes import wintypes
else:
    wintypes = None  # type: ignore[assignment]

# Win32 hotkey modifier & message constants
MOD_ALT: int = 0x0001
MOD_CONTROL: int = 0x0002
MOD_SHIFT: int = 0x0004
MOD_WIN: int = 0x0008
MOD_NOREPEAT: int = 0x4000
WM_HOTKEY: int = 0x0312

_MODIFIER_ALIASES: dict[str, int] = {
    "alt": MOD_ALT,
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "shift": MOD_SHIFT,
    "win": MOD_WIN,
    "meta": MOD_WIN,
    "super": MOD_WIN,
}

_NAMED_VK_CODES: dict[str, int] = {
    "backspace": 0x08,
    "tab": 0x09,
    "return": 0x0D,
    "enter": 0x0D,
    "pause": 0x13,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "pageup": 0x21,
    "pgup": 0x21,
    "pagedown": 0x22,
    "pgdown": 0x22,
    "pgdn": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "insert": 0x2D,
    "ins": 0x2D,
    "delete": 0x2E,
    "del": 0x2E,
}


def parse_hotkey_string(seq: str) -> tuple[int, int]:
    """Parse a human-readable hotkey string into Win32 ``(modifiers | MOD_NOREPEAT, vk_code)``.

    Examples: ``"F12"``, ``"Shift+F12"``, ``"Ctrl+Alt+R"``, ``"Alt+P"``, ``"Ctrl+Shift+Space"``.
    Raises ``ValueError`` for empty, malformed, modifier-only, or unsupported sequences.
    """
    if not isinstance(seq, str):
        raise ValueError("Hotkey sequence must be a string")
    cleaned = seq.strip()
    if not cleaned:
        raise ValueError("Hotkey sequence must not be empty")

    tokens = [part.strip() for part in cleaned.split("+")]
    if any(not tok for tok in tokens):
        raise ValueError(f"Malformed hotkey sequence: {seq!r}")

    modifiers = 0
    vk_code: Optional[int] = None

    for tok in tokens:
        low = tok.lower()
        if low in _MODIFIER_ALIASES:
            modifiers |= _MODIFIER_ALIASES[low]
            continue

        if vk_code is not None:
            raise ValueError(f"Multiple primary keys in hotkey sequence: {seq!r}")

        # Function keys F1..F24 (VK_F1 = 0x70 .. VK_F24 = 0x87)
        if low.startswith("f") and low[1:].isdigit():
            f_num = int(low[1:])
            if 1 <= f_num <= 24:
                vk_code = 0x70 + (f_num - 1)
                continue
            raise ValueError(f"Unsupported function key in hotkey sequence: {tok!r}")

        # Single ASCII letter A..Z or digit 0..9
        if len(tok) == 1:
            ch = tok.upper()
            if "A" <= ch <= "Z" or "0" <= ch <= "9":
                vk_code = ord(ch)
                continue

        # Numpad digits Num0..Num9
        if low.startswith("num") and len(low) == 4 and low[3].isdigit():
            vk_code = 0x60 + int(low[3])
            continue

        # Named keys (Space, Home, End, Insert, Delete, PageUp, PageDown, Pause, etc.)
        if low in _NAMED_VK_CODES:
            vk_code = _NAMED_VK_CODES[low]
            continue

        raise ValueError(f"Unsupported key token in hotkey sequence: {tok!r}")

    if vk_code is None:
        raise ValueError(f"Hotkey sequence missing primary key: {seq!r}")

    return (modifiers | MOD_NOREPEAT, vk_code)


class _WinHotkeyEventFilter(QAbstractNativeEventFilter):
    """Qt6 native event filter catching Win32 ``WM_HOTKEY`` messages."""

    def __init__(self, manager: GlobalHotkeyManager) -> None:
        super().__init__()
        self._manager = manager

    def nativeEventFilter(self, eventType, message):  # type: ignore[override]
        if sys.platform != "win32" or wintypes is None:
            return (False, 0)
        try:
            if bytes(eventType) != b"windows_generic_MSG":
                return (False, 0)
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY:
                hotkey_id = int(msg.wParam)
                if self._manager._dispatch_hotkey_id(hotkey_id):
                    return (True, 0)
        except Exception:
            return (False, 0)
        return (False, 0)


class GlobalHotkeyManager(QObject):
    """Manages Windows OS-wide hotkeys that fire even when games are focused fullscreen."""

    hotkey_triggered = Signal(str)  # action_id

    _BASE_HOTKEY_ID: int = 0x4200

    def __init__(self, enabled: bool = True, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._enabled: bool = bool(enabled)
        self._next_id: int = self._BASE_HOTKEY_ID
        self._action_to_id: dict[str, int] = {}
        self._id_to_action: dict[int, str] = {}
        self._action_to_seq: dict[str, str] = {}
        self._status: dict[str, tuple[bool, str]] = {}
        self._event_filter: Optional[_WinHotkeyEventFilter] = None
        self._filter_installed: bool = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    def _install_event_filter(self) -> None:
        if self._filter_installed or not self._enabled or sys.platform != "win32":
            return
        app = QCoreApplication.instance()
        if app is None:
            return
        if self._event_filter is None:
            self._event_filter = _WinHotkeyEventFilter(self)
        app.installNativeEventFilter(self._event_filter)
        self._filter_installed = True

    def _remove_event_filter(self) -> None:
        if not self._filter_installed:
            return
        app = QCoreApplication.instance()
        if app is not None and self._event_filter is not None:
            try:
                app.removeNativeEventFilter(self._event_filter)
            except Exception:
                pass
        self._filter_installed = False

    def _dispatch_hotkey_id(self, hotkey_id: int) -> bool:
        action_id = self._id_to_action.get(hotkey_id)
        if action_id is None:
            return False
        self.hotkey_triggered.emit(action_id)
        return True

    def _unregister_single(self, action_id: str) -> None:
        hk_id = self._action_to_id.pop(action_id, None)
        if hk_id is None:
            return
        self._id_to_action.pop(hk_id, None)
        self._action_to_seq.pop(action_id, None)
        if sys.platform == "win32":
            try:
                ctypes.windll.user32.UnregisterHotKey(None, hk_id)
            except Exception:
                pass

    def register_hotkey(self, action_id: str, key_seq: str) -> tuple[bool, str]:
        """Register one global hotkey for ``action_id`` and return ``(ok, status_message)``."""
        self._unregister_single(action_id)

        try:
            mods, vk = parse_hotkey_string(key_seq)
        except ValueError as exc:
            status = (False, f"Nieprawidłowy skrót ({exc})")
            self._status[action_id] = status
            return status

        if not self._enabled:
            status = (False, "Wyłączony (tryb headless)")
            self._status[action_id] = status
            return status

        if sys.platform != "win32":
            status = (False, "Lokalny (tylko Windows)")
            self._status[action_id] = status
            return status

        # Detect duplicate combination already registered by another action
        for other_action, other_seq in self._action_to_seq.items():
            if other_action != action_id:
                try:
                    if parse_hotkey_string(other_seq) == (mods, vk):
                        status = (False, "Lokalny (konflikt skrótu)")
                        self._status[action_id] = status
                        return status
                except ValueError:
                    pass

        self._install_event_filter()
        hk_id = self._next_id
        self._next_id += 1

        try:
            registered = bool(ctypes.windll.user32.RegisterHotKey(None, hk_id, mods, vk))
        except Exception as exc:
            status = (False, f"Lokalny (błąd OS: {exc})")
            self._status[action_id] = status
            return status

        if registered:
            self._action_to_id[action_id] = hk_id
            self._id_to_action[hk_id] = action_id
            self._action_to_seq[action_id] = key_seq.strip()
            status = (True, "Globalny — działa w grach")
        else:
            status = (False, "Lokalny (zajęty)")

        self._status[action_id] = status
        return status

    def set_hotkeys(self, mapping: Mapping[str, str]) -> dict[str, tuple[bool, str]]:
        """Replace all registered global hotkeys with ``mapping`` and return per-action statuses."""
        self.unregister_all()
        results: dict[str, tuple[bool, str]] = {}
        for action_id, key_seq in mapping.items():
            results[action_id] = self.register_hotkey(action_id, key_seq)
        return results

    def unregister_all(self) -> None:
        """Unregister all OS hotkeys and remove the native event filter cleanly."""
        for action_id in list(self._action_to_id.keys()):
            self._unregister_single(action_id)
        self._action_to_id.clear()
        self._id_to_action.clear()
        self._action_to_seq.clear()
        self._status.clear()
        self._remove_event_filter()

    def get_status(self) -> dict[str, tuple[bool, str]]:
        """Return copy of ``{action_id: (is_global_ok, status_text)}``."""
        return dict(self._status)

    def is_registered_globally(self, action_id: str) -> bool:
        """Return ``True`` if ``action_id`` is actively registered as an OS global hotkey."""
        return action_id in self._action_to_id

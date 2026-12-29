"""Mouse Gaze Warp: jumps the OS cursor to gaze location upon intentional mouse movement."""

from __future__ import annotations

import ctypes
import math
import sys
from typing import Callable, Optional

if sys.platform == "win32":
    from ctypes import wintypes
else:
    wintypes = None  # type: ignore[assignment]

GetCursorFn = Callable[[], Optional[tuple[int, int]]]
SetCursorFn = Callable[[int, int], bool]


def _win32_get_cursor_pos() -> Optional[tuple[int, int]]:
    if sys.platform != "win32" or wintypes is None:
        return None
    try:
        pt = wintypes.POINT()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
    except Exception:
        return None
    return None


def _win32_set_cursor_pos(x: int, y: int) -> bool:
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.user32.SetCursorPos(int(x), int(y)))
    except Exception:
        return False


class MouseGazeWarper:
    """Warps the mouse cursor to ``gaze_screen_px`` when the user moves the mouse intentionally.

    Guards against accidental jumps via:
    - intentional mouse-move threshold (``move_threshold_px``),
    - minimum gaze-to-cursor distance (``min_warp_distance_px``),
    - anti-spam cooldown (``cooldown_sec``),
    - blink & lost-face suppression,
    - self-warp tracking so our own ``SetCursorPos`` jump never retriggers a second warp.
    """

    def __init__(
        self,
        enabled: bool = False,
        move_threshold_px: float = 12.0,
        min_warp_distance_px: float = 180.0,
        cooldown_sec: float = 0.6,
        get_cursor_pos: Optional[GetCursorFn] = None,
        set_cursor_pos: Optional[SetCursorFn] = None,
    ) -> None:
        self._enabled: bool = bool(enabled)
        self._move_threshold_px: float = max(1.0, float(move_threshold_px))
        self._min_warp_distance_px: float = max(10.0, float(min_warp_distance_px))
        self._cooldown_sec: float = max(0.05, float(cooldown_sec))
        self._get_cursor_pos: GetCursorFn = (
            get_cursor_pos if get_cursor_pos is not None else _win32_get_cursor_pos
        )
        self._set_cursor_pos: SetCursorFn = (
            set_cursor_pos if set_cursor_pos is not None else _win32_set_cursor_pos
        )

        self._prev_cursor: Optional[tuple[int, int]] = None
        self._last_warp_t: float = -1e9
        self._warp_count: int = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def warp_count(self) -> int:
        return self._warp_count

    def reset(self) -> None:
        """Reset tracked cursor history and cooldown timer."""
        self._prev_cursor = None
        self._last_warp_t = -1e9

    def configure(
        self,
        *,
        enabled: Optional[bool] = None,
        move_threshold_px: Optional[float] = None,
        min_warp_distance_px: Optional[float] = None,
        cooldown_sec: Optional[float] = None,
    ) -> None:
        """Update Mouse Gaze Warp settings at runtime."""
        if enabled is not None:
            new_enabled = bool(enabled)
            if new_enabled != self._enabled:
                self._prev_cursor = None
            self._enabled = new_enabled
        if move_threshold_px is not None:
            self._move_threshold_px = max(1.0, float(move_threshold_px))
        if min_warp_distance_px is not None:
            self._min_warp_distance_px = max(10.0, float(min_warp_distance_px))
        if cooldown_sec is not None:
            self._cooldown_sec = max(0.05, float(cooldown_sec))

    def warp_now(
        self,
        t: float,
        gaze_screen_px: tuple[int, int],
        face_detected: bool,
    ) -> bool:
        """Immediately jump cursor to ``gaze_screen_px`` if a face is currently detected."""
        if not face_detected:
            return False
        gx = int(round(float(gaze_screen_px[0])))
        gy = int(round(float(gaze_screen_px[1])))
        if self._set_cursor_pos(gx, gy):
            self._prev_cursor = (gx, gy)
            self._last_warp_t = float(t)
            self._warp_count += 1
            return True
        return False

    def update(
        self,
        t: float,
        gaze_screen_px: tuple[int, int],
        face_detected: bool,
        is_blinking: bool = False,
    ) -> bool:
        """Evaluate cursor movement and warp to ``gaze_screen_px`` if all guards pass."""
        cur_raw = self._get_cursor_pos()
        if cur_raw is None:
            return False
        cur = (int(cur_raw[0]), int(cur_raw[1]))

        if self._prev_cursor is None:
            self._prev_cursor = cur
            return False

        if (not self._enabled) or (not face_detected) or bool(is_blinking):
            self._prev_cursor = cur
            return False

        move_dist = math.hypot(cur[0] - self._prev_cursor[0], cur[1] - self._prev_cursor[1])
        self._prev_cursor = cur

        if move_dist < self._move_threshold_px:
            return False

        t_now = float(t)
        if not math.isfinite(t_now) or (t_now - self._last_warp_t) < self._cooldown_sec:
            return False

        gx = int(round(float(gaze_screen_px[0])))
        gy = int(round(float(gaze_screen_px[1])))
        gaze_dist = math.hypot(gx - cur[0], gy - cur[1])
        if gaze_dist < self._min_warp_distance_px:
            return False

        if self._set_cursor_pos(gx, gy):
            # Record our own warp destination so next tick does not treat it as user movement
            self._prev_cursor = (gx, gy)
            self._last_warp_t = t_now
            self._warp_count += 1
            return True

        return False

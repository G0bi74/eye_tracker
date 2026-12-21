"""FreeTrack 2.0 / TrackIR shared memory (``FT_SharedMem``) 6DoF output broadcaster."""

from __future__ import annotations

import math
import mmap
import os
import struct
from typing import Optional

from app.core.models import Pose6DoF

# Standard FreeTrack 2.0 FTData binary structure (92 bytes, little-endian):
#   uint32 DataID
#   int32  CamWidth, CamHeight
#   float32 Yaw, Pitch, Roll (radians), X, Y, Z (millimeters)
#   float32 RawYaw, RawPitch, RawRoll (radians), RawX, RawY, RawZ (millimeters)
#   float32 X1, Y1, X2, Y2, X3, Y3, X4, Y4 (point coords, 0.0 in 6DoF mode)
FT_DATA_FORMAT: str = "<I2i6f6f8f"
FT_DATA_STRUCT: struct.Struct = struct.Struct(FT_DATA_FORMAT)
FT_DATA_SIZE: int = FT_DATA_STRUCT.size  # 92 bytes
FT_SHM_SIZE: int = 128  # Padded >= 108 B shared memory block
DEFAULT_FT_TAGNAME: str = "FT_SharedMem"

_ZERO_PADDING: bytes = b"\x00" * (FT_SHM_SIZE - FT_DATA_SIZE)
_ZERO_POSE: Pose6DoF = Pose6DoF()


def pack_freetrack_pose(
    pose: Pose6DoF,
    data_id: int,
    cam_width: int = 1280,
    cam_height: int = 720,
    raw_pose: Optional[Pose6DoF] = None,
) -> bytes:
    """Pack a ``Pose6DoF`` into the 92-byte FreeTrack 2.0 ``FTData`` binary struct.

    Unit conversions:
    - ``yaw``, ``pitch``, ``roll``: degrees -> **radians**
    - ``x``, ``y``, ``z``: centimeters -> **millimeters** (``* 10.0``)
    """
    src_raw = raw_pose if raw_pose is not None else pose
    safe_id = int(data_id) & 0xFFFFFFFF
    w = max(1, int(cam_width))
    h = max(1, int(cam_height))

    return FT_DATA_STRUCT.pack(
        safe_id,
        w,
        h,
        math.radians(float(pose.yaw)),
        math.radians(float(pose.pitch)),
        math.radians(float(pose.roll)),
        float(pose.x) * 10.0,
        float(pose.y) * 10.0,
        float(pose.z) * 10.0,
        math.radians(float(src_raw.yaw)),
        math.radians(float(src_raw.pitch)),
        math.radians(float(src_raw.roll)),
        float(src_raw.x) * 10.0,
        float(src_raw.y) * 10.0,
        float(src_raw.z) * 10.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )


class FreeTrackBroadcaster:
    """Publishes 6DoF head pose to FreeTrack 2.0 / TrackIR shared memory on Windows."""

    def __init__(
        self,
        enabled: bool = False,
        tagname: str = DEFAULT_FT_TAGNAME,
        cam_width: int = 1280,
        cam_height: int = 720,
    ) -> None:
        self.tagname: str = str(tagname).strip() or DEFAULT_FT_TAGNAME
        self.cam_width: int = max(1, int(cam_width))
        self.cam_height: int = max(1, int(cam_height))
        self.enabled: bool = bool(enabled)
        self.last_error: Optional[str] = None

        self._shm: Optional[mmap.mmap] = None
        self._data_id: int = 0
        self._packets_sent: int = 0
        self._closed: bool = False

        if self.enabled:
            self._ensure_shm()

    @property
    def packets_sent(self) -> int:
        """Total number of frames successfully written to shared memory."""
        return self._packets_sent

    @property
    def data_id(self) -> int:
        """Latest monotonic uint32 ``DataID`` written to shared memory."""
        return self._data_id

    @property
    def is_active(self) -> bool:
        """Whether FreeTrack shared memory is enabled, open, and ready to write."""
        return bool(self.enabled and not self._closed and self._shm is not None)

    def _ensure_shm(self) -> bool:
        if self._closed:
            return False
        if self._shm is not None:
            return True
        if os.name != "nt":
            self.last_error = "FreeTrack shared memory requires Windows (os.name == 'nt')"
            return False
        try:
            shm = mmap.mmap(-1, FT_SHM_SIZE, tagname=self.tagname)
            shm.seek(0)
            shm.write(b"\x00" * FT_SHM_SIZE)
            self._shm = shm
            self.last_error = None
            return True
        except OSError as exc:
            self.last_error = str(exc)
            self._shm = None
            return False

    def _close_shm(self) -> None:
        if self._shm is not None:
            try:
                self._shm.close()
            except OSError:
                pass
            self._shm = None

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable FreeTrack shared memory output at runtime."""
        if self._closed:
            self.enabled = False
            return
        self.enabled = bool(enabled)
        if self.enabled:
            self._ensure_shm()
        else:
            self._close_shm()

    def update_camera_resolution(self, width: int, height: int) -> None:
        """Update reported camera width and height stored in ``FTData``."""
        if int(width) > 0:
            self.cam_width = int(width)
        if int(height) > 0:
            self.cam_height = int(height)

    def send_pose(
        self,
        pose: Pose6DoF,
        lost_face_mode: str = "hold",
        raw_pose: Optional[Pose6DoF] = None,
    ) -> bool:
        """Write a 6DoF frame into ``FT_SharedMem``.

        Lost-face behavior when ``pose.face_detected`` is ``False``:
        - ``"hold"`` (default): do NOT overwrite shared memory with zeros; returns ``False``.
        - ``"center"``: increment ``DataID`` and write a centered zero pose; returns ``True``.
        """
        if not self.enabled or self._closed:
            return False
        if not self._ensure_shm() or self._shm is None:
            return False

        if pose.face_detected:
            self._data_id = (self._data_id + 1) & 0xFFFFFFFF
            payload = pack_freetrack_pose(
                pose,
                self._data_id,
                cam_width=self.cam_width,
                cam_height=self.cam_height,
                raw_pose=raw_pose,
            )
        else:
            mode = (lost_face_mode or "hold").strip().lower()
            if mode == "center":
                self._data_id = (self._data_id + 1) & 0xFFFFFFFF
                payload = pack_freetrack_pose(
                    _ZERO_POSE,
                    self._data_id,
                    cam_width=self.cam_width,
                    cam_height=self.cam_height,
                    raw_pose=_ZERO_POSE,
                )
            else:
                return False

        try:
            self._shm.seek(0)
            self._shm.write(payload)
            if _ZERO_PADDING:
                self._shm.write(_ZERO_PADDING)
            self._packets_sent += 1
            self.last_error = None
            return True
        except (OSError, ValueError) as exc:
            self.last_error = str(exc)
            return False

    def close(self) -> None:
        """Close the shared memory handle cleanly (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self.enabled = False
        self._close_shm()

    def __enter__(self) -> FreeTrackBroadcaster:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

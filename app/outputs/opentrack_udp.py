"""OpenTrack UDP 48-byte 6DoF telemetry broadcaster (default ``127.0.0.1:4242``)."""

from __future__ import annotations

import socket
import struct
from typing import Optional

from app.core.models import Pose6DoF

PACKET_FORMAT: str = "<6d"
PACKET_SIZE: int = struct.calcsize(PACKET_FORMAT)  # 48 bytes
_ZERO_PACKET: bytes = struct.pack(PACKET_FORMAT, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def pack_pose(pose: Pose6DoF) -> bytes:
    """Pack ``[x, y, z, yaw, pitch, roll]`` into OpenTrack's 48-byte ``<6d`` payload."""
    return struct.pack(
        PACKET_FORMAT,
        float(pose.x),
        float(pose.y),
        float(pose.z),
        float(pose.yaw),
        float(pose.pitch),
        float(pose.roll),
    )


class OpenTrackBroadcaster:
    """Sends 6DoF head pose packets over UDP using the OpenTrack binary protocol."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 4242,
        enabled: bool = True,
    ) -> None:
        self.host: str = str(host).strip() or "127.0.0.1"
        self.port: int = max(1, min(65535, int(port)))
        self.enabled: bool = bool(enabled)
        self.sock: Optional[socket.socket] = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.packet_count: int = 0
        self.last_error: Optional[str] = None
        self._closed: bool = False

    def update_endpoint(self, host: str, port: int) -> None:
        """Update target UDP host and port at runtime."""
        cleaned_host = str(host).strip()
        if not cleaned_host:
            raise ValueError("UDP host must not be empty")
        port_int = int(port)
        if not (1 <= port_int <= 65535):
            raise ValueError(f"UDP port must be in 1..65535, got {port_int}")
        self.host = cleaned_host
        self.port = port_int

    def send_pose(self, pose: Pose6DoF, lost_face_mode: str = "hold") -> bool:
        """Send a 48-byte ``<6d`` UDP packet for ``pose``.

        Lost-face behavior when ``pose.face_detected`` is ``False``:
        - ``"hold"`` (default): do NOT send zeros (skip transmitting so OpenTrack
          holds the last valid 6DoF pose). Returns ``False``.
        - ``"center"``: transmit an explicit zeroed pose ``(0, 0, 0, 0, 0, 0)``.
          Returns ``True`` if sent.
        """
        if not self.enabled or self._closed or self.sock is None:
            return False

        if pose.face_detected:
            payload = pack_pose(pose)
        else:
            mode = (lost_face_mode or "hold").strip().lower()
            if mode == "center":
                payload = _ZERO_PACKET
            else:
                # Hold mode: do not transmit zeros when face tracking is lost
                return False

        try:
            self.sock.sendto(payload, (self.host, self.port))
            self.packet_count += 1
            self.last_error = None
            return True
        except OSError as exc:
            self.last_error = str(exc)
            return False

    def close(self) -> None:
        """Close the underlying UDP socket cleanly (idempotent)."""
        if self._closed:
            return
        self._closed = True
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def __enter__(self) -> OpenTrackBroadcaster:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

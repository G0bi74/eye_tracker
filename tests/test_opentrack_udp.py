"""Unit tests for OpenTrackBroadcaster UDP 48-byte <6d loopback protocol."""

from __future__ import annotations

import socket
import struct
import unittest

from app.core.models import Pose6DoF
from app.outputs.opentrack_udp import PACKET_FORMAT, PACKET_SIZE, OpenTrackBroadcaster


def _bind_ephemeral_udp() -> tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(0.25)
    port = int(sock.getsockname()[1])
    return sock, port


class TestOpenTrackBroadcaster(unittest.TestCase):
    def test_send_pose_exact_48_byte_payload(self) -> None:
        recv_sock, port = _bind_ephemeral_udp()
        self.addCleanup(recv_sock.close)

        pose = Pose6DoF(
            x=1.5,
            y=-2.25,
            z=50.75,
            yaw=15.5,
            pitch=-8.125,
            roll=3.625,
            gaze_x=9.0,
            gaze_y=-4.0,
            face_detected=True,
        )

        with OpenTrackBroadcaster(host="127.0.0.1", port=port, enabled=True) as broadcaster:
            sent = broadcaster.send_pose(pose, lost_face_mode="hold")
            self.assertTrue(sent)
            self.assertEqual(broadcaster.packet_count, 1)

            data, _addr = recv_sock.recvfrom(1024)
            self.assertEqual(len(data), 48)
            self.assertEqual(len(data), PACKET_SIZE)
            unpacked = struct.unpack(PACKET_FORMAT, data)
            self.assertEqual(unpacked, (1.5, -2.25, 50.75, 15.5, -8.125, 3.625))

    def test_lost_face_hold_does_not_transmit_zeros(self) -> None:
        recv_sock, port = _bind_ephemeral_udp()
        self.addCleanup(recv_sock.close)

        lost_pose = Pose6DoF(
            x=10.0,
            y=5.0,
            z=40.0,
            yaw=20.0,
            pitch=-10.0,
            roll=5.0,
            face_detected=False,
        )

        with OpenTrackBroadcaster(host="127.0.0.1", port=port, enabled=True) as broadcaster:
            sent = broadcaster.send_pose(lost_pose, lost_face_mode="hold")
            self.assertFalse(sent)
            self.assertEqual(broadcaster.packet_count, 0)

            with self.assertRaises(socket.timeout):
                recv_sock.recvfrom(1024)

    def test_lost_face_center_transmits_zero_payload(self) -> None:
        recv_sock, port = _bind_ephemeral_udp()
        self.addCleanup(recv_sock.close)

        lost_pose = Pose6DoF(
            x=10.0,
            y=5.0,
            z=40.0,
            yaw=20.0,
            pitch=-10.0,
            roll=5.0,
            face_detected=False,
        )

        with OpenTrackBroadcaster(host="127.0.0.1", port=port, enabled=True) as broadcaster:
            sent = broadcaster.send_pose(lost_pose, lost_face_mode="center")
            self.assertTrue(sent)
            self.assertEqual(broadcaster.packet_count, 1)

            data, _addr = recv_sock.recvfrom(1024)
            self.assertEqual(len(data), 48)
            self.assertEqual(struct.unpack(PACKET_FORMAT, data), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_update_endpoint_disabled_and_close(self) -> None:
        recv1, port1 = _bind_ephemeral_udp()
        recv2, port2 = _bind_ephemeral_udp()
        self.addCleanup(recv1.close)
        self.addCleanup(recv2.close)

        broadcaster = OpenTrackBroadcaster(host="127.0.0.1", port=port1, enabled=True)
        self.addCleanup(broadcaster.close)

        broadcaster.update_endpoint("127.0.0.1", port2)
        pose = Pose6DoF(yaw=7.0, face_detected=True)
        self.assertTrue(broadcaster.send_pose(pose))

        data, _ = recv2.recvfrom(1024)
        self.assertEqual(struct.unpack(PACKET_FORMAT, data)[3], 7.0)

        with self.assertRaises(ValueError):
            broadcaster.update_endpoint("", port2)
        with self.assertRaises(ValueError):
            broadcaster.update_endpoint("127.0.0.1", 0)
        with self.assertRaises(ValueError):
            broadcaster.update_endpoint("127.0.0.1", 70000)

        broadcaster.enabled = False
        self.assertFalse(broadcaster.send_pose(pose))

        broadcaster.enabled = True
        broadcaster.close()
        broadcaster.close()  # idempotent
        self.assertFalse(broadcaster.send_pose(pose))


if __name__ == "__main__":
    unittest.main()

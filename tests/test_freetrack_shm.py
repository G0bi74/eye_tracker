"""Unit tests for FreeTrack 2.0 / TrackIR shared memory output (app/outputs/freetrack_shm.py)."""

from __future__ import annotations

import math
import mmap
import os
import unittest

from app.core.models import Pose6DoF
from app.outputs.freetrack_shm import (
    FT_DATA_SIZE,
    FT_DATA_STRUCT,
    FT_SHM_SIZE,
    FreeTrackBroadcaster,
    pack_freetrack_pose,
)


class TestFreeTrackSharedMemory(unittest.TestCase):
    def test_pack_freetrack_pose_92_bytes_and_unit_conversions(self) -> None:
        self.assertEqual(FT_DATA_SIZE, 92)
        self.assertEqual(FT_DATA_STRUCT.size, 92)

        pose = Pose6DoF(
            x=2.5,
            y=-1.5,
            z=55.0,
            yaw=30.0,
            pitch=-15.0,
            roll=10.0,
            face_detected=True,
        )
        raw = Pose6DoF(
            x=3.0,
            y=-2.0,
            z=60.0,
            yaw=35.0,
            pitch=-18.0,
            roll=12.0,
            face_detected=True,
        )

        payload = pack_freetrack_pose(
            pose, data_id=42, cam_width=1280, cam_height=720, raw_pose=raw
        )
        self.assertEqual(len(payload), 92)

        fields = FT_DATA_STRUCT.unpack(payload)
        data_id, cam_w, cam_h = fields[0], fields[1], fields[2]
        yaw, pitch, roll, x_mm, y_mm, z_mm = fields[3:9]
        r_yaw, r_pitch, r_roll, r_x, r_y, r_z = fields[9:15]
        pts = fields[15:]

        self.assertEqual(data_id, 42)
        self.assertEqual(cam_w, 1280)
        self.assertEqual(cam_h, 720)

        # Rotations packed in radians (float32)
        self.assertAlmostEqual(yaw, math.radians(30.0), places=5)
        self.assertAlmostEqual(pitch, math.radians(-15.0), places=5)
        self.assertAlmostEqual(roll, math.radians(10.0), places=5)
        # Translations packed in millimeters = cm * 10 (float32)
        self.assertAlmostEqual(x_mm, 25.0, places=4)
        self.assertAlmostEqual(y_mm, -15.0, places=4)
        self.assertAlmostEqual(z_mm, 550.0, places=4)

        # Raw pose converted identically
        self.assertAlmostEqual(r_yaw, math.radians(35.0), places=5)
        self.assertAlmostEqual(r_pitch, math.radians(-18.0), places=5)
        self.assertAlmostEqual(r_roll, math.radians(12.0), places=5)
        self.assertAlmostEqual(r_x, 30.0, places=4)
        self.assertAlmostEqual(r_y, -20.0, places=4)
        self.assertAlmostEqual(r_z, 600.0, places=4)

        # 8 trailing point coords are zero in 6DoF mode
        self.assertEqual(pts, (0.0,) * 8)

    @unittest.skipUnless(os.name == "nt", "Named Windows shared memory requires os.name == 'nt'")
    def test_isolated_mmap_roundtrip_hold_center_disabled_and_close(self) -> None:
        tagname = f"FT_SharedMem_Test_{os.getpid()}"
        broadcaster = FreeTrackBroadcaster(
            enabled=True,
            tagname=tagname,
            cam_width=1280,
            cam_height=720,
        )
        self.addCleanup(broadcaster.close)
        self.assertTrue(broadcaster.is_active)

        reader = mmap.mmap(-1, FT_SHM_SIZE, tagname=tagname)
        self.addCleanup(reader.close)

        def _read_struct() -> tuple:
            reader.seek(0)
            raw_bytes = reader.read(FT_SHM_SIZE)
            self.assertEqual(len(raw_bytes), FT_SHM_SIZE)
            self.assertEqual(raw_bytes[FT_DATA_SIZE:], b"\x00" * (FT_SHM_SIZE - FT_DATA_SIZE))
            return FT_DATA_STRUCT.unpack(raw_bytes[:FT_DATA_SIZE])

        # 1) Detected pose writes incremented DataID and converted units
        detected = Pose6DoF(
            x=4.0, y=-2.0, z=50.0, yaw=20.0, pitch=-10.0, roll=5.0, face_detected=True
        )
        self.assertTrue(broadcaster.send_pose(detected, lost_face_mode="hold"))
        self.assertEqual(broadcaster.packets_sent, 1)
        self.assertEqual(broadcaster.data_id, 1)

        fields = _read_struct()
        self.assertEqual(fields[0], 1)
        self.assertEqual(fields[1:3], (1280, 720))
        self.assertAlmostEqual(fields[3], math.radians(20.0), places=5)
        self.assertAlmostEqual(fields[6], 40.0, places=4)

        # 2) Lost face in "hold" mode must NOT overwrite shared memory with zeros
        lost = Pose6DoF(x=9.0, yaw=45.0, face_detected=False)
        self.assertFalse(broadcaster.send_pose(lost, lost_face_mode="hold"))
        self.assertEqual(broadcaster.packets_sent, 1)
        self.assertEqual(broadcaster.data_id, 1)

        held_fields = _read_struct()
        self.assertEqual(held_fields[0], 1)
        self.assertAlmostEqual(held_fields[3], math.radians(20.0), places=5)
        self.assertAlmostEqual(held_fields[6], 40.0, places=4)

        # 3) Lost face in "center" mode increments DataID and writes zeros
        self.assertTrue(broadcaster.send_pose(lost, lost_face_mode="center"))
        self.assertEqual(broadcaster.packets_sent, 2)
        self.assertEqual(broadcaster.data_id, 2)

        centered_fields = _read_struct()
        self.assertEqual(centered_fields[0], 2)
        self.assertEqual(centered_fields[3:15], (0.0,) * 12)

        # 4) Disabled mode skips writes; re-enabling + resolution update works
        broadcaster.set_enabled(False)
        self.assertFalse(broadcaster.is_active)
        self.assertFalse(broadcaster.send_pose(detected))
        self.assertEqual(broadcaster.packets_sent, 2)

        broadcaster.set_enabled(True)
        broadcaster.update_camera_resolution(640, 480)
        self.assertTrue(broadcaster.send_pose(detected))
        self.assertEqual(broadcaster.data_id, 3)
        res_fields = _read_struct()
        self.assertEqual(res_fields[0], 3)
        self.assertEqual(res_fields[1:3], (640, 480))

        # 5) Close is idempotent and prevents further writes
        broadcaster.close()
        broadcaster.close()
        self.assertFalse(broadcaster.is_active)
        self.assertFalse(broadcaster.send_pose(detected))


if __name__ == "__main__":
    unittest.main()

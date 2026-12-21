"""Sanity unit tests for HaarFaceTracker (app/tracking/haar_tracker.py)."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from app.core.models import Pose6DoF
from app.tracking.base import BaseTracker
from app.tracking.haar_tracker import HaarFaceTracker


class TestHaarFaceTracker(unittest.TestCase):
    def test_blank_frame_no_face_no_mutation_and_reuses_clahe(self) -> None:
        tracker = HaarFaceTracker()
        self.assertIsInstance(tracker, BaseTracker)
        self.assertIsNotNone(tracker.clahe)
        initial_clahe = tracker.clahe

        frame = np.full((480, 640, 3), 127, dtype=np.uint8)
        snapshot = frame.copy()

        # Verify cv2.createCLAHE is NOT called per frame during process()
        with patch("app.tracking.haar_tracker.cv2.createCLAHE", side_effect=AssertionError("CLAHE recreated per frame")):
            pose1 = tracker.process(frame)
            pose2 = tracker.process(frame)

        self.assertIsInstance(pose1, Pose6DoF)
        self.assertIsInstance(pose2, Pose6DoF)
        self.assertFalse(pose1.face_detected)
        self.assertFalse(pose2.face_detected)
        self.assertEqual(pose1.confidence, 0.0)
        self.assertIsNone(pose1.face_rect)
        self.assertIs(tracker.clahe, initial_clahe)
        # Input frame must never be mutated
        self.assertTrue(np.array_equal(frame, snapshot))

    def test_reset_and_empty_frame_guards(self) -> None:
        tracker = HaarFaceTracker()
        tracker.tracked_face = np.array([100.0, 100.0, 120.0, 120.0], dtype=np.float32)
        tracker.missed_frames = 5

        tracker.reset()
        self.assertIsNone(tracker.tracked_face)
        self.assertEqual(tracker.missed_frames, 0)

        empty_pose = tracker.process(np.empty((0, 0, 3), dtype=np.uint8))
        self.assertFalse(empty_pose.face_detected)


if __name__ == "__main__":
    unittest.main()

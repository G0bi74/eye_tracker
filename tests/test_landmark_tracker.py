"""Unit tests for MediaPipeLandmarkTracker, model_manager, and create_tracker fallback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.core.models import Pose6DoF
from app.tracking.base import BaseTracker
from app.tracking.camera_worker import create_tracker
from app.tracking.haar_tracker import HaarFaceTracker
from app.tracking.landmark_tracker import MediaPipeLandmarkTracker
from app.tracking.model_manager import (
    ensure_face_landmarker_model,
    find_face_landmarker_model,
    get_repo_model_path,
)


class TestMediaPipeLandmarkTracker(unittest.TestCase):
    def test_blank_frame_no_face_no_mutation_reset_and_close(self) -> None:
        model_path = find_face_landmarker_model()
        self.assertIsNotNone(
            model_path,
            f"Expected local face_landmarker.task at {get_repo_model_path()}",
        )

        tracker = MediaPipeLandmarkTracker(
            model_path=model_path,
            running_mode="video",
            allow_download=False,
        )
        self.addCleanup(tracker.close)

        self.assertIsInstance(tracker, BaseTracker)
        self.assertEqual(tracker.name, "mediapipe")

        frame = np.full((480, 640, 3), 127, dtype=np.uint8)
        snapshot = frame.copy()

        pose1 = tracker.process(frame)
        pose2 = tracker.process(frame)

        for pose in (pose1, pose2):
            self.assertIsInstance(pose, Pose6DoF)
            self.assertFalse(pose.face_detected)
            self.assertEqual(pose.confidence, 0.0)
            self.assertEqual(pose.tracker_name, "mediapipe")
            self.assertGreaterEqual(pose.processing_ms, 0.0)

        # Input frame must never be mutated
        self.assertTrue(np.array_equal(frame, snapshot))

        # Reset & empty-frame safety
        tracker.missed_frames = 3
        tracker.reset()
        self.assertEqual(tracker.missed_frames, 0)

        empty_pose = tracker.process(np.empty((0, 0, 3), dtype=np.uint8))
        self.assertFalse(empty_pose.face_detected)

        # Close is idempotent and safely returns undetected pose afterwards
        tracker.close()
        tracker.close()
        after_close = tracker.process(frame)
        self.assertFalse(after_close.face_detected)

    def test_image_running_mode_blank_frame(self) -> None:
        model_path = find_face_landmarker_model()
        self.assertIsNotNone(model_path)

        with MediaPipeLandmarkTracker(
            model_path=model_path,
            running_mode="image",
            allow_download=False,
        ) as tracker:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            pose = tracker.process(frame)
            self.assertFalse(pose.face_detected)
            self.assertGreaterEqual(pose.processing_ms, 0.0)

    def test_create_tracker_fallback_and_model_manager_missing_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing_face_landmarker.task"

            self.assertIsNone(find_face_landmarker_model(custom_path=missing))
            with self.assertRaises(FileNotFoundError):
                ensure_face_landmarker_model(custom_path=missing, allow_download=False)

            # Missing model must fall back gracefully to HaarFaceTracker
            fallback_tracker, active_backend = create_tracker(
                backend="mediapipe",
                model_path=missing,
                allow_download=False,
            )
            self.addCleanup(fallback_tracker.close)
            self.assertIsInstance(fallback_tracker, HaarFaceTracker)
            self.assertEqual(active_backend, "haar")

        # Explicit haar request
        haar_tracker, haar_backend = create_tracker(backend="haar")
        self.addCleanup(haar_tracker.close)
        self.assertIsInstance(haar_tracker, HaarFaceTracker)
        self.assertEqual(haar_backend, "haar")

        # Default mediapipe request with local model present
        mp_tracker, mp_backend = create_tracker(backend="mediapipe", allow_download=False)
        self.addCleanup(mp_tracker.close)
        self.assertIsInstance(mp_tracker, MediaPipeLandmarkTracker)
        self.assertEqual(mp_backend, "mediapipe")


if __name__ == "__main__":
    unittest.main()

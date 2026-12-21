"""Tracking backends, MediaPipe model management, and thread-safe camera worker."""

from app.tracking.base import BaseTracker
from app.tracking.camera_worker import (
    CameraWorker,
    create_tracker,
    tracker_display_label,
)
from app.tracking.haar_tracker import HaarFaceTracker
from app.tracking.landmark_tracker import MediaPipeLandmarkTracker
from app.tracking.model_manager import (
    DEFAULT_MODEL_FILENAME,
    DEFAULT_MODEL_URL,
    ensure_face_landmarker_model,
    find_face_landmarker_model,
)

__all__ = [
    "BaseTracker",
    "CameraWorker",
    "DEFAULT_MODEL_FILENAME",
    "DEFAULT_MODEL_URL",
    "HaarFaceTracker",
    "MediaPipeLandmarkTracker",
    "create_tracker",
    "ensure_face_landmarker_model",
    "find_face_landmarker_model",
    "tracker_display_label",
]

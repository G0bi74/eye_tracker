"""Abstract base interface for face, head-pose, and gaze trackers.

Designed to keep Etap 1's ``HaarFaceTracker`` and Etap 2's planned
``LandmarkTracker`` (MediaPipe Face Landmarker / ONNX + ``cv2.solvePnP``)
completely interchangeable inside ``CameraWorker``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType
from typing import Optional

import numpy as np

from app.core.models import Pose6DoF


class BaseTracker(ABC):
    """Abstract interface for single-frame 6DoF face and gaze trackers."""

    name: str = "base"

    @abstractmethod
    def process(self, frame_bgr: np.ndarray) -> Pose6DoF:
        """Process a single BGR image frame and return a raw ``Pose6DoF``.

        Implementations MUST NOT mutate ``frame_bgr`` in place (visual overlays
        are drawn exclusively by the UI layer from structured ``Pose6DoF``
        fields such as ``face_rect``, ``left_eye_rect``, ``right_eye_rect``,
        ``left_pupil``, ``right_pupil``, and ``landmarks``).
        """

    @abstractmethod
    def reset(self) -> None:
        """Reset all internal temporal state (hysteresis, smoothing, caches)."""

    def close(self) -> None:
        """Release any native tracker resources (no-op by default)."""

    def __enter__(self) -> BaseTracker:
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        self.close()

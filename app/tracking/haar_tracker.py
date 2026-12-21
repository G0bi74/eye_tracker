"""Haar cascade face tracker with temporal hysteresis and dark-centroid pupil tracking.

Follows the unified coordinate convention from ``app.core.models``:
- Head translation (cm): ``+x`` right, ``+y`` up, ``+z`` depth away from camera
- Head rotation (deg): ``+yaw`` right, ``+pitch`` up, ``+roll`` clockwise (right ear down)
- Gaze vector (screen-space Y-down): ``+gaze_x`` right, ``+gaze_y`` down
"""

from __future__ import annotations

import math
import time
from typing import Optional

import cv2
import numpy as np

from app.core.models import Point2D, Pose6DoF, Rect
from app.tracking.base import BaseTracker


class HaarFaceTracker(BaseTracker):
    """Stabilized Haar face detector with anatomically anchored pupil tracking.

    Key properties:
    - Instantiates ``cv2.createCLAHE`` once in ``__init__`` and reuses it every frame.
    - Retains face lock across brief missed detections via temporal hysteresis.
    - Never paints overlays onto the input frame; populates structured detection
      fields on the returned ``Pose6DoF``.
    """

    name: str = "haar"

    def __init__(
        self,
        max_missed_frames: int = 15,
        face_ema_alpha: float = 0.35,
        pupil_ema_alpha: float = 0.30,
        cascade_path: Optional[str] = None,
    ) -> None:
        resolved_cascade = (
            cascade_path
            if cascade_path is not None
            else (cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        )
        self.face_cascade = cv2.CascadeClassifier(resolved_cascade)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        self.max_missed_frames: int = max(0, int(max_missed_frames))
        self.face_ema_alpha: float = min(1.0, max(0.01, float(face_ema_alpha)))
        self.pupil_ema_alpha: float = min(1.0, max(0.01, float(pupil_ema_alpha)))

        self.tracked_face: Optional[np.ndarray] = None  # [x, y, w, h] float32
        self.missed_frames: int = 0
        self.smooth_left_offset: np.ndarray = np.zeros(2, dtype=np.float64)
        self.smooth_right_offset: np.ndarray = np.zeros(2, dtype=np.float64)

    def reset(self) -> None:
        """Clear tracked face state, hysteresis counter, and pupil EMA offsets."""
        self.tracked_face = None
        self.missed_frames = 0
        self.smooth_left_offset = np.zeros(2, dtype=np.float64)
        self.smooth_right_offset = np.zeros(2, dtype=np.float64)

    def _track_pupil_in_socket(
        self,
        gray_eq: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        prev_smooth: np.ndarray,
    ) -> tuple[Optional[Point2D], np.ndarray]:
        """Locate dark-centroid pupil inside an image-space eye socket ROI."""
        img_h, img_w = gray_eq.shape[:2]
        x1 = max(0, min(img_w, int(x1)))
        x2 = max(0, min(img_w, int(x2)))
        y1 = max(0, min(img_h, int(y1)))
        y2 = max(0, min(img_h, int(y2)))

        if x2 <= x1 or y2 <= y1:
            return None, np.zeros(2, dtype=np.float64)

        eye_roi = gray_eq[y1:y2, x1:x2]
        blurred = cv2.GaussianBlur(eye_roi, (7, 7), 0)

        min_val, max_val, min_loc, _ = cv2.minMaxLoc(blurred)
        thresh = min_val + (max_val - min_val) * 0.25
        _, mask = cv2.threshold(blurred, thresh, 255, cv2.THRESH_BINARY_INV)

        moments = cv2.moments(mask)
        if moments["m00"] > 1e-4:
            px = float(moments["m10"] / moments["m00"])
            py = float(moments["m01"] / moments["m00"])
        else:
            px = float(min_loc[0])
            py = float(min_loc[1])

        socket_w = max(1.0, float(x2 - x1))
        socket_h = max(1.0, float(y2 - y1))
        raw_off_x = (px - socket_w / 2.0) / (socket_w / 2.0)
        raw_off_y = (py - socket_h / 2.0) / (socket_h / 2.0)

        raw_off_x = max(-1.0, min(1.0, raw_off_x))
        raw_off_y = max(-1.0, min(1.0, raw_off_y))

        alpha = self.pupil_ema_alpha
        smooth_off = (1.0 - alpha) * prev_smooth + alpha * np.array(
            [raw_off_x, raw_off_y], dtype=np.float64
        )
        abs_pt: Point2D = (int(round(x1 + px)), int(round(y1 + py)))
        return abs_pt, smooth_off

    def process(self, frame_bgr: np.ndarray) -> Pose6DoF:
        """Detect face and pupils from ``frame_bgr`` without mutating the input array."""
        t_start = time.perf_counter()
        if (
            frame_bgr is None
            or not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.size == 0
            or frame_bgr.ndim < 2
        ):
            return Pose6DoF(
                face_detected=False,
                confidence=0.0,
                head_pose_source="heuristic",
                tracker_name=self.name,
                processing_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        h, w = frame_bgr.shape[:2]
        if h <= 0 or w <= 0:
            return Pose6DoF(
                face_detected=False,
                confidence=0.0,
                head_pose_source="heuristic",
                tracker_name=self.name,
                processing_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        if frame_bgr.ndim == 2:
            gray = frame_bgr
        elif frame_bgr.shape[2] == 4:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        gray_eq = self.clahe.apply(gray)

        if self.face_cascade.empty():
            return Pose6DoF(
                face_detected=False,
                confidence=0.0,
                head_pose_source="heuristic",
                tracker_name=self.name,
                processing_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        faces = self.face_cascade.detectMultiScale(
            gray_eq,
            scaleFactor=1.12,
            minNeighbors=4,
            minSize=(80, 80),
        )

        fresh_detection = False
        if len(faces) > 0:
            fresh_detection = True
            self.missed_frames = 0
            if self.tracked_face is not None:
                prev_cx = float(self.tracked_face[0] + self.tracked_face[2] / 2.0)
                prev_cy = float(self.tracked_face[1] + self.tracked_face[3] / 2.0)
                target_face = min(
                    faces,
                    key=lambda f: (
                        (float(f[0]) + float(f[2]) / 2.0 - prev_cx) ** 2
                        + (float(f[1]) + float(f[3]) / 2.0 - prev_cy) ** 2
                    ),
                )
            else:
                target_face = max(faces, key=lambda f: int(f[2]) * int(f[3]))

            target_arr = np.array(target_face, dtype=np.float32)
            if self.tracked_face is None:
                self.tracked_face = target_arr
            else:
                alpha = self.face_ema_alpha
                self.tracked_face = (1.0 - alpha) * self.tracked_face + alpha * target_arr
        else:
            if self.tracked_face is not None and self.missed_frames < self.max_missed_frames:
                self.missed_frames += 1
            else:
                self.tracked_face = None
                self.missed_frames = 0

        if self.tracked_face is None:
            return Pose6DoF(
                face_detected=False,
                confidence=0.0,
                head_pose_source="heuristic",
                tracker_name=self.name,
                processing_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        fx = max(0, min(w - 1, int(self.tracked_face[0])))
        fy = max(0, min(h - 1, int(self.tracked_face[1])))
        fw = max(10, min(w - fx, int(self.tracked_face[2])))
        fh = max(10, min(h - fy, int(self.tracked_face[3])))
        face_rect: Rect = (fx, fy, fw, fh)

        # Anatomically anchored eye sockets (image coordinates)
        lx1 = max(0, min(w, fx + int(fw * 0.16)))
        lx2 = max(0, min(w, fx + int(fw * 0.44)))
        ly1 = max(0, min(h, fy + int(fh * 0.22)))
        ly2 = max(0, min(h, fy + int(fh * 0.46)))

        rx1 = max(0, min(w, fx + int(fw * 0.56)))
        rx2 = max(0, min(w, fx + int(fw * 0.84)))
        ry1 = max(0, min(h, fy + int(fh * 0.22)))
        ry2 = max(0, min(h, fy + int(fh * 0.46)))

        left_eye_rect: Optional[Rect] = (
            (lx1, ly1, lx2 - lx1, ly2 - ly1) if lx2 > lx1 and ly2 > ly1 else None
        )
        right_eye_rect: Optional[Rect] = (
            (rx1, ry1, rx2 - rx1, ry2 - ry1) if rx2 > rx1 and ry2 > ry1 else None
        )

        left_pupil, self.smooth_left_offset = self._track_pupil_in_socket(
            gray_eq, lx1, ly1, lx2, ly2, self.smooth_left_offset
        )
        right_pupil, self.smooth_right_offset = self._track_pupil_in_socket(
            gray_eq, rx1, ry1, rx2, ry2, self.smooth_right_offset
        )

        # 6DoF head pose estimation (unified coordinate convention)
        fc_x = fx + fw / 2.0
        fc_y = fy + fh / 2.0
        x_cm = ((fc_x - w / 2.0) / (w / 2.0)) * 25.0
        y_cm = -((fc_y - h / 2.0) / (h / 2.0)) * 20.0
        z_cm = 60.0 - (fw / float(w)) * 50.0

        yaw_deg = x_cm * 1.5
        pitch_deg = y_cm * 1.4

        if left_pupil is not None and right_pupil is not None:
            dx = float(right_pupil[0] - left_pupil[0])
            dy = float(right_pupil[1] - left_pupil[1])
            roll_deg = math.degrees(math.atan2(dy, dx))

            avg_pupil_x = float(
                (self.smooth_left_offset[0] + self.smooth_right_offset[0]) / 2.0
            )
            avg_pupil_y = float(
                (self.smooth_left_offset[1] + self.smooth_right_offset[1]) / 2.0
            )
            # Unified screen-space Y-down gaze: +gaze_x right, +gaze_y down
            gaze_x = yaw_deg + (avg_pupil_x * 45.0)
            gaze_y = -pitch_deg + (avg_pupil_y * 35.0)
        else:
            roll_deg = 0.0
            gaze_x = yaw_deg
            gaze_y = -pitch_deg

        confidence = (
            0.96
            if fresh_detection
            else max(0.50, 0.96 - 0.03 * float(self.missed_frames))
        )

        return Pose6DoF(
            x=float(x_cm),
            y=float(y_cm),
            z=float(z_cm),
            yaw=float(yaw_deg),
            pitch=float(pitch_deg),
            roll=float(roll_deg),
            gaze_x=float(gaze_x),
            gaze_y=float(gaze_y),
            face_detected=True,
            confidence=float(confidence),
            face_rect=face_rect,
            left_eye_rect=left_eye_rect,
            right_eye_rect=right_eye_rect,
            left_pupil=left_pupil,
            right_pupil=right_pupil,
            landmarks=None,
            head_pose_source="heuristic",
            tracker_name=self.name,
            processing_ms=(time.perf_counter() - t_start) * 1000.0,
        )

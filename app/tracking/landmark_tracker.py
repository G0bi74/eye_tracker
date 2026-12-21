"""MediaPipe Tasks FaceLandmarker 3D 6DoF (solvePnP) and iris gaze tracker.

Designed specifically for MediaPipe Tasks API (``mediapipe>=0.10`` / ``1.3.0``
where ``mp.solutions`` is absent). Always loads the ``.task`` model via
``BaseOptions(model_asset_buffer=...)`` so paths containing spaces on Windows
never fail in MediaPipe's native loader.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import cv2
import numpy as np

from app.core.head_pose_math import (
    compute_iris_gaze_features,
    decompose_facial_matrix,
    solve_head_pose_pnp,
)
from app.core.models import Point2D, Point2DF, Pose6DoF, Rect
from app.tracking.base import BaseTracker
from app.tracking.model_manager import ensure_face_landmarker_model

# Lightweight canonical MediaPipe 468-landmark polylines for fast Qt rendering
FACE_OVAL_INDICES: tuple[int, ...] = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10,
)
LEFT_EYE_CONTOUR_INDICES: tuple[int, ...] = (
    33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7, 33,
)
RIGHT_EYE_CONTOUR_INDICES: tuple[int, ...] = (
    362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382, 362,
)
LEFT_EYEBROW_INDICES: tuple[int, ...] = (70, 63, 105, 66, 107)
RIGHT_EYEBROW_INDICES: tuple[int, ...] = (336, 296, 334, 293, 300)
NOSE_BRIDGE_INDICES: tuple[int, ...] = (168, 6, 197, 195, 5, 4, 1)
NOSE_BASE_INDICES: tuple[int, ...] = (98, 97, 2, 326, 327)
LIPS_OUTER_INDICES: tuple[int, ...] = (
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61,
)

MESH_CONTOUR_INDEX_GROUPS: tuple[tuple[int, ...], ...] = (
    FACE_OVAL_INDICES,
    LEFT_EYE_CONTOUR_INDICES,
    RIGHT_EYE_CONTOUR_INDICES,
    LEFT_EYEBROW_INDICES,
    RIGHT_EYEBROW_INDICES,
    NOSE_BRIDGE_INDICES,
    NOSE_BASE_INDICES,
    LIPS_OUTER_INDICES,
)


def _bbox_from_indices(
    landmarks_px: Sequence[Point2DF],
    indices: Sequence[int],
    frame_w: int,
    frame_h: int,
    pad: int = 0,
) -> Optional[Rect]:
    n = len(landmarks_px)
    xs = [landmarks_px[i][0] for i in indices if 0 <= i < n]
    ys = [landmarks_px[i][1] for i in indices if 0 <= i < n]
    if not xs or not ys:
        return None

    x1 = max(0, min(frame_w - 1, int(math.floor(min(xs))) - pad))
    y1 = max(0, min(frame_h - 1, int(math.floor(min(ys))) - pad))
    x2 = max(x1 + 1, min(frame_w, int(math.ceil(max(xs))) + pad))
    y2 = max(y1 + 1, min(frame_h, int(math.ceil(max(ys))) + pad))
    return (x1, y1, max(1, x2 - x1), max(1, y2 - y1))


def _extract_contours(
    landmarks_px: Sequence[Point2DF],
) -> list[list[Point2DF]]:
    n = len(landmarks_px)
    contours: list[list[Point2DF]] = []
    for group in MESH_CONTOUR_INDEX_GROUPS:
        pts = [landmarks_px[i] for i in group if 0 <= i < n]
        if len(pts) >= 2:
            contours.append(pts)
    return contours


class MediaPipeLandmarkTracker(BaseTracker):
    """478-landmark 3D head-pose (``solvePnP``) and iris gaze tracker using MediaPipe Tasks."""

    name: str = "mediapipe"

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        running_mode: str = "video",
        allow_download: bool = False,
        max_missed_frames: int = 10,
        fov_deg: float = 60.0,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        eye_ema_alpha: float = 0.55,
        blend_ema_alpha: float = 0.50,
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (
            FaceLandmarker,
            FaceLandmarkerOptions,
            RunningMode,
        )

        self._mp = mp
        resolved_path = ensure_face_landmarker_model(
            custom_path=model_path,
            allow_download=allow_download,
        )
        self.model_path: Path = resolved_path

        mode_key = (running_mode or "video").strip().lower()
        if mode_key not in ("video", "image"):
            mode_key = "video"
        self._running_mode: str = mode_key
        mp_mode = RunningMode.VIDEO if mode_key == "video" else RunningMode.IMAGE

        # Always load via model_asset_buffer to avoid Windows paths-with-spaces bugs
        model_bytes = resolved_path.read_bytes()
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_bytes),
            running_mode=mp_mode,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=float(min_face_detection_confidence),
            min_face_presence_confidence=float(min_face_presence_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )
        self._landmarker: Optional[Any] = FaceLandmarker.create_from_options(options)
        self._closed: bool = False

        self.max_missed_frames: int = max(0, int(max_missed_frames))
        self.fov_deg: float = float(fov_deg)
        self.eye_ema_alpha: float = min(1.0, max(0.05, float(eye_ema_alpha)))
        self.blend_ema_alpha: float = min(1.0, max(0.05, float(blend_ema_alpha)))

        # Temporal hysteresis & blink-hold state
        self.missed_frames: int = 0
        self._last_pose: Optional[Pose6DoF] = None
        self._last_valid_eye_gaze: tuple[float, float] = (0.0, 0.0)
        self._last_valid_blend_gaze: tuple[float, float] = (0.0, 0.0)
        self._last_valid_left_ratio: tuple[float, float] = (0.0, 0.0)
        self._last_valid_right_ratio: tuple[float, float] = (0.0, 0.0)
        self._has_valid_eye_state: bool = False

        # Strictly monotonic timestamp across FaceLandmarker VIDEO instance lifetime
        self._last_timestamp_ms: int = 0

    def reset(self) -> None:
        """Reset hysteresis and blink-hold state (preserving monotonic video timestamps)."""
        self.missed_frames = 0
        self._last_pose = None
        self._last_valid_eye_gaze = (0.0, 0.0)
        self._last_valid_blend_gaze = (0.0, 0.0)
        self._last_valid_left_ratio = (0.0, 0.0)
        self._last_valid_right_ratio = (0.0, 0.0)
        self._has_valid_eye_state = False

    def close(self) -> None:
        """Release the underlying MediaPipe FaceLandmarker instance."""
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
        self._closed = True

    def _next_timestamp_ms(self) -> int:
        now_ms = int(time.monotonic() * 1000.0)
        ts = max(self._last_timestamp_ms + 1, now_ms)
        self._last_timestamp_ms = ts
        return ts

    def process(self, frame_bgr: np.ndarray) -> Pose6DoF:
        """Process ``frame_bgr`` without mutating it and return a 3D ``Pose6DoF``."""
        t_start = time.perf_counter()

        if (
            self._closed
            or self._landmarker is None
            or frame_bgr is None
            or not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.size == 0
            or frame_bgr.ndim < 2
        ):
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            return Pose6DoF(
                face_detected=False,
                confidence=0.0,
                head_pose_source="solvepnp",
                tracker_name=self.name,
                processing_ms=elapsed_ms,
            )

        h, w = frame_bgr.shape[:2]
        if h <= 0 or w <= 0:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            return Pose6DoF(
                face_detected=False,
                confidence=0.0,
                head_pose_source="solvepnp",
                tracker_name=self.name,
                processing_ms=elapsed_ms,
            )

        # Convert BGR -> contiguous RGB without mutating frame_bgr
        if frame_bgr.ndim == 2:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2RGB)
        elif frame_bgr.shape[2] == 4:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2RGB)
        else:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)

        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=rgb,
        )

        if self._running_mode == "video":
            result = self._landmarker.detect_for_video(
                mp_image, self._next_timestamp_ms()
            )
        else:
            result = self._landmarker.detect(mp_image)

        face_landmarks = getattr(result, "face_landmarks", None)
        if not face_landmarks:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            if (
                self._last_pose is not None
                and self.missed_frames < self.max_missed_frames
            ):
                self.missed_frames += 1
                held = self._last_pose.copy()
                held.confidence = max(0.45, 0.98 - 0.04 * float(self.missed_frames))
                held.processing_ms = elapsed_ms
                return held

            self._last_pose = None
            self.missed_frames = 0
            self._has_valid_eye_state = False
            return Pose6DoF(
                face_detected=False,
                confidence=0.0,
                head_pose_source="solvepnp",
                tracker_name=self.name,
                processing_ms=elapsed_ms,
            )

        self.missed_frames = 0
        lm_list = face_landmarks[0]
        landmarks_px: list[Point2DF] = [
            (float(lm.x) * float(w), float(lm.y) * float(h)) for lm in lm_list
        ]

        # 1. Primary 6DoF head pose from full 468-pt MediaPipe 3D transform matrix,
        #    falling back automatically to 8-pt OpenCV solvePnP if absent/invalid.
        matrices = getattr(result, "facial_transformation_matrixes", None)
        decomposed = decompose_facial_matrix(matrices[0]) if matrices else None
        if decomposed is not None:
            x_cm, y_cm, z_cm, yaw_deg, pitch_deg, roll_deg = decomposed
            head_pose_source = "mediapipe_matrix"
        else:
            head_pose_source = "solvepnp"
            try:
                x_cm, y_cm, z_cm, yaw_deg, pitch_deg, roll_deg = solve_head_pose_pnp(
                    landmarks_px, w, h, fov_deg=self.fov_deg
                )
            except Exception:
                x_cm, y_cm, z_cm, yaw_deg, pitch_deg, roll_deg = (
                    0.0, 0.0, 55.0, 0.0, 0.0, 0.0
                )

        # 2. Iris gaze features, neural blendshape gaze, & blink-hold protection
        blendshapes_all = getattr(result, "face_blendshapes", None)
        blendshapes = blendshapes_all[0] if blendshapes_all else None

        left_iris_center: Optional[Point2DF] = None
        right_iris_center: Optional[Point2DF] = None
        left_pupil: Optional[Point2D] = None
        right_pupil: Optional[Point2D] = None
        left_eye_ratio: Optional[Point2DF] = None
        right_eye_ratio: Optional[Point2DF] = None
        is_blinking = False
        eye_gaze_x = 0.0
        eye_gaze_y = 0.0
        blend_gaze_x = 0.0
        blend_gaze_y = 0.0

        try:
            iris_feats = compute_iris_gaze_features(lm_list, blendshapes=blendshapes)
            is_blinking = bool(iris_feats["is_blinking"])

            l_norm = iris_feats["left_iris_norm"]
            r_norm = iris_feats["right_iris_norm"]
            left_iris_center = (float(l_norm[0]) * float(w), float(l_norm[1]) * float(h))
            right_iris_center = (float(r_norm[0]) * float(w), float(r_norm[1]) * float(h))
            left_pupil = (int(round(left_iris_center[0])), int(round(left_iris_center[1])))
            right_pupil = (int(round(right_iris_center[0])), int(round(right_iris_center[1])))

            if is_blinking and self._has_valid_eye_state:
                # Blink hold: freeze eye gaze, blendshape gaze, and iris ratios during blinks
                eye_gaze_x, eye_gaze_y = self._last_valid_eye_gaze
                blend_gaze_x, blend_gaze_y = self._last_valid_blend_gaze
                left_eye_ratio = self._last_valid_left_ratio
                right_eye_ratio = self._last_valid_right_ratio
            else:
                raw_eye_x = float(iris_feats["eye_gaze_x_deg"])
                raw_eye_y = float(iris_feats["eye_gaze_y_deg"])
                raw_blend_x = float(iris_feats.get("blend_gaze_x", 0.0))
                raw_blend_y = float(iris_feats.get("blend_gaze_y", 0.0))
                raw_left_ratio = (
                    float(iris_feats["left_eye_ratio"][0]),
                    float(iris_feats["left_eye_ratio"][1]),
                )
                raw_right_ratio = (
                    float(iris_feats["right_eye_ratio"][0]),
                    float(iris_feats["right_eye_ratio"][1]),
                )

                if not self._has_valid_eye_state:
                    # First valid frame after init/reset: seed directly (no cold-start lag)
                    eye_gaze_x = raw_eye_x
                    eye_gaze_y = raw_eye_y
                    blend_gaze_x = raw_blend_x
                    blend_gaze_y = raw_blend_y
                    left_eye_ratio = raw_left_ratio
                    right_eye_ratio = raw_right_ratio
                else:
                    # Light sub-frame EMA to suppress sub-pixel MediaPipe iris jitter at source
                    ae = self.eye_ema_alpha
                    ab = self.blend_ema_alpha
                    prev_ex, prev_ey = self._last_valid_eye_gaze
                    prev_bx, prev_by = self._last_valid_blend_gaze
                    prev_lr = self._last_valid_left_ratio
                    prev_rr = self._last_valid_right_ratio

                    eye_gaze_x = (1.0 - ae) * prev_ex + ae * raw_eye_x
                    eye_gaze_y = (1.0 - ae) * prev_ey + ae * raw_eye_y
                    blend_gaze_x = (1.0 - ab) * prev_bx + ab * raw_blend_x
                    blend_gaze_y = (1.0 - ab) * prev_by + ab * raw_blend_y
                    left_eye_ratio = (
                        (1.0 - ae) * prev_lr[0] + ae * raw_left_ratio[0],
                        (1.0 - ae) * prev_lr[1] + ae * raw_left_ratio[1],
                    )
                    right_eye_ratio = (
                        (1.0 - ae) * prev_rr[0] + ae * raw_right_ratio[0],
                        (1.0 - ae) * prev_rr[1] + ae * raw_right_ratio[1],
                    )

                if not is_blinking:
                    self._last_valid_eye_gaze = (eye_gaze_x, eye_gaze_y)
                    self._last_valid_blend_gaze = (blend_gaze_x, blend_gaze_y)
                    self._last_valid_left_ratio = left_eye_ratio
                    self._last_valid_right_ratio = right_eye_ratio
                    self._has_valid_eye_state = True
        except ValueError:
            # Graceful fallback if model outputs < 478 landmarks without iris centers
            if self._has_valid_eye_state:
                eye_gaze_x, eye_gaze_y = self._last_valid_eye_gaze
                blend_gaze_x, blend_gaze_y = self._last_valid_blend_gaze
                left_eye_ratio = self._last_valid_left_ratio
                right_eye_ratio = self._last_valid_right_ratio

        # Unified screen-space Y-down gaze (+gaze_x right, +gaze_y down)
        gaze_x = float(yaw_deg + eye_gaze_x)
        gaze_y = float(-pitch_deg + eye_gaze_y)

        # 3. Structured bounding boxes & lightweight mesh contours for Qt UI rendering
        face_rect = _bbox_from_indices(landmarks_px, FACE_OVAL_INDICES, w, h, pad=4)
        left_eye_rect = _bbox_from_indices(landmarks_px, LEFT_EYE_CONTOUR_INDICES, w, h, pad=4)
        right_eye_rect = _bbox_from_indices(landmarks_px, RIGHT_EYE_CONTOUR_INDICES, w, h, pad=4)
        mesh_contours = _extract_contours(landmarks_px)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        pose = Pose6DoF(
            x=float(x_cm),
            y=float(y_cm),
            z=float(z_cm),
            yaw=float(yaw_deg),
            pitch=float(pitch_deg),
            roll=float(roll_deg),
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            face_detected=True,
            confidence=0.98,
            face_rect=face_rect,
            left_eye_rect=left_eye_rect,
            right_eye_rect=right_eye_rect,
            left_pupil=left_pupil,
            right_pupil=right_pupil,
            landmarks=landmarks_px,
            left_iris_center=left_iris_center,
            right_iris_center=right_iris_center,
            left_eye_ratio=left_eye_ratio,
            right_eye_ratio=right_eye_ratio,
            is_blinking=is_blinking,
            head_pose_source=head_pose_source,
            tracker_name=self.name,
            mesh_contours=mesh_contours,
            processing_ms=float(elapsed_ms),
            eye_gaze_x=float(eye_gaze_x),
            eye_gaze_y=float(eye_gaze_y),
            blend_gaze_x=float(blend_gaze_x),
            blend_gaze_y=float(blend_gaze_y),
        )
        self._last_pose = pose.copy()
        return pose

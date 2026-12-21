"""Core tracking data structures and coordinate conventions.

Unified Coordinate Convention (used across tracking, core, outputs, and UI):
- Head translation (cm):
  - ``+x``: user moves right (right on mirrored preview)
  - ``+y``: user moves up
  - ``+z``: distance away from camera (positive depth)
- Head rotation (degrees):
  - ``+yaw``: head turns right
  - ``+pitch``: head tilts / looks up
  - ``+roll``: head tilts clockwise (right ear down)
- Gaze vector (screen-space Y-down convention):
  - ``+gaze_x``: gaze directed right (maps to increasing screen ``sx``)
  - ``+gaze_y``: gaze directed down (maps to increasing screen ``sy``)
- Normalized screen coordinates:
  - ``sx`` in ``[0.0, 1.0]`` (0.0 = left edge, 1.0 = right edge)
  - ``sy`` in ``[0.0, 1.0]`` (0.0 = top edge, 1.0 = bottom edge)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

Rect = tuple[int, int, int, int]
Point2D = tuple[int, int]
Landmark2D = tuple[float, float]

RECENTER_AXES: tuple[str, ...] = (
    "x",
    "y",
    "z",
    "yaw",
    "pitch",
    "roll",
    "gaze_x",
    "gaze_y",
)

DEFAULT_GAZE_AX: float = 1.0 / 90.0
DEFAULT_GAZE_BY: float = 1.0 / 60.0


def default_recenter_offsets() -> dict[str, float]:
    """Return zero-initialized recenter offset dictionary for all 8 tracking axes."""
    return {axis: 0.0 for axis in RECENTER_AXES}


@dataclass
class Pose6DoF:
    """6DoF head pose, 2D screen-space gaze vector, and optional detection metadata."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    face_detected: bool = False
    confidence: float = 0.0

    # Structured detection metadata in frame pixel coordinates (x, y, w, h) / (x, y)
    face_rect: Optional[Rect] = None
    left_eye_rect: Optional[Rect] = None
    right_eye_rect: Optional[Rect] = None
    left_pupil: Optional[Point2D] = None
    right_pupil: Optional[Point2D] = None
    landmarks: Optional[list[Landmark2D]] = None

    def copy(self) -> Pose6DoF:
        """Return a shallow-safe copy of this pose (duplicating mutable landmark list)."""
        return Pose6DoF(
            x=float(self.x),
            y=float(self.y),
            z=float(self.z),
            yaw=float(self.yaw),
            pitch=float(self.pitch),
            roll=float(self.roll),
            gaze_x=float(self.gaze_x),
            gaze_y=float(self.gaze_y),
            face_detected=bool(self.face_detected),
            confidence=float(self.confidence),
            face_rect=self.face_rect,
            left_eye_rect=self.left_eye_rect,
            right_eye_rect=self.right_eye_rect,
            left_pupil=self.left_pupil,
            right_pupil=self.right_pupil,
            landmarks=list(self.landmarks) if self.landmarks is not None else None,
        )


@dataclass
class TrackingFrame:
    """Bundles raw tracker output, processed/filtered pose, and capture timestamp."""

    raw_pose: Pose6DoF = field(default_factory=Pose6DoF)
    filtered_pose: Pose6DoF = field(default_factory=Pose6DoF)
    timestamp: float = 0.0


@dataclass
class CalibrationProfile:
    """Affine gaze-to-screen calibration model and raw-pose recenter offsets.

    Maps raw gaze ``(gx, gy)`` (with ``+gx`` right, ``+gy`` down) to normalized
    screen coordinates ``(sx, sy)`` in ``[0.0, 1.0]``:
        sx = ax * gx + bx * gy + cx
        sy = ay * gx + by * gy + cy
    """

    ax: float = DEFAULT_GAZE_AX
    bx: float = 0.0
    cx: float = 0.5
    ay: float = 0.0
    by: float = DEFAULT_GAZE_BY
    cy: float = 0.5
    rmse_norm: float = 0.0
    rmse_deg: float = 0.0
    point_count: int = 0
    calibrated: bool = False
    recenter_offsets: dict[str, float] = field(default_factory=default_recenter_offsets)

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration profile to a JSON-compatible dictionary."""
        offsets = default_recenter_offsets()
        for axis in RECENTER_AXES:
            offsets[axis] = float(self.recenter_offsets.get(axis, 0.0))
        return {
            "ax": float(self.ax),
            "bx": float(self.bx),
            "cx": float(self.cx),
            "ay": float(self.ay),
            "by": float(self.by),
            "cy": float(self.cy),
            "rmse_norm": float(self.rmse_norm),
            "rmse_deg": float(self.rmse_deg),
            "point_count": int(self.point_count),
            "calibrated": bool(self.calibrated),
            "recenter_offsets": offsets,
        }

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> CalibrationProfile:
        """Deserialize a CalibrationProfile from a dictionary with safe defaults."""
        if not isinstance(data, dict):
            return cls()

        defaults = cls()
        raw_offsets = data.get("recenter_offsets")
        offsets = default_recenter_offsets()
        if isinstance(raw_offsets, dict):
            for axis in RECENTER_AXES:
                try:
                    offsets[axis] = float(raw_offsets.get(axis, 0.0))
                except (TypeError, ValueError):
                    offsets[axis] = 0.0

        def _float(key: str, default: float) -> float:
            try:
                return float(data.get(key, default))
            except (TypeError, ValueError):
                return default

        def _int(key: str, default: int) -> int:
            try:
                return int(data.get(key, default))
            except (TypeError, ValueError):
                return default

        return cls(
            ax=_float("ax", defaults.ax),
            bx=_float("bx", defaults.bx),
            cx=_float("cx", defaults.cx),
            ay=_float("ay", defaults.ay),
            by=_float("by", defaults.by),
            cy=_float("cy", defaults.cy),
            rmse_norm=max(0.0, _float("rmse_norm", defaults.rmse_norm)),
            rmse_deg=max(0.0, _float("rmse_deg", defaults.rmse_deg)),
            point_count=max(0, _int("point_count", defaults.point_count)),
            calibrated=bool(data.get("calibrated", defaults.calibrated)),
            recenter_offsets=offsets,
        )

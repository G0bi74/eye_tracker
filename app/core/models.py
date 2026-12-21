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
Point2DF = tuple[float, float]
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

VALID_CALIBRATION_MODELS: tuple[str, ...] = (
    "affine",
    "linear_head",
    "poly_head",
    "eye_head_linear",
    "eye_head_poly",
    "eye_vor_linear",
)
VALID_CALIBRATION_MODES: tuple[str, ...] = ("5pt", "9pt")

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

    # Etap 2: 3D landmark, iris gaze, blink state, and tracker telemetry metadata
    left_iris_center: Optional[Point2DF] = None
    right_iris_center: Optional[Point2DF] = None
    left_eye_ratio: Optional[Point2DF] = None
    right_eye_ratio: Optional[Point2DF] = None
    is_blinking: bool = False
    head_pose_source: str = "heuristic"
    tracker_name: str = ""
    mesh_contours: Optional[list[list[Point2DF]]] = None
    processing_ms: float = 0.0

    # Etap 2.5: separated eye-in-head gaze angles and neural blendshape gaze channels
    eye_gaze_x: float = 0.0
    eye_gaze_y: float = 0.0
    blend_gaze_x: float = 0.0
    blend_gaze_y: float = 0.0

    def copy(self) -> Pose6DoF:
        """Return a safe copy of this pose (duplicating mutable lists/contours)."""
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
            left_iris_center=self.left_iris_center,
            right_iris_center=self.right_iris_center,
            left_eye_ratio=self.left_eye_ratio,
            right_eye_ratio=self.right_eye_ratio,
            is_blinking=bool(self.is_blinking),
            head_pose_source=str(self.head_pose_source),
            tracker_name=str(self.tracker_name),
            mesh_contours=(
                [list(contour) for contour in self.mesh_contours]
                if self.mesh_contours is not None
                else None
            ),
            processing_ms=float(self.processing_ms),
            eye_gaze_x=float(self.eye_gaze_x),
            eye_gaze_y=float(self.eye_gaze_y),
            blend_gaze_x=float(self.blend_gaze_x),
            blend_gaze_y=float(self.blend_gaze_y),
        )

    def with_axes(
        self,
        *,
        x: Optional[float] = None,
        y: Optional[float] = None,
        z: Optional[float] = None,
        yaw: Optional[float] = None,
        pitch: Optional[float] = None,
        roll: Optional[float] = None,
        gaze_x: Optional[float] = None,
        gaze_y: Optional[float] = None,
        eye_gaze_x: Optional[float] = None,
        eye_gaze_y: Optional[float] = None,
        blend_gaze_x: Optional[float] = None,
        blend_gaze_y: Optional[float] = None,
    ) -> Pose6DoF:
        """Return a copy of this pose with updated numeric axes and all metadata preserved."""
        cloned = self.copy()
        if x is not None:
            cloned.x = float(x)
        if y is not None:
            cloned.y = float(y)
        if z is not None:
            cloned.z = float(z)
        if yaw is not None:
            cloned.yaw = float(yaw)
        if pitch is not None:
            cloned.pitch = float(pitch)
        if roll is not None:
            cloned.roll = float(roll)
        if gaze_x is not None:
            cloned.gaze_x = float(gaze_x)
        if gaze_y is not None:
            cloned.gaze_y = float(gaze_y)
        if eye_gaze_x is not None:
            cloned.eye_gaze_x = float(eye_gaze_x)
        if eye_gaze_y is not None:
            cloned.eye_gaze_y = float(eye_gaze_y)
        if blend_gaze_x is not None:
            cloned.blend_gaze_x = float(blend_gaze_x)
        if blend_gaze_y is not None:
            cloned.blend_gaze_y = float(blend_gaze_y)
        return cloned


@dataclass
class TrackingFrame:
    """Bundles raw tracker output, processed/filtered pose, and capture timestamp."""

    raw_pose: Pose6DoF = field(default_factory=Pose6DoF)
    filtered_pose: Pose6DoF = field(default_factory=Pose6DoF)
    timestamp: float = 0.0


@dataclass
class CalibrationProfile:
    """Gaze-to-screen calibration model and raw-pose recenter offsets.

    Supports six regression models:
    - ``"affine"``: ``sx = ax*gx + bx*gy + cx``, ``sy = ay*gx + by*gy + cy``
    - ``"linear_head"``: 5-feature linear model ``[1, gx, gy, yaw, pitch]``
    - ``"poly_head"``: 8-feature polynomial model ``[1, gx, gy, yaw, pitch, gx^2, gy^2, gx*gy]``
    - ``"eye_head_linear"``: 7-feature model ``[1, ex, ey, yaw, pitch, bx, by]``
    - ``"eye_head_poly"``: 10-feature model ``[1, ex, ey, yaw, pitch, bx, by, ex^2, ey^2, ex*ey]``
    - ``"eye_vor_linear"``: 5-feature pure-eye model ``[1, ex, ey, bx, by]`` + physical VOR head compensation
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

    # Etap 2: head-compensated linear / polynomial calibration metadata
    model_type: str = "affine"
    calibration_mode: str = "5pt"
    feature_weights_x: Optional[list[float]] = None
    feature_weights_y: Optional[list[float]] = None

    # Etap 2.5: z-score standardization statistics and per-target centroid RMSE
    feature_means: Optional[list[float]] = None
    feature_stds: Optional[list[float]] = None
    target_rmse_norm: float = 0.0
    target_rmse_deg: float = 0.0

    # Etap 2.7: quick center-of-gaze offset correction in normalized screen units
    gaze_offset_x: float = 0.0
    gaze_offset_y: float = 0.0

    # Etap 2.8 & 2.9: physical VOR head-motion compensation parameters
    ref_yaw: float = 0.0
    ref_pitch: float = 0.0
    screen_fov_deg_x: float = 50.0
    screen_fov_deg_y: float = 30.0
    head_comp_gain: float = 0.85
    head_comp_gain_x: Optional[float] = None
    head_comp_gain_y: Optional[float] = None
    vor_calibrated: bool = False

    def effective_head_comp_gain_x(self) -> float:
        """Return active horizontal (yaw) VOR gain, falling back to ``head_comp_gain``."""
        val = self.head_comp_gain_x if self.head_comp_gain_x is not None else self.head_comp_gain
        return max(0.0, min(4.5, float(val)))

    def effective_head_comp_gain_y(self) -> float:
        """Return active vertical (pitch) VOR gain, falling back to ``head_comp_gain``."""
        val = self.head_comp_gain_y if self.head_comp_gain_y is not None else self.head_comp_gain
        return max(0.0, min(4.5, float(val)))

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
            "model_type": str(self.model_type),
            "calibration_mode": str(self.calibration_mode),
            "feature_weights_x": (
                [float(v) for v in self.feature_weights_x]
                if self.feature_weights_x is not None
                else None
            ),
            "feature_weights_y": (
                [float(v) for v in self.feature_weights_y]
                if self.feature_weights_y is not None
                else None
            ),
            "feature_means": (
                [float(v) for v in self.feature_means]
                if self.feature_means is not None
                else None
            ),
            "feature_stds": (
                [float(v) for v in self.feature_stds]
                if self.feature_stds is not None
                else None
            ),
            "target_rmse_norm": float(self.target_rmse_norm),
            "target_rmse_deg": float(self.target_rmse_deg),
            "gaze_offset_x": float(self.gaze_offset_x),
            "gaze_offset_y": float(self.gaze_offset_y),
            "ref_yaw": float(self.ref_yaw),
            "ref_pitch": float(self.ref_pitch),
            "screen_fov_deg_x": float(self.screen_fov_deg_x),
            "screen_fov_deg_y": float(self.screen_fov_deg_y),
            "head_comp_gain": float(self.head_comp_gain),
            "head_comp_gain_x": (
                float(self.head_comp_gain_x) if self.head_comp_gain_x is not None else None
            ),
            "head_comp_gain_y": (
                float(self.head_comp_gain_y) if self.head_comp_gain_y is not None else None
            ),
            "vor_calibrated": bool(self.vor_calibrated),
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

        def _float_list(key: str) -> Optional[list[float]]:
            raw = data.get(key)
            if not isinstance(raw, list):
                return None
            try:
                return [float(v) for v in raw]
            except (TypeError, ValueError):
                return None

        model_type = str(data.get("model_type", defaults.model_type)).strip().lower()
        if model_type not in VALID_CALIBRATION_MODELS:
            model_type = defaults.model_type

        calibration_mode = str(
            data.get("calibration_mode", defaults.calibration_mode)
        ).strip().lower()
        if calibration_mode not in VALID_CALIBRATION_MODES:
            calibration_mode = defaults.calibration_mode

        weights_x = _float_list("feature_weights_x")
        weights_y = _float_list("feature_weights_y")
        means = _float_list("feature_means")
        stds = _float_list("feature_stds")

        def _opt_gain(key: str) -> Optional[float]:
            raw = data.get(key)
            if raw is None:
                return None
            try:
                return max(0.0, min(4.5, float(raw)))
            except (TypeError, ValueError):
                return None

        base_gain = max(0.0, min(4.5, _float("head_comp_gain", defaults.head_comp_gain)))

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
            model_type=model_type,
            calibration_mode=calibration_mode,
            feature_weights_x=weights_x,
            feature_weights_y=weights_y,
            feature_means=means,
            feature_stds=stds,
            target_rmse_norm=max(0.0, _float("target_rmse_norm", defaults.target_rmse_norm)),
            target_rmse_deg=max(0.0, _float("target_rmse_deg", defaults.target_rmse_deg)),
            gaze_offset_x=_float("gaze_offset_x", defaults.gaze_offset_x),
            gaze_offset_y=_float("gaze_offset_y", defaults.gaze_offset_y),
            ref_yaw=_float("ref_yaw", defaults.ref_yaw),
            ref_pitch=_float("ref_pitch", defaults.ref_pitch),
            screen_fov_deg_x=max(10.0, _float("screen_fov_deg_x", defaults.screen_fov_deg_x)),
            screen_fov_deg_y=max(10.0, _float("screen_fov_deg_y", defaults.screen_fov_deg_y)),
            head_comp_gain=base_gain,
            head_comp_gain_x=_opt_gain("head_comp_gain_x"),
            head_comp_gain_y=_opt_gain("head_comp_gain_y"),
            vor_calibrated=bool(data.get("vor_calibrated", defaults.vor_calibrated)),
        )

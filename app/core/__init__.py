"""Core data models, filtering, response curves, 3D head pose geometry, and gaze calibration math."""

from app.core.calibration_math import (
    CALIBRATION_TARGETS_5PT,
    CALIBRATION_TARGETS_9PT,
    LOOCV_RIDGE_CANDIDATES,
    apply_gaze_calibration,
    apply_recenter_offsets,
    compute_recenter_offsets,
    fit_gaze_calibration,
    fit_vor_head_gains,
    get_calibration_targets,
    reject_outliers_mad,
    trim_saccade_samples,
)
from app.core.curves import apply_curve, apply_pose_curves, compute_gaze_assist_angles
from app.core.filters import (
    GazeFixationFilter,
    OneEuroFilter,
    PoseFilterBank,
    create_gaze_screen_filter,
)
from app.core.head_pose_math import (
    CANONICAL_FACE_MODEL_3D,
    CORE_PNP_LANDMARK_IDS,
    EXTENDED_PNP_LANDMARK_IDS,
    apply_camera_mount_compensation,
    build_camera_matrix,
    compute_iris_gaze_features,
    decompose_facial_matrix,
    euler_to_rotation_matrix,
    rotation_matrix_to_euler,
    solve_head_pose_pnp,
)
from app.core.models import (
    VALID_CALIBRATION_MODELS,
    VALID_CALIBRATION_MODES,
    CalibrationProfile,
    Pose6DoF,
    TrackingFrame,
)
from app.core.privacy import SmartBlurController

__all__ = [
    "CALIBRATION_TARGETS_5PT",
    "CALIBRATION_TARGETS_9PT",
    "CANONICAL_FACE_MODEL_3D",
    "CORE_PNP_LANDMARK_IDS",
    "CalibrationProfile",
    "EXTENDED_PNP_LANDMARK_IDS",
    "GazeFixationFilter",
    "LOOCV_RIDGE_CANDIDATES",
    "OneEuroFilter",
    "Pose6DoF",
    "PoseFilterBank",
    "SmartBlurController",
    "TrackingFrame",
    "VALID_CALIBRATION_MODELS",
    "VALID_CALIBRATION_MODES",
    "apply_camera_mount_compensation",
    "apply_curve",
    "apply_gaze_calibration",
    "apply_pose_curves",
    "apply_recenter_offsets",
    "build_camera_matrix",
    "compute_gaze_assist_angles",
    "compute_iris_gaze_features",
    "compute_recenter_offsets",
    "create_gaze_screen_filter",
    "decompose_facial_matrix",
    "euler_to_rotation_matrix",
    "fit_gaze_calibration",
    "fit_vor_head_gains",
    "get_calibration_targets",
    "reject_outliers_mad",
    "rotation_matrix_to_euler",
    "solve_head_pose_pnp",
    "trim_saccade_samples",
]

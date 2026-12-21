"""3D head pose estimation (MediaPipe 4x4 matrix & OpenCV solvePnP), mount compensation, and iris gaze geometry.

Coordinate convention (unified with ``app/core/models.py``):
- OpenCV camera frame: ``+X_c`` right in image, ``+Y_c`` down in image, ``+Z_c`` away from camera.
- Canonical 3D face model (cm) uses the camera-aligned head frame at neutral pose
  (``R = I_3``, nose tip at ``(0, 0, 0)``, deeper facial structures at ``+Z > 0``):
  - ``+x_cm = +tvec[0]`` (right)
  - ``+y_cm = -tvec[1]`` (up)
  - ``+z_cm = +tvec[2]`` (distance away from camera)
  - ``R = R_z(+roll) @ R_y(-yaw) @ R_x(-pitch)`` so that:
    - ``+yaw`` turns the head to look right,
    - ``+pitch`` tilts the head to look up,
    - ``+roll`` tilts the head clockwise (right ear down).
- Iris gaze features use screen-space Y-down convention (``+x`` right, ``+y`` down).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence, Union

import cv2
import numpy as np

from app.core.models import Pose6DoF

# Canonical 3D human face landmarks in centimeters (camera-aligned head frame, nose tip at origin).
# MediaPipe FaceLandmarker indices (viewer's perspective on image):
#   1: nose tip
# 152: chin
#  33: image-left eye outer corner
# 263: image-right eye outer corner
#  61: image-left mouth corner
# 291: image-right mouth corner
# 168: nose bridge / glabella
#  10: forehead center
CANONICAL_FACE_MODEL_3D: dict[int, tuple[float, float, float]] = {
    1: (0.0, 0.0, 0.0),
    152: (0.0, 6.3, 1.8),
    33: (-4.3, -3.2, 3.0),
    263: (4.3, -3.2, 3.0),
    61: (-2.8, 3.1, 2.5),
    291: (2.8, 3.1, 2.5),
    168: (0.0, -3.4, 1.2),
    10: (0.0, -9.2, 3.2),
}

CORE_PNP_LANDMARK_IDS: tuple[int, ...] = (1, 152, 33, 263, 61, 291)
EXTENDED_PNP_LANDMARK_IDS: tuple[int, ...] = (1, 152, 33, 263, 61, 291, 168, 10)

# MediaPipe 478-landmark eye & iris indices (viewer's perspective)
LEFT_EYE_OUTER: int = 33
LEFT_EYE_INNER: int = 133
LEFT_EYE_TOP: int = 159
LEFT_EYE_BOTTOM: int = 145
LEFT_IRIS_CENTER: int = 468

RIGHT_EYE_INNER: int = 362
RIGHT_EYE_OUTER: int = 263
RIGHT_EYE_TOP: int = 386
RIGHT_EYE_BOTTOM: int = 374
RIGHT_IRIS_CENTER: int = 473

BLINK_BLENDSHAPE_THRESHOLD: float = 0.45
BLINK_EAR_THRESHOLD: float = 0.18
EYE_GAZE_MAX_X_DEG: float = 35.0
EYE_GAZE_MAX_Y_DEG: float = 25.0

_GAZE_BLENDSHAPE_NAMES: tuple[str, ...] = (
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "eyeLookInRight",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
)

# OpenGL (+X right, +Y up, -Z forward) <-> OpenCV (+X right, +Y down, +Z forward) axis flip
_OPENGL_TO_OPENCV_FLIP: np.ndarray = np.diag([1.0, -1.0, -1.0])

# Camera mount baseline offsets relative to screen center:
# (x_offset_cm, y_offset_cm, yaw_offset_deg, pitch_offset_deg)
_CAMERA_MOUNT_OFFSETS: dict[str, tuple[float, float, float, float]] = {
    "top": (0.0, 12.0, 0.0, 5.0),
    "bottom": (0.0, -12.0, 0.0, -5.0),
    "left": (-15.0, 0.0, -10.0, 0.0),
    "right": (15.0, 0.0, 10.0, 0.0),
}


def build_camera_matrix(
    frame_w: int,
    frame_h: int,
    fov_deg: float = 60.0,
) -> np.ndarray:
    """Construct an approximate 3x3 pinhole camera intrinsic matrix from horizontal FOV."""
    w = max(1.0, float(frame_w))
    h = max(1.0, float(frame_h))
    fov = max(10.0, min(150.0, float(fov_deg)))
    focal = (w * 0.5) / math.tan(math.radians(fov * 0.5))
    return np.array(
        [
            [focal, 0.0, w * 0.5],
            [0.0, focal, h * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def euler_to_rotation_matrix(
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
) -> np.ndarray:
    """Build 3x3 rotation matrix ``R = R_z(+roll) @ R_y(-yaw) @ R_x(-pitch)``."""
    psi = math.radians(float(roll_deg))
    theta = -math.radians(float(yaw_deg))
    phi = -math.radians(float(pitch_deg))

    cz, sz = math.cos(psi), math.sin(psi)
    cy, sy = math.cos(theta), math.sin(theta)
    cx, sx = math.cos(phi), math.sin(phi)

    r_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    r_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    r_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    return r_z @ r_y @ r_x


def rotation_matrix_to_euler(rot_mat: np.ndarray) -> tuple[float, float, float]:
    """Extract ``(yaw_deg, pitch_deg, roll_deg)`` stably from ``R = R_z(+roll) @ R_y(-yaw) @ R_x(-pitch)``.

    Continuous around neutral frontal pose ``R = I`` (no ``+-180°`` discontinuity).
    """
    r = np.asarray(rot_mat, dtype=np.float64)
    sin_theta = max(-1.0, min(1.0, float(-r[2, 0])))
    theta = math.asin(sin_theta)
    cos_theta = math.cos(theta)

    if abs(cos_theta) > 1e-6:
        phi = math.atan2(float(r[2, 1]), float(r[2, 2]))
        psi = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:
        # Gimbal lock near +-90 deg yaw
        phi = math.atan2(float(-r[1, 2]), float(r[1, 1]))
        psi = 0.0

    yaw_deg = -math.degrees(theta)
    pitch_deg = -math.degrees(phi)
    roll_deg = math.degrees(psi)
    return (yaw_deg, pitch_deg, roll_deg)


def decompose_facial_matrix(
    matrix_4x4: Any,
) -> Optional[tuple[float, float, float, float, float, float]]:
    """Convert MediaPipe 4x4 facial transformation matrix (OpenGL) to unified 6DoF pose.

    MediaPipe outputs a 4x4 homogeneous transform in OpenGL coordinates
    (``+X`` right, ``+Y`` up, ``-Z`` into scene / depth). Converts to unified
    ``(x_cm, y_cm, z_cm, yaw_deg, pitch_deg, roll_deg)`` where ``+x`` right,
    ``+y`` up, ``+z`` distance away from camera, ``+yaw`` turn right,
    ``+pitch`` look up, ``+roll`` clockwise (right ear down).
    Returns ``None`` if the input shape is invalid, non-finite, or degenerate.
    """
    if matrix_4x4 is None:
        return None
    try:
        mat = np.asarray(matrix_4x4, dtype=np.float64)
    except (TypeError, ValueError):
        return None

    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        return None

    rot_gl = mat[:3, :3]
    det = float(np.linalg.det(rot_gl))
    if not math.isfinite(det) or abs(det - 1.0) > 0.25:
        return None

    rot_cv = _OPENGL_TO_OPENCV_FLIP @ rot_gl @ _OPENGL_TO_OPENCV_FLIP
    yaw_deg, pitch_deg, roll_deg = rotation_matrix_to_euler(rot_cv)

    x_cm = float(mat[0, 3])
    y_cm = float(mat[1, 3])
    z_cm = float(abs(mat[2, 3]))

    if not all(math.isfinite(v) for v in (x_cm, y_cm, z_cm, yaw_deg, pitch_deg, roll_deg)):
        return None

    return (x_cm, y_cm, z_cm, yaw_deg, pitch_deg, roll_deg)


def _extract_xy(point: Any) -> tuple[float, float]:
    if hasattr(point, "x") and hasattr(point, "y"):
        return (float(point.x), float(point.y))
    return (float(point[0]), float(point[1]))


def _lookup_landmark(
    landmarks: Union[Mapping[int, Any], Sequence[Any], np.ndarray],
    idx: int,
) -> Optional[tuple[float, float]]:
    if isinstance(landmarks, Mapping):
        if idx not in landmarks:
            return None
        return _extract_xy(landmarks[idx])
    if idx < 0 or idx >= len(landmarks):
        return None
    return _extract_xy(landmarks[idx])


def solve_head_pose_pnp(
    landmarks_px: Union[Mapping[int, Any], Sequence[Any], np.ndarray],
    frame_w: int,
    frame_h: int,
    fov_deg: float = 60.0,
) -> tuple[float, float, float, float, float, float]:
    """Estimate 6DoF head pose ``(x_cm, y_cm, z_cm, yaw_deg, pitch_deg, roll_deg)`` via ``cv2.solvePnP``.

    Parameters
    ----------
    landmarks_px:
        Either a mapping ``{landmark_id: (u_px, v_px)}`` containing at least 4 canonical
        IDs from ``CANONICAL_FACE_MODEL_3D``, or a full MediaPipe landmark sequence/array
        in pixel coordinates.
    frame_w, frame_h:
        Image dimensions in pixels.
    fov_deg:
        Assumed horizontal camera field of view in degrees (default ``60.0``).
    """
    obj_pts: list[tuple[float, float, float]] = []
    img_pts: list[tuple[float, float]] = []

    for lm_id in EXTENDED_PNP_LANDMARK_IDS:
        pt = _lookup_landmark(landmarks_px, lm_id)
        if pt is not None:
            obj_pts.append(CANONICAL_FACE_MODEL_3D[lm_id])
            img_pts.append(pt)

    if len(obj_pts) < 4:
        raise ValueError(
            f"solve_head_pose_pnp requires at least 4 canonical landmarks, got {len(obj_pts)}"
        )

    object_points = np.asarray(obj_pts, dtype=np.float64)
    image_points = np.asarray(img_pts, dtype=np.float64)
    camera_matrix = build_camera_matrix(frame_w, frame_h, fov_deg=fov_deg)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    def _reproj_rmse(rv: np.ndarray, tv: np.ndarray) -> float:
        proj, _ = cv2.projectPoints(object_points, rv, tv, camera_matrix, dist_coeffs)
        diff = proj.reshape(-1, 2) - image_points
        return float(math.sqrt(float(np.mean(np.sum(diff * diff, axis=1)))))

    # Seed in front of camera at neutral frontal orientation to avoid flipped-Z local minima
    rvec_init = np.zeros((3, 1), dtype=np.float64)
    tvec_init = np.array([[0.0], [0.0], [55.0]], dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        rvec=rvec_init.copy(),
        tvec=tvec_init.copy(),
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    valid_iter = bool(
        success
        and np.all(np.isfinite(rvec))
        and np.all(np.isfinite(tvec))
        and float(tvec[2, 0]) > 1.0
    )
    iter_err = _reproj_rmse(rvec, tvec) if valid_iter else float("inf")

    if (not valid_iter) or iter_err > 5.0:
        epnp_ok, rvec_epnp, tvec_epnp = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if (
            epnp_ok
            and np.all(np.isfinite(rvec_epnp))
            and np.all(np.isfinite(tvec_epnp))
            and float(tvec_epnp[2, 0]) > 1.0
        ):
            ref_ok, rvec_ref, tvec_ref = cv2.solvePnP(
                object_points,
                image_points,
                camera_matrix,
                dist_coeffs,
                rvec=rvec_epnp,
                tvec=tvec_epnp,
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if (
                ref_ok
                and np.all(np.isfinite(rvec_ref))
                and np.all(np.isfinite(tvec_ref))
                and float(tvec_ref[2, 0]) > 1.0
            ):
                cand_rvec, cand_tvec = rvec_ref, tvec_ref
            else:
                cand_rvec, cand_tvec = rvec_epnp, tvec_epnp

            if _reproj_rmse(cand_rvec, cand_tvec) < iter_err:
                rvec, tvec = cand_rvec, cand_tvec
                valid_iter = True

    if not valid_iter:
        return (0.0, 0.0, 55.0, 0.0, 0.0, 0.0)

    rot_mat, _ = cv2.Rodrigues(rvec)
    yaw_deg, pitch_deg, roll_deg = rotation_matrix_to_euler(rot_mat)

    x_cm = float(tvec[0, 0])
    y_cm = float(-tvec[1, 0])
    z_cm = float(tvec[2, 0])

    return (x_cm, y_cm, z_cm, yaw_deg, pitch_deg, roll_deg)


def apply_camera_mount_compensation(
    pose: Pose6DoF,
    camera_position: str = "top",
    camera_tilt_deg: float = 0.0,
) -> Pose6DoF:
    """Compensate 6DoF head pose for physical webcam mounting position and vertical tilt.

    - ``camera_position``: ``"top"``, ``"bottom"``, ``"left"``, or ``"right"``.
    - ``camera_tilt_deg``: camera pitch tilt in degrees (``+`` camera tilted upward,
      ``-`` camera tilted downward).
    """
    if not pose.face_detected:
        return pose.copy()

    pos_key = (camera_position or "top").strip().lower()
    x_off, y_off, yaw_off, pitch_off = _CAMERA_MOUNT_OFFSETS.get(
        pos_key, _CAMERA_MOUNT_OFFSETS["top"]
    )
    tilt_deg = float(camera_tilt_deg)
    tilt_rad = math.radians(tilt_deg)
    cos_t = math.cos(tilt_rad)
    sin_t = math.sin(tilt_rad)

    x_comp = float(pose.x) + x_off
    y_comp = float(pose.y) * cos_t + float(pose.z) * sin_t + y_off
    z_comp = -float(pose.y) * sin_t + float(pose.z) * cos_t
    yaw_comp = float(pose.yaw) + yaw_off
    pitch_comp = float(pose.pitch) + pitch_off + tilt_deg

    return pose.with_axes(
        x=x_comp,
        y=y_comp,
        z=z_comp,
        yaw=yaw_comp,
        pitch=pitch_comp,
    )


def _extract_blendshape_score(blendshapes: Any, name: str) -> Optional[float]:
    if blendshapes is None:
        return None
    if isinstance(blendshapes, Mapping):
        val = blendshapes.get(name)
        return float(val) if val is not None else None
    if isinstance(blendshapes, Sequence):
        for item in blendshapes:
            cat_name = getattr(item, "category_name", None)
            if cat_name == name:
                return float(getattr(item, "score", 0.0))
    return None


def _compute_single_eye_ratio(
    p_left: tuple[float, float],
    p_right: tuple[float, float],
    p_top: tuple[float, float],
    p_bottom: tuple[float, float],
    p_iris: tuple[float, float],
) -> tuple[tuple[float, float], float]:
    """Compute roll- and eyelid-droop-invariant iris ratio ``(rx, ry)`` in ``[-1..1]`` and EAR.

    Both ``rx`` and ``ry`` are anchored to the rigid eye-corner midpoint ``(ch_x, ch_y)``
    and normalized by rigid inter-canthal width ``eye_w`` (``0.5 * eye_w`` horizontally,
    ``0.25 * eye_w`` vertically) so upper-eyelid droop during downward gaze never cancels
    or distorts vertical eye displacement. ``ear = eye_h / eye_w`` is still computed for
    blink detection.
    """
    ux = p_right[0] - p_left[0]
    uy = p_right[1] - p_left[1]
    eye_w = math.hypot(ux, uy)
    if eye_w < 1e-6:
        return ((0.0, 0.0), 0.0)

    u_hat_x = ux / eye_w
    u_hat_y = uy / eye_w
    # Perpendicular screen-down unit vector (for u_hat=(1, 0), v_hat=(0, 1))
    v_hat_x = -u_hat_y
    v_hat_y = u_hat_x

    eye_h = abs((p_bottom[0] - p_top[0]) * v_hat_x + (p_bottom[1] - p_top[1]) * v_hat_y)
    ear = eye_h / eye_w

    ch_x = 0.5 * (p_left[0] + p_right[0])
    ch_y = 0.5 * (p_left[1] + p_right[1])

    dx = (p_iris[0] - ch_x) * u_hat_x + (p_iris[1] - ch_y) * u_hat_y
    dy = (p_iris[0] - ch_x) * v_hat_x + (p_iris[1] - ch_y) * v_hat_y

    rx = max(-1.0, min(1.0, dx / (0.5 * eye_w)))
    ry = max(-1.0, min(1.0, dy / (0.25 * eye_w)))

    return ((float(rx), float(ry)), float(ear))


def compute_iris_gaze_features(
    landmarks_norm: Union[Mapping[int, Any], Sequence[Any], np.ndarray],
    blendshapes: Any = None,
) -> dict[str, Any]:
    """Extract normalized iris ratios, neural blendshape gaze, blink state, and eye gaze angles.

    Accepts ``landmarks_norm`` as a dict ``{idx: (x, y)}``, sequence of ``(x, y[, z])``,
    or MediaPipe ``NormalizedLandmark`` list. Returns:
    - ``left_eye_ratio``, ``right_eye_ratio``: ``(rx, ry)`` in ``[-1..1]`` (``+x`` right, ``+y`` down)
    - ``left_ear``, ``right_ear``: Eye Aspect Ratios
    - ``is_blinking``: ``True`` if blink blendshape ``> 0.45`` or EAR ``< 0.18``
    - ``blend_gaze_x``, ``blend_gaze_y``: neural gaze blendshape channels in ``[-1..1]``
    - ``has_gaze_blendshapes``: whether ``eyeLook*`` blendshapes were available
    - ``eye_gaze_x_deg``, ``eye_gaze_y_deg``: fused (or pure geometric) eye gaze angles (``+x`` right, ``+y`` down)
    - ``left_iris_norm``, ``right_iris_norm``: normalized iris center coordinates
    """
    required_left = (LEFT_EYE_OUTER, LEFT_EYE_INNER, LEFT_EYE_TOP, LEFT_EYE_BOTTOM, LEFT_IRIS_CENTER)
    required_right = (RIGHT_EYE_INNER, RIGHT_EYE_OUTER, RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_IRIS_CENTER)

    l_pts = [_lookup_landmark(landmarks_norm, idx) for idx in required_left]
    r_pts = [_lookup_landmark(landmarks_norm, idx) for idx in required_right]

    if any(p is None for p in l_pts) or any(p is None for p in r_pts):
        raise ValueError(
            "compute_iris_gaze_features requires MediaPipe eye and iris landmarks "
            "(33, 133, 159, 145, 468 and 362, 263, 386, 374, 473)"
        )

    l_outer, l_inner, l_top, l_bottom, l_iris = l_pts  # type: ignore[misc]
    r_inner, r_outer, r_top, r_bottom, r_iris = r_pts  # type: ignore[misc]

    left_ratio, left_ear = _compute_single_eye_ratio(l_outer, l_inner, l_top, l_bottom, l_iris)
    right_ratio, right_ear = _compute_single_eye_ratio(r_inner, r_outer, r_top, r_bottom, r_iris)

    blink_left = _extract_blendshape_score(blendshapes, "eyeBlinkLeft")
    blink_right = _extract_blendshape_score(blendshapes, "eyeBlinkRight")

    blink_from_blendshapes = (
        (blink_left is not None and blink_left > BLINK_BLENDSHAPE_THRESHOLD)
        or (blink_right is not None and blink_right > BLINK_BLENDSHAPE_THRESHOLD)
    )
    avg_ear = 0.5 * (left_ear + right_ear)
    blink_from_ear = avg_ear < BLINK_EAR_THRESHOLD
    is_blinking = bool(blink_from_blendshapes or blink_from_ear)

    # Extract neural gaze blendshapes (eyeLook*) when available
    raw_gaze_bs = {
        name: _extract_blendshape_score(blendshapes, name) for name in _GAZE_BLENDSHAPE_NAMES
    }
    has_gaze_blendshapes = any(val is not None for val in raw_gaze_bs.values())

    avg_rx = 0.5 * (left_ratio[0] + right_ratio[0])
    avg_ry = 0.5 * (left_ratio[1] + right_ratio[1])

    geom_gaze_x_deg = float(avg_rx * EYE_GAZE_MAX_X_DEG)
    geom_gaze_y_deg = float(avg_ry * EYE_GAZE_MAX_Y_DEG)

    if has_gaze_blendshapes:
        in_l = raw_gaze_bs["eyeLookInLeft"] or 0.0
        out_l = raw_gaze_bs["eyeLookOutLeft"] or 0.0
        in_r = raw_gaze_bs["eyeLookInRight"] or 0.0
        out_r = raw_gaze_bs["eyeLookOutRight"] or 0.0
        up_l = raw_gaze_bs["eyeLookUpLeft"] or 0.0
        up_r = raw_gaze_bs["eyeLookUpRight"] or 0.0
        down_l = raw_gaze_bs["eyeLookDownLeft"] or 0.0
        down_r = raw_gaze_bs["eyeLookDownRight"] or 0.0

        blend_gaze_x = max(-1.0, min(1.0, 0.5 * ((in_r - out_r) + (out_l - in_l))))
        blend_gaze_y = max(-1.0, min(1.0, 0.5 * ((down_l - up_l) + (down_r - up_r))))

        eye_gaze_x_deg = float(
            0.60 * geom_gaze_x_deg + 0.40 * blend_gaze_x * EYE_GAZE_MAX_X_DEG
        )
        eye_gaze_y_deg = float(
            0.35 * geom_gaze_y_deg + 0.65 * blend_gaze_y * EYE_GAZE_MAX_Y_DEG
        )
    else:
        blend_gaze_x = 0.0
        blend_gaze_y = 0.0
        eye_gaze_x_deg = geom_gaze_x_deg
        eye_gaze_y_deg = geom_gaze_y_deg

    return {
        "left_eye_ratio": left_ratio,
        "right_eye_ratio": right_ratio,
        "left_ear": float(left_ear),
        "right_ear": float(right_ear),
        "is_blinking": is_blinking,
        "blend_gaze_x": float(blend_gaze_x),
        "blend_gaze_y": float(blend_gaze_y),
        "has_gaze_blendshapes": bool(has_gaze_blendshapes),
        "eye_gaze_x_deg": eye_gaze_x_deg,
        "eye_gaze_y_deg": eye_gaze_y_deg,
        "left_iris_norm": (float(l_iris[0]), float(l_iris[1])),
        "right_iris_norm": (float(r_iris[0]), float(r_iris[1])),
    }

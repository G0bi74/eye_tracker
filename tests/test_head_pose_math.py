"""Unit tests for 3D head pose solvePnP, camera mount compensation, and iris gaze math."""

from __future__ import annotations

import math
from types import SimpleNamespace
import unittest

import numpy as np

from app.core.head_pose_math import (
    CANONICAL_FACE_MODEL_3D,
    EXTENDED_PNP_LANDMARK_IDS,
    LEFT_EYE_BOTTOM,
    LEFT_EYE_INNER,
    LEFT_EYE_OUTER,
    LEFT_EYE_TOP,
    LEFT_IRIS_CENTER,
    RIGHT_EYE_BOTTOM,
    RIGHT_EYE_INNER,
    RIGHT_EYE_OUTER,
    RIGHT_EYE_TOP,
    RIGHT_IRIS_CENTER,
    apply_camera_mount_compensation,
    build_camera_matrix,
    compute_iris_gaze_features,
    decompose_facial_matrix,
    euler_to_rotation_matrix,
    solve_head_pose_pnp,
)
from app.core.models import Pose6DoF


def _project_canonical_face(
    x_cm: float,
    y_cm: float,
    z_cm: float,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    frame_w: int = 640,
    frame_h: int = 480,
    fov_deg: float = 60.0,
) -> dict[int, tuple[float, float]]:
    """Independently project CANONICAL_FACE_MODEL_3D through a pinhole camera.

    OpenCV camera frame: +X right, +Y down, +Z forward away from camera.
    Unified head pose convention:
      +x right -> tvec_x = +x_cm
      +y up    -> tvec_y = -y_cm
      +z away  -> tvec_z = +z_cm
      +yaw right, +pitch up, +roll clockwise -> R = Rz(+roll) @ Ry(-yaw) @ Rx(-pitch)
    """
    psi = math.radians(roll_deg)
    theta = -math.radians(yaw_deg)
    phi = -math.radians(pitch_deg)

    rz = np.array(
        [[math.cos(psi), -math.sin(psi), 0.0], [math.sin(psi), math.cos(psi), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    ry = np.array(
        [[math.cos(theta), 0.0, math.sin(theta)], [0.0, 1.0, 0.0], [-math.sin(theta), 0.0, math.cos(theta)]],
        dtype=np.float64,
    )
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(phi), -math.sin(phi)], [0.0, math.sin(phi), math.cos(phi)]],
        dtype=np.float64,
    )
    rot = rz @ ry @ rx
    tvec = np.array([x_cm, -y_cm, z_cm], dtype=np.float64)
    cam_mat = build_camera_matrix(frame_w, frame_h, fov_deg=fov_deg)

    projected: dict[int, tuple[float, float]] = {}
    for lm_id in EXTENDED_PNP_LANDMARK_IDS:
        p_obj = np.asarray(CANONICAL_FACE_MODEL_3D[lm_id], dtype=np.float64)
        p_cam = rot @ p_obj + tvec
        uvw = cam_mat @ p_cam
        u = float(uvw[0] / uvw[2])
        v = float(uvw[1] / uvw[2])
        projected[lm_id] = (u, v)
    return projected


def _make_synthetic_eye_landmarks(
    dx_left: float = 0.0,
    dy_left: float = 0.0,
    dx_right: float = 0.0,
    dy_right: float = 0.0,
    half_height: float = 0.020,
    roll_deg: float = 0.0,
) -> dict[int, tuple[float, float]]:
    """Build synthetic normalized MediaPipe eye + iris landmarks (478-landmark indices)."""
    half_w = 0.050
    base: dict[int, tuple[float, float]] = {
        LEFT_EYE_OUTER: (0.35 - half_w, 0.40),
        LEFT_EYE_INNER: (0.35 + half_w, 0.40),
        LEFT_EYE_TOP: (0.35, 0.40 - half_height),
        LEFT_EYE_BOTTOM: (0.35, 0.40 + half_height),
        LEFT_IRIS_CENTER: (0.35 + dx_left, 0.40 + dy_left),
        RIGHT_EYE_INNER: (0.65 - half_w, 0.40),
        RIGHT_EYE_OUTER: (0.65 + half_w, 0.40),
        RIGHT_EYE_TOP: (0.65, 0.40 - half_height),
        RIGHT_EYE_BOTTOM: (0.65, 0.40 + half_height),
        RIGHT_IRIS_CENTER: (0.65 + dx_right, 0.40 + dy_right),
    }
    if abs(roll_deg) < 1e-9:
        return base

    rad = math.radians(roll_deg)
    c, s = math.cos(rad), math.sin(rad)
    cx, cy = 0.50, 0.40
    rotated: dict[int, tuple[float, float]] = {}
    for idx, (x, y) in base.items():
        rx = x - cx
        ry = y - cy
        rotated[idx] = (cx + rx * c - ry * s, cy + rx * s + ry * c)
    return rotated


class TestSolveHeadPosePnP(unittest.TestCase):
    def test_recovers_yaw_pitch_roll_angles_and_signs(self) -> None:
        cases = [
            # (x, y, z, yaw, pitch, roll)
            (0.0, 0.0, 55.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 55.0, 25.0, 0.0, 0.0),
            (0.0, 0.0, 55.0, -25.0, 0.0, 0.0),
            (0.0, 0.0, 55.0, 0.0, 20.0, 0.0),
            (0.0, 0.0, 55.0, 0.0, -20.0, 0.0),
            (0.0, 0.0, 55.0, 0.0, 0.0, 15.0),
            (0.0, 0.0, 55.0, 0.0, 0.0, -15.0),
            (4.0, -3.0, 60.0, 18.0, -12.0, 10.0),
        ]
        for tx, ty, tz, tyaw, tpitch, troll in cases:
            with self.subTest(pose=(tx, ty, tz, tyaw, tpitch, troll)):
                lms = _project_canonical_face(tx, ty, tz, tyaw, tpitch, troll)
                x, y, z, yaw, pitch, roll = solve_head_pose_pnp(lms, 640, 480, fov_deg=60.0)
                self.assertAlmostEqual(x, tx, delta=1.0)
                self.assertAlmostEqual(y, ty, delta=1.0)
                self.assertAlmostEqual(z, tz, delta=1.5)
                self.assertAlmostEqual(yaw, tyaw, delta=2.0)
                self.assertAlmostEqual(pitch, tpitch, delta=2.0)
                self.assertAlmostEqual(roll, troll, delta=2.0)

    def test_pure_2d_translation_keeps_rotations_near_zero(self) -> None:
        """Critical DoD invariant: translating the face without turning must yield ~0 deg angles."""
        translation_cases = [
            (10.0, 0.0, 55.0),
            (-10.0, 0.0, 55.0),
            (0.0, 8.0, 55.0),
            (0.0, -8.0, 55.0),
            (10.0, -8.0, 60.0),
            (-10.0, 8.0, 50.0),
        ]
        for tx, ty, tz in translation_cases:
            with self.subTest(translation=(tx, ty, tz)):
                lms = _project_canonical_face(tx, ty, tz, 0.0, 0.0, 0.0)
                x, y, z, yaw, pitch, roll = solve_head_pose_pnp(lms, 640, 480, fov_deg=60.0)
                self.assertAlmostEqual(x, tx, delta=1.0)
                self.assertAlmostEqual(y, ty, delta=1.0)
                self.assertAlmostEqual(z, tz, delta=1.5)
                self.assertAlmostEqual(yaw, 0.0, delta=1.5)
                self.assertAlmostEqual(pitch, 0.0, delta=1.5)
                self.assertAlmostEqual(roll, 0.0, delta=1.5)

    def test_accepts_sequence_landmarks_and_rejects_too_few(self) -> None:
        lms_dict = _project_canonical_face(2.0, 1.0, 55.0, 15.0, -8.0, 5.0)
        seq = [(0.0, 0.0)] * 478
        for idx, pt in lms_dict.items():
            seq[idx] = pt

        x, y, z, yaw, pitch, roll = solve_head_pose_pnp(seq, 640, 480, fov_deg=60.0)
        self.assertAlmostEqual(yaw, 15.0, delta=2.0)
        self.assertAlmostEqual(pitch, -8.0, delta=2.0)
        self.assertAlmostEqual(roll, 5.0, delta=2.0)
        self.assertAlmostEqual(x, 2.0, delta=1.0)
        self.assertAlmostEqual(y, 1.0, delta=1.0)
        self.assertAlmostEqual(z, 55.0, delta=1.5)

        with self.assertRaises(ValueError):
            solve_head_pose_pnp({1: (320.0, 240.0), 152: (320.0, 300.0)}, 640, 480)


class TestCameraMountCompensation(unittest.TestCase):
    def test_positions_top_bottom_left_right_and_tilt(self) -> None:
        base = Pose6DoF(x=1.0, y=2.0, z=50.0, yaw=3.0, pitch=4.0, roll=5.0, face_detected=True)

        top = apply_camera_mount_compensation(base, camera_position="top", camera_tilt_deg=0.0)
        bottom = apply_camera_mount_compensation(base, camera_position="bottom", camera_tilt_deg=0.0)
        left = apply_camera_mount_compensation(base, camera_position="left", camera_tilt_deg=0.0)
        right = apply_camera_mount_compensation(base, camera_position="right", camera_tilt_deg=0.0)

        self.assertGreater(top.y, base.y)
        self.assertLess(bottom.y, base.y)
        self.assertGreater(top.pitch, bottom.pitch)
        self.assertLess(left.x, base.x)
        self.assertGreater(right.x, base.x)
        self.assertLess(left.yaw, right.yaw)
        self.assertAlmostEqual(top.roll, base.roll, places=9)

        tilted_up = apply_camera_mount_compensation(base, camera_position="top", camera_tilt_deg=15.0)
        tilted_down = apply_camera_mount_compensation(base, camera_position="top", camera_tilt_deg=-15.0)
        self.assertAlmostEqual(tilted_up.pitch - top.pitch, 15.0, places=9)
        self.assertAlmostEqual(tilted_down.pitch - top.pitch, -15.0, places=9)
        self.assertGreater(tilted_up.y, top.y)
        self.assertLess(tilted_down.y, top.y)

    def test_undetected_face_returns_unchanged_copy(self) -> None:
        lost = Pose6DoF(x=1.0, y=2.0, z=50.0, pitch=4.0, face_detected=False)
        out = apply_camera_mount_compensation(lost, camera_position="bottom", camera_tilt_deg=20.0)
        self.assertIsNot(out, lost)
        self.assertEqual((out.x, out.y, out.z, out.pitch), (1.0, 2.0, 50.0, 4.0))


class TestIrisGazeFeatures(unittest.TestCase):
    def test_iris_direction_signs_and_roll_invariance(self) -> None:
        center = compute_iris_gaze_features(_make_synthetic_eye_landmarks())
        self.assertFalse(center["is_blinking"])
        self.assertAlmostEqual(center["left_eye_ratio"][0], 0.0, places=6)
        self.assertAlmostEqual(center["left_eye_ratio"][1], 0.0, places=6)
        self.assertAlmostEqual(center["eye_gaze_x_deg"], 0.0, places=6)
        self.assertAlmostEqual(center["eye_gaze_y_deg"], 0.0, places=6)

        # Look right (+x) -> positive ratio and positive eye_gaze_x_deg
        right = compute_iris_gaze_features(_make_synthetic_eye_landmarks(dx_left=0.025, dx_right=0.025))
        self.assertAlmostEqual(right["left_eye_ratio"][0], 0.5, places=6)
        self.assertAlmostEqual(right["right_eye_ratio"][0], 0.5, places=6)
        self.assertGreater(right["eye_gaze_x_deg"], 0.0)

        # Look left (-x) -> negative ratio and negative eye_gaze_x_deg
        left = compute_iris_gaze_features(_make_synthetic_eye_landmarks(dx_left=-0.025, dx_right=-0.025))
        self.assertAlmostEqual(left["left_eye_ratio"][0], -0.5, places=6)
        self.assertLess(left["eye_gaze_x_deg"], 0.0)

        # Look down (+y) -> positive ratio (0.010 / (0.25 * 0.10) = 0.4) and positive eye_gaze_y_deg
        down = compute_iris_gaze_features(_make_synthetic_eye_landmarks(dy_left=0.010, dy_right=0.010))
        self.assertAlmostEqual(down["left_eye_ratio"][1], 0.4, places=6)
        self.assertGreater(down["eye_gaze_y_deg"], 0.0)

        # Look up (-y) -> negative ratio (-0.4) and negative eye_gaze_y_deg
        up = compute_iris_gaze_features(_make_synthetic_eye_landmarks(dy_left=-0.010, dy_right=-0.010))
        self.assertAlmostEqual(up["left_eye_ratio"][1], -0.4, places=6)
        self.assertLess(up["eye_gaze_y_deg"], 0.0)

        # Roll invariance: rotating whole head/eyes by +20 deg preserves eye_ratio
        rolled = compute_iris_gaze_features(
            _make_synthetic_eye_landmarks(dx_left=0.025, dy_left=0.010, dx_right=0.025, dy_right=0.010, roll_deg=20.0)
        )
        self.assertAlmostEqual(rolled["left_eye_ratio"][0], 0.5, delta=1e-4)
        self.assertAlmostEqual(rolled["left_eye_ratio"][1], 0.4, delta=1e-4)
        self.assertAlmostEqual(rolled["right_eye_ratio"][0], 0.5, delta=1e-4)
        self.assertAlmostEqual(rolled["right_eye_ratio"][1], 0.4, delta=1e-4)

    def test_eyelid_droop_invariance_on_y_axis(self) -> None:
        """Lowering upper eyelid (p_top) with fixed iris & eye corners must NOT alter ry."""
        open_lms = _make_synthetic_eye_landmarks(dy_left=0.010, dy_right=0.010, half_height=0.020)
        drooped_lms = dict(open_lms)
        # Drop upper eyelids substantially (from y=0.380 down to y=0.398), keeping corners & iris fixed
        drooped_lms[LEFT_EYE_TOP] = (0.35, 0.398)
        drooped_lms[RIGHT_EYE_TOP] = (0.65, 0.398)

        feats_open = compute_iris_gaze_features(open_lms)
        feats_droop = compute_iris_gaze_features(drooped_lms)

        self.assertFalse(feats_droop["is_blinking"])
        self.assertAlmostEqual(feats_droop["left_eye_ratio"][1], feats_open["left_eye_ratio"][1], places=6)
        self.assertAlmostEqual(feats_droop["right_eye_ratio"][1], feats_open["right_eye_ratio"][1], places=6)
        self.assertAlmostEqual(feats_droop["left_eye_ratio"][1], 0.4, places=6)
        self.assertAlmostEqual(feats_droop["eye_gaze_y_deg"], feats_open["eye_gaze_y_deg"], places=6)
        self.assertGreater(feats_droop["eye_gaze_y_deg"], 0.0)

        # Moving iris further down under the same drooped eyelid produces a clearly larger +ry
        drooped_lower = dict(drooped_lms)
        drooped_lower[LEFT_IRIS_CENTER] = (0.35, 0.40 + 0.015)
        drooped_lower[RIGHT_IRIS_CENTER] = (0.65, 0.40 + 0.015)
        feats_lower = compute_iris_gaze_features(drooped_lower)
        self.assertGreater(feats_lower["left_eye_ratio"][1], feats_droop["left_eye_ratio"][1])
        self.assertGreater(feats_lower["eye_gaze_y_deg"], feats_droop["eye_gaze_y_deg"])

    def test_gaze_blendshape_fusion_signs_and_weights(self) -> None:
        neutral_lms = _make_synthetic_eye_landmarks()

        no_bs = compute_iris_gaze_features(neutral_lms, blendshapes=None)
        self.assertFalse(no_bs["has_gaze_blendshapes"])
        self.assertEqual(no_bs["blend_gaze_x"], 0.0)
        self.assertEqual(no_bs["blend_gaze_y"], 0.0)

        # Looking right: eyeLookInRight + eyeLookOutLeft -> +blend_gaze_x, +eye_gaze_x_deg
        bs_right = compute_iris_gaze_features(
            neutral_lms,
            blendshapes={"eyeLookInRight": 0.8, "eyeLookOutLeft": 0.8},
        )
        self.assertTrue(bs_right["has_gaze_blendshapes"])
        self.assertAlmostEqual(bs_right["blend_gaze_x"], 0.8, places=6)
        self.assertAlmostEqual(bs_right["blend_gaze_y"], 0.0, places=6)
        self.assertAlmostEqual(bs_right["eye_gaze_x_deg"], 0.40 * 0.8 * 35.0, places=6)

        # Looking left: eyeLookOutRight + eyeLookInLeft -> -blend_gaze_x, -eye_gaze_x_deg
        bs_left = compute_iris_gaze_features(
            neutral_lms,
            blendshapes={"eyeLookOutRight": 0.6, "eyeLookInLeft": 0.6},
        )
        self.assertAlmostEqual(bs_left["blend_gaze_x"], -0.6, places=6)
        self.assertLess(bs_left["eye_gaze_x_deg"], 0.0)

        # Looking down: eyeLookDownLeft + eyeLookDownRight -> +blend_gaze_y, +eye_gaze_y_deg (65% weight)
        bs_down = compute_iris_gaze_features(
            neutral_lms,
            blendshapes={"eyeLookDownLeft": 0.8, "eyeLookDownRight": 0.8},
        )
        self.assertAlmostEqual(bs_down["blend_gaze_y"], 0.8, places=6)
        self.assertAlmostEqual(bs_down["eye_gaze_y_deg"], 0.65 * 0.8 * 25.0, places=6)

        # Looking up: eyeLookUpLeft + eyeLookUpRight -> -blend_gaze_y, -eye_gaze_y_deg
        bs_up = compute_iris_gaze_features(
            neutral_lms,
            blendshapes={"eyeLookUpLeft": 0.7, "eyeLookUpRight": 0.7},
        )
        self.assertAlmostEqual(bs_up["blend_gaze_y"], -0.7, places=6)
        self.assertLess(bs_up["eye_gaze_y_deg"], 0.0)

    def test_blink_detection_blendshapes_and_ear_fallback(self) -> None:
        open_lms = _make_synthetic_eye_landmarks(half_height=0.020)

        # Blendshape dict trigger
        blink_dict = compute_iris_gaze_features(
            open_lms, blendshapes={"eyeBlinkLeft": 0.65, "eyeBlinkRight": 0.10}
        )
        self.assertTrue(blink_dict["is_blinking"])

        # MediaPipe Category-like object list trigger
        cats = [
            SimpleNamespace(category_name="eyeBlinkLeft", score=0.10),
            SimpleNamespace(category_name="eyeBlinkRight", score=0.72),
        ]
        blink_cat = compute_iris_gaze_features(open_lms, blendshapes=cats)
        self.assertTrue(blink_cat["is_blinking"])

        # Low blendshapes + open eye -> not blinking
        no_blink = compute_iris_gaze_features(
            open_lms, blendshapes={"eyeBlinkLeft": 0.05, "eyeBlinkRight": 0.08}
        )
        self.assertFalse(no_blink["is_blinking"])

        # EAR fallback when blendshapes absent and eyelids nearly shut (EAR = 0.01 / 0.10 = 0.10 < 0.18)
        closed_lms = _make_synthetic_eye_landmarks(half_height=0.005)
        blink_ear = compute_iris_gaze_features(closed_lms, blendshapes=None)
        self.assertTrue(blink_ear["is_blinking"])
        self.assertLess(blink_ear["left_ear"], 0.18)


class TestDecomposeFacialMatrix(unittest.TestCase):
    def test_recovers_all_6dof_axes_and_signs(self) -> None:
        flip = np.diag([1.0, -1.0, -1.0])
        cases = [
            (0.0, 0.0, 55.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 55.0, 25.0, 0.0, 0.0),
            (0.0, 0.0, 55.0, -25.0, 0.0, 0.0),
            (0.0, 0.0, 55.0, 0.0, 20.0, 0.0),
            (0.0, 0.0, 55.0, 0.0, -20.0, 0.0),
            (0.0, 0.0, 55.0, 0.0, 0.0, 15.0),
            (0.0, 0.0, 55.0, 0.0, 0.0, -15.0),
            (4.5, -3.2, 62.0, 18.0, -12.0, 9.5),
        ]
        for tx, ty, tz, tyaw, tpitch, troll in cases:
            with self.subTest(pose=(tx, ty, tz, tyaw, tpitch, troll)):
                rot_cv = euler_to_rotation_matrix(tyaw, tpitch, troll)
                rot_gl = flip @ rot_cv @ flip
                mat = np.eye(4, dtype=np.float64)
                mat[:3, :3] = rot_gl
                mat[:3, 3] = [tx, ty, -tz]

                res = decompose_facial_matrix(mat)
                self.assertIsNotNone(res)
                x, y, z, yaw, pitch, roll = res  # type: ignore[misc]
                self.assertAlmostEqual(x, tx, places=6)
                self.assertAlmostEqual(y, ty, places=6)
                self.assertAlmostEqual(z, tz, places=6)
                self.assertAlmostEqual(yaw, tyaw, places=6)
                self.assertAlmostEqual(pitch, tpitch, places=6)
                self.assertAlmostEqual(roll, troll, places=6)

    def test_rejects_invalid_matrices(self) -> None:
        self.assertIsNone(decompose_facial_matrix(None))
        self.assertIsNone(decompose_facial_matrix(np.eye(3)))
        nan_mat = np.eye(4)
        nan_mat[0, 3] = math.nan
        self.assertIsNone(decompose_facial_matrix(nan_mat))
        zero_mat = np.zeros((4, 4))
        self.assertIsNone(decompose_facial_matrix(zero_mat))


if __name__ == "__main__":
    unittest.main()

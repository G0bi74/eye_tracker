"""Thread-safe camera capture, video replay, simulation, and tracking worker.

All ``cv2.VideoCapture`` operations (open, read, release, and enumeration) are
owned exclusively by ``CameraWorker.run()`` on the worker thread. The GUI thread
interacts solely through mutex-protected request methods and Qt signals.
"""

from __future__ import annotations

import contextlib
import math
import sys
import time
from pathlib import Path
from typing import Iterator, Mapping, Optional, Union

import cv2
import numpy as np
from PySide6.QtCore import QMutex, QMutexLocker, QObject, QThread, Signal
from PySide6.QtGui import QImage

from app.config.mechanics_loader import MechanicsConfig, load_mechanics
from app.config.settings_store import AppSettings
from app.core.calibration_math import (
    apply_gaze_calibration,
    apply_recenter_offsets,
    compute_recenter_offsets,
)
from app.core.curves import apply_pose_curves
from app.core.filters import OneEuroFilter, PoseFilterBank
from app.core.head_pose_math import apply_camera_mount_compensation
from app.core.models import Point2DF, Pose6DoF, default_recenter_offsets
from app.tracking.base import BaseTracker
from app.tracking.haar_tracker import HaarFaceTracker
from app.tracking.landmark_tracker import MediaPipeLandmarkTracker

_TRACKER_LABELS: dict[str, str] = {
    "mediapipe": "MediaPipe 3D",
    "haar": "Haar (Zapasowy)",
    "sim": "Symulacja",
}

_PERFORMANCE_PROFILE_CONFIG: dict[str, tuple[int, int, int, int]] = {
    # profile -> (req_width, req_height, default_fps, frame_skip)
    "eco": (640, 480, 30, 2),
    "balanced": (1280, 720, 30, 1),
    "gaming": (1280, 720, 60, 1),
}


def _profile_capture_config(profile: str) -> tuple[int, int, int, int]:
    """Return ``(req_w, req_h, default_fps, frame_skip)`` for a performance profile."""
    key = (profile or "balanced").strip().lower()
    return _PERFORMANCE_PROFILE_CONFIG.get(key, _PERFORMANCE_PROFILE_CONFIG["balanced"])


def _effective_target_fps(settings_fps: int, profile: str) -> int:
    """Resolve effective loop/capture FPS from user setting and performance profile."""
    _, _, profile_fps, _ = _profile_capture_config(profile)
    fps = max(5, int(settings_fps))
    key = (profile or "balanced").strip().lower()
    if key == "gaming":
        return max(fps, profile_fps)
    if key == "eco":
        return min(fps, profile_fps)
    return fps


def _effective_smoothing(settings: AppSettings) -> float:
    """Compute effective 1-Euro filter smoothing (halved in Low Latency mode)."""
    base = max(0.0, min(1.0, float(settings.smoothing)))
    return max(0.0, base * 0.5) if settings.low_latency_mode else base


def tracker_display_label(backend_id: str) -> str:
    """Return a user-facing Polish label for a tracker backend identifier."""
    key = (backend_id or "").strip().lower()
    return _TRACKER_LABELS.get(key, backend_id or "Nieznany")


def create_tracker(
    backend: str = "mediapipe",
    model_path: Optional[Union[str, Path]] = None,
    allow_download: bool = False,
) -> tuple[BaseTracker, str]:
    """Instantiate the requested tracker backend with graceful fallback to ``HaarFaceTracker``.

    Returns ``(tracker_instance, active_backend_id)`` where ``active_backend_id`` is
    ``"mediapipe"`` or ``"haar"``.
    """
    requested = (backend or "mediapipe").strip().lower()
    if requested == "mediapipe":
        try:
            tracker = MediaPipeLandmarkTracker(
                model_path=model_path,
                running_mode="video",
                allow_download=allow_download,
            )
            return tracker, "mediapipe"
        except Exception:
            return HaarFaceTracker(), "haar"

    return HaarFaceTracker(), "haar"


@contextlib.contextmanager
def _suppress_cv_probe_warnings() -> Iterator[None]:
    """Temporarily lower OpenCV log verbosity while probing camera indices."""
    cv_logging = getattr(getattr(cv2, "utils", None), "logging", None)
    if (
        cv_logging is not None
        and hasattr(cv_logging, "getLogLevel")
        and hasattr(cv_logging, "setLogLevel")
    ):
        prev_level = None
        try:
            prev_level = cv_logging.getLogLevel()
            silent_level = getattr(cv_logging, "LOG_LEVEL_SILENT", 0)
            cv_logging.setLogLevel(silent_level)
        except Exception:
            prev_level = None
        try:
            yield
        finally:
            if prev_level is not None:
                try:
                    cv_logging.setLogLevel(prev_level)
                except Exception:
                    pass
    else:
        yield


def _open_capture_device(
    index: int,
    allow_msmf_fallback: bool = True,
) -> Optional[cv2.VideoCapture]:
    """Open a physical camera index using clean platform-specific backends.

    On Windows, uses ``cv2.CAP_DSHOW`` with optional fallback to ``cv2.CAP_MSMF``
    and never falls back to ``CAP_ANY`` (avoiding ``obsensor_uvc_stream_channel``
    out-of-range exceptions during startup and enumeration).
    """
    if sys.platform == "win32":
        backends: list[int] = [cv2.CAP_DSHOW]
        if allow_msmf_fallback:
            backends.append(cv2.CAP_MSMF)
        for backend in backends:
            cap: Optional[cv2.VideoCapture] = None
            try:
                cap = cv2.VideoCapture(int(index), backend)
                if cap is not None and cap.isOpened():
                    return cap
            except Exception:
                pass
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
        return None

    cap = None
    try:
        cap = cv2.VideoCapture(int(index))
        if cap is not None and cap.isOpened():
            return cap
    except Exception:
        pass
    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass
    return None


def _build_synthetic_mesh_contours(
    cx: float,
    cy: float,
    fw: float,
    fh: float,
    roll_deg: float,
) -> list[list[Point2DF]]:
    """Build lightweight synthetic face contours (oval, eyes, brows, nose, lips) for sim mode."""
    rad = math.radians(float(roll_deg))
    cos_r = math.cos(rad)
    sin_r = math.sin(rad)

    def _xform(dx: float, dy: float) -> Point2DF:
        rx = dx * cos_r - dy * sin_r
        ry = dx * sin_r + dy * cos_r
        return (float(cx + rx), float(cy + ry))

    # Face oval (28-point closed loop)
    rx_oval = fw * 0.48
    ry_oval = fh * 0.50
    face_oval: list[Point2DF] = []
    for i in range(29):
        ang = (2.0 * math.pi * i) / 28.0
        face_oval.append(_xform(math.cos(ang) * rx_oval, math.sin(ang) * ry_oval))

    def _eye_loop(ex: float, ey: float) -> list[Point2DF]:
        erx = fw * 0.13
        ery = fh * 0.055
        pts: list[Point2DF] = []
        for i in range(13):
            ang = (2.0 * math.pi * i) / 12.0
            pts.append(_xform(ex + math.cos(ang) * erx, ey + math.sin(ang) * ery))
        return pts

    eye_y = -fh * 0.14
    eye_dx = fw * 0.21
    left_eye = _eye_loop(-eye_dx, eye_y)
    right_eye = _eye_loop(eye_dx, eye_y)

    # Eyebrows
    brow_y = -fh * 0.24
    left_brow = [
        _xform(-fw * 0.35, brow_y + fh * 0.02),
        _xform(-fw * 0.22, brow_y - fh * 0.02),
        _xform(-fw * 0.09, brow_y + fh * 0.01),
    ]
    right_brow = [
        _xform(fw * 0.09, brow_y + fh * 0.01),
        _xform(fw * 0.22, brow_y - fh * 0.02),
        _xform(fw * 0.35, brow_y + fh * 0.02),
    ]

    # Nose bridge & nostrils
    nose_bridge = [
        _xform(0.0, -fh * 0.15),
        _xform(0.0, -fh * 0.04),
        _xform(0.0, fh * 0.07),
    ]
    nose_base = [
        _xform(-fw * 0.10, fh * 0.09),
        _xform(0.0, fh * 0.11),
        _xform(fw * 0.10, fh * 0.09),
    ]

    # Lips outer closed contour
    mouth_y = fh * 0.23
    lips = [
        _xform(-fw * 0.18, mouth_y),
        _xform(-fw * 0.07, mouth_y - fh * 0.035),
        _xform(0.0, mouth_y - fh * 0.02),
        _xform(fw * 0.07, mouth_y - fh * 0.035),
        _xform(fw * 0.18, mouth_y),
        _xform(fw * 0.08, mouth_y + fh * 0.045),
        _xform(0.0, mouth_y + fh * 0.055),
        _xform(-fw * 0.08, mouth_y + fh * 0.045),
        _xform(-fw * 0.18, mouth_y),
    ]

    return [
        face_oval,
        left_eye,
        right_eye,
        left_brow,
        right_brow,
        nose_bridge,
        nose_base,
        lips,
    ]


class CameraWorker(QThread):
    """Background worker thread owning camera capture and 6DoF pose processing.

    Signals:
        frame_ready(QImage, Pose6DoF, Pose6DoF):
            Emits ``(image, raw_pose, filtered_pose)`` every frame so calibration
            and recentering always operate on un-offset ``raw_pose`` while HUD,
            gizmo, and UDP broadcast consume ``filtered_pose``.
        cameras_enumerated(list):
            Emits ``list[tuple[int, str]]`` of ``(camera_index, display_label)``.
        camera_status(str, bool):
            Emits ``(status_message, is_connected)``.
        recenter_applied(dict):
            Emits the newly computed raw-pose ``recenter_offsets`` dictionary so
            the UI layer can persist it in ``AppSettings.calibration``.
        tracker_changed(str, str):
            Emits ``(backend_id, display_label)`` whenever the active tracking
            engine initializes or switches (e.g. ``("mediapipe", "MediaPipe 3D")``).
    """

    frame_ready = Signal(QImage, object, object)
    cameras_enumerated = Signal(list)
    camera_status = Signal(str, bool)
    recenter_applied = Signal(dict)
    tracker_changed = Signal(str, str)

    _DEFAULT_SIM_WIDTH: int = 640
    _DEFAULT_SIM_HEIGHT: int = 480
    _MAX_CONSECUTIVE_READ_FAILURES: int = 5

    def __init__(
        self,
        settings: Optional[AppSettings] = None,
        mechanics: Optional[MechanicsConfig] = None,
        tracker: Optional[BaseTracker] = None,
        video_path: Optional[str] = None,
        sim_mode: bool = False,
        max_probe_cameras: int = 4,
        model_path: Optional[Union[str, Path]] = None,
        allow_model_download: bool = False,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)

        self._mechanics: MechanicsConfig = (
            mechanics if mechanics is not None else load_mechanics()
        )
        base_settings = (
            settings
            if settings is not None
            else AppSettings.from_mechanics(self._mechanics)
        )
        self._settings: AppSettings = AppSettings.from_dict(
            base_settings.to_dict(), mechanics=self._mechanics
        )

        self._model_path: Optional[Union[str, Path]] = model_path
        self._allow_model_download: bool = bool(allow_model_download)
        self._tracker: Optional[BaseTracker] = tracker
        self._desired_tracker_backend: str = (
            getattr(tracker, "name", self._settings.tracker_backend)
            if tracker is not None
            else self._settings.tracker_backend
        )
        self._tracker_backend_id: str = (
            getattr(tracker, "name", "custom")
            if tracker is not None
            else self._settings.tracker_backend
        )
        self._active_tracker_backend: str = (
            "sim" if sim_mode else self._tracker_backend_id
        )

        self._filter_bank: PoseFilterBank = PoseFilterBank(
            mechanics=self._mechanics,
            smoothing=_effective_smoothing(self._settings),
        )
        # Lightweight 1-Euro smoothing for Gaze-Assisted 6DoF (Extended View)
        self._gaze_assist_sx_filter: OneEuroFilter = OneEuroFilter(
            min_cutoff=1.2,
            beta=0.45,
            adaptive_importance=0.4,
            steady_speed_ref=0.35,
        )
        self._gaze_assist_sy_filter: OneEuroFilter = OneEuroFilter(
            min_cutoff=1.2,
            beta=0.45,
            adaptive_importance=0.4,
            steady_speed_ref=0.35,
        )
        self._last_gaze_assist_xy: tuple[float, float] = (0.5, 0.5)
        self._applied_calib_signature: dict[str, object] = (
            self._settings.calibration.to_dict()
        )

        # Mutex protecting all cross-thread state and pending commands
        self._mutex: QMutex = QMutex()
        self._running: bool = False
        self._stop_requested: bool = False
        self._preview_enabled: bool = True

        # Pending command slots (written by GUI thread, consumed by worker thread)
        self._pending_camera_index: Optional[int] = None
        self._pending_enumerate: bool = False
        self._pending_enumerate_max: int = max(1, int(max_probe_cameras))
        self._pending_recenter: bool = False
        self._pending_reset_recenter: bool = False
        self._pending_recenter_offsets: Optional[dict[str, float]] = None
        self._pending_sim_mode: Optional[bool] = None
        self._pending_video_path_set: bool = False
        self._pending_video_path: Optional[str] = None
        self._pending_tracker_backend: Optional[str] = None
        self._settings_dirty: bool = False

        # Worker-thread-only state (never touched directly by GUI thread after start)
        self._cap: Optional[cv2.VideoCapture] = None
        self._camera_index: int = int(self._settings.camera_index)
        self._applied_profile: str = str(self._settings.performance_profile)
        init_w, init_h, _, _ = _profile_capture_config(self._applied_profile)
        self._applied_req_res: tuple[int, int] = (init_w, init_h)
        self._applied_cam_fps: int = _effective_target_fps(
            self._settings.fps, self._applied_profile
        )
        self._camera_reported_fps: float = 0.0
        self._last_capture_read_sec: float = 0.0
        self._frame_counter: int = 0
        self._has_tracker_pose: bool = False
        self._video_path: Optional[str] = str(video_path) if video_path else None
        self._sim_mode: bool = bool(sim_mode)
        self._source_mode: str = "disconnected"  # "camera" | "video" | "sim" | "disconnected"
        self._is_connected: bool = False
        self._read_failures: int = 0
        self._sim_angle: float = 0.0
        self._prev_face_detected: bool = False
        self._last_raw_pose: Pose6DoF = Pose6DoF()
        self._last_mount_pose: Pose6DoF = Pose6DoF()
        self._recenter_offsets: dict[str, float] = dict(
            self._settings.calibration.recenter_offsets
        )

    # ------------------------------------------------------------------
    # Thread-safe public API (callable from GUI thread)
    # ------------------------------------------------------------------

    def start(self, priority: Optional[QThread.Priority] = None) -> None:
        """Start the worker thread, clearing any prior stop request."""
        with QMutexLocker(self._mutex):
            self._stop_requested = False
        if priority is None:
            super().start()
        else:
            super().start(priority)

    def stop(self, timeout_ms: int = 3000) -> None:
        """Request worker shutdown and wait for clean worker-side capture release."""
        with QMutexLocker(self._mutex):
            self._stop_requested = True
            self._running = False
        if self.isRunning():
            self.wait(max(100, int(timeout_ms)))

    def request_camera_switch(self, index: int) -> None:
        """Queue a switch to physical camera ``index`` on the worker thread."""
        with QMutexLocker(self._mutex):
            self._pending_camera_index = max(0, int(index))

    def request_tracker_switch(self, backend: str) -> None:
        """Queue switching the active tracker backend (``'mediapipe'`` or ``'haar'``)."""
        clean = (backend or "mediapipe").strip().lower()
        with QMutexLocker(self._mutex):
            self._pending_tracker_backend = clean

    def request_enumerate_cameras(self, max_index: Optional[int] = None) -> None:
        """Queue camera device enumeration on the worker thread."""
        with QMutexLocker(self._mutex):
            self._pending_enumerate = True
            if max_index is not None:
                self._pending_enumerate_max = max(1, int(max_index))

    def request_recenter(self) -> None:
        """Queue a zero-drift recenter based on the worker's latest raw/mounted pose."""
        with QMutexLocker(self._mutex):
            self._pending_recenter = True

    def reset_recenter(self) -> None:
        """Queue clearing all recenter offsets back to zero and resetting filters."""
        with QMutexLocker(self._mutex):
            self._pending_reset_recenter = True

    def set_recenter_offsets(self, offsets: Mapping[str, float]) -> None:
        """Queue explicit recenter offsets (e.g. when loading a calibration profile)."""
        clean = default_recenter_offsets()
        for key in clean:
            try:
                clean[key] = float(offsets.get(key, 0.0))
            except (TypeError, ValueError):
                clean[key] = 0.0
        with QMutexLocker(self._mutex):
            self._pending_recenter_offsets = clean

    def update_settings(
        self,
        settings: AppSettings,
        sync_recenter: bool = False,
    ) -> None:
        """Thread-safely apply updated ``AppSettings`` to the worker pipeline.

        By default preserves live worker ``recenter_offsets`` so adjusting sliders
        does not clobber a recent ``F12`` recenter; pass ``sync_recenter=True``
        to also replace worker offsets from ``settings.calibration.recenter_offsets``.
        """
        cloned = AppSettings.from_dict(settings.to_dict(), mechanics=self._mechanics)
        with QMutexLocker(self._mutex):
            self._settings = cloned
            self._settings_dirty = True
            if sync_recenter:
                self._pending_recenter_offsets = dict(
                    cloned.calibration.recenter_offsets
                )

    def set_sim_mode(self, enabled: bool) -> None:
        """Thread-safely toggle synthetic simulation fallback mode."""
        with QMutexLocker(self._mutex):
            self._pending_sim_mode = bool(enabled)

    def set_video_path(self, path: Optional[str]) -> None:
        """Thread-safely switch to (or clear) a looping video replay file."""
        with QMutexLocker(self._mutex):
            self._pending_video_path_set = True
            self._pending_video_path = str(path) if path else None

    def set_preview_enabled(self, enabled: bool) -> None:
        """Thread-safely enable or disable RGB/QImage preview conversion (e.g. tray mode)."""
        with QMutexLocker(self._mutex):
            self._preview_enabled = bool(enabled)

    def is_preview_enabled(self) -> bool:
        """Return whether RGB/QImage preview generation is currently enabled."""
        with QMutexLocker(self._mutex):
            return bool(self._preview_enabled)

    def get_recenter_offsets(self) -> dict[str, float]:
        """Return a thread-safe snapshot of the current recenter offsets."""
        with QMutexLocker(self._mutex):
            return dict(self._recenter_offsets)

    def get_active_tracker_backend(self) -> str:
        """Return a thread-safe snapshot of the currently active tracker backend id."""
        with QMutexLocker(self._mutex):
            return str(self._active_tracker_backend)

    # ------------------------------------------------------------------
    # Worker-thread-only tracker, capture & command helpers
    # ------------------------------------------------------------------

    def _close_tracker(self) -> None:
        if self._tracker is not None:
            try:
                self._tracker.close()
            except Exception:
                pass
            self._tracker = None

    def _ensure_tracker(self, emit_signal: bool = True) -> BaseTracker:
        if self._tracker is not None:
            with QMutexLocker(self._mutex):
                prev_active = self._active_tracker_backend
                self._active_tracker_backend = self._tracker_backend_id
            if emit_signal and prev_active != self._tracker_backend_id:
                self.tracker_changed.emit(
                    self._tracker_backend_id,
                    tracker_display_label(self._tracker_backend_id),
                )
            return self._tracker
        tracker, active_id = create_tracker(
            backend=self._desired_tracker_backend,
            model_path=self._model_path,
            allow_download=self._allow_model_download,
        )
        self._tracker = tracker
        self._tracker_backend_id = active_id
        with QMutexLocker(self._mutex):
            self._active_tracker_backend = active_id
        if emit_signal:
            self.tracker_changed.emit(active_id, tracker_display_label(active_id))
        return tracker

    def _reset_gaze_assist_state(self) -> None:
        self._gaze_assist_sx_filter.reset()
        self._gaze_assist_sy_filter.reset()
        self._last_gaze_assist_xy = (0.5, 0.5)

    def _switch_tracker(self, backend: str) -> None:
        requested = (backend or "mediapipe").strip().lower()
        self._desired_tracker_backend = requested
        self._close_tracker()
        tracker, active_id = create_tracker(
            backend=requested,
            model_path=self._model_path,
            allow_download=self._allow_model_download,
        )
        self._tracker = tracker
        self._tracker_backend_id = active_id
        self._filter_bank.reset()
        self._reset_gaze_assist_state()
        self._prev_face_detected = False
        self._frame_counter = 0
        self._has_tracker_pose = False
        with QMutexLocker(self._mutex):
            self._active_tracker_backend = active_id
        self.tracker_changed.emit(active_id, tracker_display_label(active_id))

    def _reset_tracker_state(self) -> None:
        if self._tracker is not None:
            try:
                self._tracker.reset()
            except Exception:
                pass

    def _release_capture(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._is_connected = False
        self._read_failures = 0

    def _open_camera(
        self,
        index: int,
        target_fps: int,
        profile: Optional[str] = None,
    ) -> bool:
        self._release_capture()
        self._camera_index = max(0, int(index))
        self._source_mode = "camera"
        self._ensure_tracker(emit_signal=True)
        self._reset_tracker_state()
        self._filter_bank.reset()
        self._reset_gaze_assist_state()
        self._prev_face_detected = False
        self._frame_counter = 0
        self._has_tracker_pose = False

        active_profile = (profile or self._applied_profile or "balanced").strip().lower()
        req_w, req_h, _, _ = _profile_capture_config(active_profile)
        fps_clamped = _effective_target_fps(target_fps, active_profile)

        with _suppress_cv_probe_warnings():
            cap = _open_capture_device(self._camera_index, allow_msmf_fallback=True)

        if cap is not None and cap.isOpened():
            self._cap = cap
            # Request profile resolution (640x480 Eco or 1280x720 Balanced/Gaming)
            # with MJPG + minimal capture buffer; cameras fall back safely if unsupported.
            for prop, val in (
                (cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*"MJPG"))),
                (cv2.CAP_PROP_FRAME_WIDTH, float(req_w)),
                (cv2.CAP_PROP_FRAME_HEIGHT, float(req_h)),
                (cv2.CAP_PROP_FPS, float(fps_clamped)),
                (cv2.CAP_PROP_BUFFERSIZE, 1.0),
            ):
                try:
                    self._cap.set(prop, val)
                except Exception:
                    pass
            self._applied_profile = active_profile
            self._applied_req_res = (req_w, req_h)
            self._applied_cam_fps = fps_clamped
            try:
                reported_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
            except Exception:
                reported_fps = 0.0
            self._camera_reported_fps = reported_fps if reported_fps > 1.0 else 0.0
            w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            self._is_connected = True
            self._read_failures = 0
            self.camera_status.emit(
                f"Kamera USB [{self._camera_index}] ({w}x{h})", True
            )
            return True

        self._source_mode = "disconnected"
        self._is_connected = False
        self.camera_status.emit("Brak kamery / Odłączona", False)
        return False

    def _open_video_file(self, video_path: str) -> bool:
        self._release_capture()
        self._video_path = str(video_path)
        self._source_mode = "video"
        self._ensure_tracker(emit_signal=True)
        self._reset_tracker_state()
        self._filter_bank.reset()
        self._reset_gaze_assist_state()
        self._prev_face_detected = False
        self._frame_counter = 0
        self._has_tracker_pose = False

        cap: Optional[cv2.VideoCapture] = None
        try:
            cap = cv2.VideoCapture(self._video_path)
        except Exception:
            cap = None

        filename = Path(self._video_path).name or self._video_path
        if cap is not None and cap.isOpened():
            self._cap = cap
            w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            self._is_connected = True
            self._read_failures = 0
            self.camera_status.emit(f"Plik wideo: {filename} ({w}x{h})", True)
            return True

        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        self._source_mode = "disconnected"
        self._is_connected = False
        self.camera_status.emit(f"Nie można otworzyć pliku wideo: {filename}", False)
        return False

    def _enter_sim_mode(self) -> None:
        self._release_capture()
        self._sim_mode = True
        self._source_mode = "sim"
        self._is_connected = True
        self._reset_tracker_state()
        self._filter_bank.reset()
        self._reset_gaze_assist_state()
        self._prev_face_detected = False
        self._frame_counter = 0
        self._has_tracker_pose = False
        with QMutexLocker(self._mutex):
            self._active_tracker_backend = "sim"
        self.tracker_changed.emit("sim", tracker_display_label("sim"))
        self.camera_status.emit(
            f"Tryb symulacji ({self._DEFAULT_SIM_WIDTH}x{self._DEFAULT_SIM_HEIGHT})",
            True,
        )

    def _enumerate_cameras(self, max_index: int) -> None:
        """Probe available physical cameras without reopening the active index."""
        found: list[tuple[int, str]] = []
        consecutive_misses = 0

        with _suppress_cv_probe_warnings():
            for idx in range(max(1, int(max_index))):
                # Reuse metadata of already-open active camera without re-opening it
                if (
                    self._cap is not None
                    and self._cap.isOpened()
                    and self._source_mode == "camera"
                    and idx == self._camera_index
                ):
                    w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
                    h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
                    found.append((idx, f"Kamera [{idx}]: Urządzenie Wideo ({w}x{h})"))
                    consecutive_misses = 0
                    continue

                allow_msmf = idx == 0 and len(found) == 0
                probe_cap = _open_capture_device(idx, allow_msmf_fallback=allow_msmf)
                if probe_cap is not None:
                    try:
                        w = int(probe_cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
                        h = int(probe_cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
                        found.append(
                            (idx, f"Kamera [{idx}]: Urządzenie Wideo ({w}x{h})")
                        )
                        consecutive_misses = 0
                    finally:
                        try:
                            probe_cap.release()
                        except Exception:
                            pass
                else:
                    consecutive_misses += 1
                    if idx >= 1 and consecutive_misses >= 2:
                        break

        self.cameras_enumerated.emit(found)

    def _drain_pending_commands(self) -> tuple[AppSettings, bool, bool]:
        """Snapshot settings/preview flag and execute queued GUI commands on worker thread."""
        with QMutexLocker(self._mutex):
            running = self._running and not self._stop_requested
            preview_enabled = self._preview_enabled
            settings_snap = AppSettings.from_dict(
                self._settings.to_dict(), mechanics=self._mechanics
            )
            settings_dirty = self._settings_dirty
            self._settings_dirty = False

            pending_camera_index = self._pending_camera_index
            self._pending_camera_index = None

            pending_tracker_backend = self._pending_tracker_backend
            self._pending_tracker_backend = None

            pending_enumerate = self._pending_enumerate
            enumerate_max = self._pending_enumerate_max
            self._pending_enumerate = False

            pending_recenter = self._pending_recenter
            self._pending_recenter = False

            pending_reset_recenter = self._pending_reset_recenter
            self._pending_reset_recenter = False

            pending_recenter_offsets = self._pending_recenter_offsets
            self._pending_recenter_offsets = None

            pending_sim_mode = self._pending_sim_mode
            self._pending_sim_mode = None

            pending_video_path_set = self._pending_video_path_set
            pending_video_path = self._pending_video_path
            self._pending_video_path_set = False
            self._pending_video_path = None

        if not running:
            return settings_snap, False, preview_enabled

        if settings_dirty:
            self._filter_bank.set_smoothing(_effective_smoothing(settings_snap))
            calib_sig = settings_snap.calibration.to_dict()
            if calib_sig != self._applied_calib_signature:
                self._applied_calib_signature = calib_sig
                self._reset_gaze_assist_state()
            new_profile = str(settings_snap.performance_profile).strip().lower()
            req_w, req_h, _, _ = _profile_capture_config(new_profile)
            target_cam_fps = _effective_target_fps(settings_snap.fps, new_profile)
            res_changed = (req_w, req_h) != self._applied_req_res
            fps_changed = target_cam_fps != self._applied_cam_fps
            self._applied_profile = new_profile

            if (
                self._cap is not None
                and self._cap.isOpened()
                and self._source_mode == "camera"
                and (res_changed or fps_changed)
            ):
                if res_changed:
                    try:
                        self._cap.set(
                            cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*"MJPG"))
                        )
                        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(req_w))
                        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(req_h))
                        self._cap.set(cv2.CAP_PROP_FPS, float(target_cam_fps))
                        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
                    except Exception:
                        pass
                    if not self._cap.isOpened():
                        self._open_camera(
                            self._camera_index, target_cam_fps, profile=new_profile
                        )
                    else:
                        self._applied_req_res = (req_w, req_h)
                        self._applied_cam_fps = target_cam_fps
                        try:
                            reported_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
                            self._camera_reported_fps = (
                                reported_fps if reported_fps > 1.0 else 0.0
                            )
                        except Exception:
                            pass
                        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
                        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
                        self.camera_status.emit(
                            f"Kamera USB [{self._camera_index}] ({w}x{h})", True
                        )
                else:
                    try:
                        self._cap.set(cv2.CAP_PROP_FPS, float(target_cam_fps))
                        reported_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
                        self._camera_reported_fps = (
                            reported_fps if reported_fps > 1.0 else 0.0
                        )
                    except Exception:
                        pass
                    self._applied_cam_fps = target_cam_fps
            else:
                self._applied_req_res = (req_w, req_h)
                self._applied_cam_fps = target_cam_fps

        if pending_tracker_backend is not None:
            self._switch_tracker(pending_tracker_backend)

        if pending_video_path_set:
            if pending_video_path:
                self._sim_mode = False
                self._open_video_file(pending_video_path)
            else:
                self._video_path = None
                if self._sim_mode:
                    self._enter_sim_mode()
                else:
                    self._open_camera(
                        self._camera_index,
                        settings_snap.fps,
                        profile=settings_snap.performance_profile,
                    )

        requested_idx: Optional[int] = pending_camera_index

        if pending_sim_mode is not None:
            if pending_sim_mode:
                if requested_idx is not None:
                    self._camera_index = requested_idx
                    requested_idx = None
                if self._source_mode != "sim":
                    self._enter_sim_mode()
            else:
                was_sim = self._sim_mode or self._source_mode == "sim"
                self._sim_mode = False
                if requested_idx is not None:
                    self._camera_index = requested_idx
                    requested_idx = None
                    if not self._video_path:
                        self._open_camera(
                            self._camera_index,
                            settings_snap.fps,
                            profile=settings_snap.performance_profile,
                        )
                elif was_sim or self._source_mode == "disconnected":
                    if self._video_path:
                        self._open_video_file(self._video_path)
                    else:
                        self._open_camera(
                            self._camera_index,
                            settings_snap.fps,
                            profile=settings_snap.performance_profile,
                        )

        if requested_idx is not None:
            already_active = (
                requested_idx == self._camera_index
                and self._source_mode == "camera"
                and self._cap is not None
                and self._cap.isOpened()
            )
            self._camera_index = requested_idx
            if not self._sim_mode and not self._video_path and not already_active:
                self._open_camera(
                    self._camera_index,
                    settings_snap.fps,
                    profile=settings_snap.performance_profile,
                )

        if pending_enumerate:
            self._enumerate_cameras(enumerate_max)

        if pending_recenter_offsets is not None:
            with QMutexLocker(self._mutex):
                self._recenter_offsets = dict(pending_recenter_offsets)
            self._filter_bank.reset()
            self._reset_gaze_assist_state()

        if pending_reset_recenter:
            new_offsets = default_recenter_offsets()
            with QMutexLocker(self._mutex):
                self._recenter_offsets = dict(new_offsets)
            self._filter_bank.reset()
            self._reset_gaze_assist_state()
            self.recenter_applied.emit(new_offsets)

        if pending_recenter:
            if self._last_mount_pose.face_detected:
                new_offsets = compute_recenter_offsets(self._last_mount_pose)
                with QMutexLocker(self._mutex):
                    self._recenter_offsets = dict(new_offsets)
                self._filter_bank.reset()
                self._reset_gaze_assist_state()
                self.recenter_applied.emit(dict(new_offsets))
            else:
                self._filter_bank.reset()
                self._reset_gaze_assist_state()

        return settings_snap, True, preview_enabled

    # ------------------------------------------------------------------
    # Frame acquisition helpers
    # ------------------------------------------------------------------

    def _generate_sim_frame(self, dt: float) -> tuple[np.ndarray, Pose6DoF]:
        """Generate a synthetic BGR preview frame and 3D-metadata pose in unified coords."""
        t_start = time.perf_counter()
        w, h = self._DEFAULT_SIM_WIDTH, self._DEFAULT_SIM_HEIGHT
        frame = np.empty((h, w, 3), dtype=np.uint8)
        frame[:] = (22, 19, 18)  # BGR -> RGB (18, 19, 22)

        self._sim_angle += max(0.005, min(0.25, dt)) * 1.5
        ang = self._sim_angle

        yaw = math.sin(ang) * 18.0
        pitch = math.cos(ang * 0.7) * 12.0
        roll = math.sin(ang * 0.5) * 6.0
        x_cm = math.sin(ang * 0.8) * 8.0
        y_cm = math.cos(ang * 0.6) * 5.0
        z_cm = 45.0 + math.sin(ang * 0.3) * 4.0

        # Unified screen-space Y-down gaze: +gaze_x right, +gaze_y down
        eye_gaze_x = yaw * 0.3
        eye_gaze_y = -pitch * 0.3
        gaze_x = yaw + eye_gaze_x
        gaze_y = -pitch + eye_gaze_y
        blend_gaze_x = max(-1.0, min(1.0, eye_gaze_x / 35.0))
        blend_gaze_y = max(-1.0, min(1.0, eye_gaze_y / 25.0))

        cx = w // 2 + int(x_cm * 5.0)
        cy = h // 2 - int(y_cm * 5.0)
        fw, fh = 160, 210
        fx = max(0, min(w - fw, cx - fw // 2))
        fy = max(0, min(h - fh, cy - fh // 2))

        ew, eh = int(fw * 0.28), int(fh * 0.22)
        lx, ly = fx + int(fw * 0.16), fy + int(fh * 0.24)
        rx, ry = fx + int(fw * 0.56), ly

        ratio_x = max(-1.0, min(1.0, gaze_x / 45.0))
        ratio_y = max(-1.0, min(1.0, gaze_y / 35.0))
        px_off = ratio_x * (ew * 0.25)
        py_off = ratio_y * (eh * 0.25)

        left_iris_center: Point2DF = (float(lx + ew * 0.5 + px_off), float(ly + eh * 0.5 + py_off))
        right_iris_center: Point2DF = (float(rx + ew * 0.5 + px_off), float(ry + eh * 0.5 + py_off))
        left_pupil = (int(round(left_iris_center[0])), int(round(left_iris_center[1])))
        right_pupil = (int(round(right_iris_center[0])), int(round(right_iris_center[1])))

        mesh_contours = _build_synthetic_mesh_contours(
            float(cx), float(cy), float(fw), float(fh), roll
        )

        cv2.putText(
            frame,
            "TRYB SYMULACJI (TEST)",
            (20, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (230, 90, 120),
            2,
            cv2.LINE_AA,
        )

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        raw_pose = Pose6DoF(
            x=float(x_cm),
            y=float(y_cm),
            z=float(z_cm),
            yaw=float(yaw),
            pitch=float(pitch),
            roll=float(roll),
            gaze_x=float(gaze_x),
            gaze_y=float(gaze_y),
            face_detected=True,
            confidence=0.92,
            face_rect=(fx, fy, fw, fh),
            left_eye_rect=(lx, ly, ew, eh),
            right_eye_rect=(rx, ry, ew, eh),
            left_pupil=left_pupil,
            right_pupil=right_pupil,
            landmarks=None,
            left_iris_center=left_iris_center,
            right_iris_center=right_iris_center,
            left_eye_ratio=(float(ratio_x), float(ratio_y)),
            right_eye_ratio=(float(ratio_x), float(ratio_y)),
            is_blinking=False,
            head_pose_source="sim",
            tracker_name="sim",
            mesh_contours=mesh_contours,
            processing_ms=float(elapsed_ms),
            eye_gaze_x=float(eye_gaze_x),
            eye_gaze_y=float(eye_gaze_y),
            blend_gaze_x=float(blend_gaze_x),
            blend_gaze_y=float(blend_gaze_y),
        )
        return frame, raw_pose

    def _generate_disconnected_frame(self) -> tuple[np.ndarray, Pose6DoF]:
        """Generate a placeholder dark BGR frame when no camera source is active."""
        w, h = self._DEFAULT_SIM_WIDTH, self._DEFAULT_SIM_HEIGHT
        frame = np.empty((h, w, 3), dtype=np.uint8)
        frame[:] = (22, 19, 18)  # BGR -> RGB (18, 19, 22)
        cv2.putText(
            frame,
            "BRAK PODLACZONEJ KAMERY",
            (140, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (110, 100, 100),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Podlacz kamerke USB lub wlacz tryb testowy w zakladce Kamera",
            (72, 260),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (150, 140, 140),
            1,
            cv2.LINE_AA,
        )
        return frame, Pose6DoF(
            face_detected=False,
            confidence=0.0,
            tracker_name=self._active_tracker_backend,
        )

    def _acquire_frame(
        self,
        settings_snap: AppSettings,
        dt: float,
    ) -> Optional[tuple[np.ndarray, Pose6DoF]]:
        """Acquire one BGR frame and compute raw ``Pose6DoF`` from the active source.

        Returns ``None`` on a transient single-frame capture drop so the UI does
        not flicker a disconnected screen before ``_MAX_CONSECUTIVE_READ_FAILURES``.
        """
        if self._source_mode == "sim":
            return self._generate_sim_frame(dt)

        if self._cap is not None and self._cap.isOpened():
            read_t0 = time.monotonic()
            ret, frame = self._cap.read()
            self._last_capture_read_sec = time.monotonic() - read_t0
            if (not ret or frame is None) and self._source_mode == "video":
                # Loop video replay cleanly from frame 0
                try:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = self._cap.read()
                except Exception:
                    ret, frame = False, None

            if ret and frame is not None and frame.size > 0:
                self._read_failures = 0
                if settings_snap.mirror:
                    frame = cv2.flip(frame, 1)
                self._frame_counter += 1
                _, _, _, frame_skip = _profile_capture_config(
                    settings_snap.performance_profile
                )
                if (
                    frame_skip > 1
                    and (self._frame_counter % frame_skip) != 1
                    and self._has_tracker_pose
                ):
                    return frame, self._last_raw_pose.copy()

                tracker = self._ensure_tracker(emit_signal=True)
                raw_pose = tracker.process(frame)
                self._has_tracker_pose = True
                return frame, raw_pose

            self._read_failures += 1
            if self._read_failures < self._MAX_CONSECUTIVE_READ_FAILURES:
                return None

            lost_msg = (
                "Błąd odczytu pliku wideo"
                if self._source_mode == "video"
                else "Kamera odłączona podczas odczytu"
            )
            self._release_capture()
            self._source_mode = "disconnected"
            self.camera_status.emit(lost_msg, False)

        return self._generate_disconnected_frame()

    # ------------------------------------------------------------------
    # Main thread loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        with QMutexLocker(self._mutex):
            if self._stop_requested:
                return
            self._running = True
            initial_fps = int(self._settings.fps)
            initial_profile = str(self._settings.performance_profile)

        try:
            # Open initial source strictly on worker thread
            if self._video_path:
                self._open_video_file(self._video_path)
            elif self._sim_mode:
                self._enter_sim_mode()
            else:
                self._open_camera(
                    self._camera_index, initial_fps, profile=initial_profile
                )

            t_prev = time.monotonic()

            while True:
                loop_start = time.monotonic()
                settings_snap, keep_running, preview_enabled = (
                    self._drain_pending_commands()
                )
                if not keep_running:
                    break

                dt = max(1e-4, loop_start - t_prev)
                t_prev = loop_start

                target_fps = _effective_target_fps(
                    settings_snap.fps, settings_snap.performance_profile
                )

                acquired = self._acquire_frame(settings_snap, dt)
                if acquired is None:
                    elapsed = time.monotonic() - loop_start
                    sleep_sec = (1.0 / float(target_fps)) - elapsed
                    if sleep_sec > 0.0:
                        time.sleep(sleep_sec)
                    continue

                frame_bgr, raw_pose = acquired
                self._last_raw_pose = raw_pose.copy()

                # Pipeline: raw_pose -> mount compensation -> recenter -> curves (+ Gaze-Assisted 6DoF) -> 1-Euro filter bank
                if raw_pose.face_detected:
                    if not self._prev_face_detected:
                        self._filter_bank.reset()
                        self._reset_gaze_assist_state()
                    self._prev_face_detected = True

                    mount_pose = apply_camera_mount_compensation(
                        raw_pose,
                        camera_position=settings_snap.camera_position,
                        camera_tilt_deg=settings_snap.camera_tilt_deg,
                    )
                    self._last_mount_pose = mount_pose.copy()

                    with QMutexLocker(self._mutex):
                        offsets_snap = dict(self._recenter_offsets)

                    recentered = apply_recenter_offsets(mount_pose, offsets_snap)

                    gaze_screen_xy: Optional[tuple[float, float]] = None
                    if (
                        settings_snap.gaze_assisted_6dof
                        and settings_snap.eye_tracking_enabled
                    ):
                        if not raw_pose.is_blinking:
                            active_prof = (
                                settings_snap.calibration
                                if settings_snap.calibration.calibrated
                                else None
                            )
                            raw_sx, raw_sy = apply_gaze_calibration(
                                raw_pose.gaze_x,
                                raw_pose.gaze_y,
                                active_prof,
                                clamp=True,
                                yaw=raw_pose.yaw,
                                pitch=raw_pose.pitch,
                                eye_x=raw_pose.eye_gaze_x,
                                eye_y=raw_pose.eye_gaze_y,
                                blend_x=raw_pose.blend_gaze_x,
                                blend_y=raw_pose.blend_gaze_y,
                            )
                            smooth_sx = self._gaze_assist_sx_filter.filter(
                                loop_start, raw_sx
                            )
                            smooth_sy = self._gaze_assist_sy_filter.filter(
                                loop_start, raw_sy
                            )
                            self._last_gaze_assist_xy = (
                                max(0.0, min(1.0, float(smooth_sx))),
                                max(0.0, min(1.0, float(smooth_sy))),
                            )
                        gaze_screen_xy = self._last_gaze_assist_xy

                    curved = apply_pose_curves(
                        recentered,
                        settings_snap,
                        self._mechanics,
                        gaze_screen_xy=gaze_screen_xy,
                    )
                    filtered_pose = self._filter_bank.filter_pose(loop_start, curved)
                else:
                    if self._prev_face_detected:
                        self._reset_gaze_assist_state()
                    self._prev_face_detected = False
                    self._last_mount_pose = raw_pose.copy()
                    filtered_pose = raw_pose.copy()

                # Skip expensive BGR->RGB and QImage copy when minimized to system tray
                if preview_enabled:
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    img_h, img_w, channels = frame_rgb.shape
                    bytes_per_line = channels * img_w
                    q_img = QImage(
                        frame_rgb.data,
                        img_w,
                        img_h,
                        bytes_per_line,
                        QImage.Format.Format_RGB888,
                    ).copy()
                else:
                    q_img = QImage()

                self.frame_ready.emit(q_img, raw_pose, filtered_pose)

                # Elapsed-aware frame pacing:
                # For live physical cameras whose cap.read() already blocks to pace
                # hardware delivery, skip artificial time.sleep() unless target_fps
                # explicitly throttles below the camera's actual rate (and never
                # throttle in Low Latency mode).
                elapsed = time.monotonic() - loop_start
                sleep_sec = (1.0 / float(target_fps)) - elapsed
                if self._source_mode == "camera":
                    cam_blocks = self._last_capture_read_sec >= 0.004
                    user_throttled = (
                        not settings_snap.low_latency_mode
                        and self._camera_reported_fps > 0.0
                        and float(target_fps) < (self._camera_reported_fps - 2.0)
                    )
                    if (not cam_blocks or user_throttled) and sleep_sec > 0.002:
                        time.sleep(sleep_sec)
                elif sleep_sec > 0.0:
                    time.sleep(sleep_sec)
        finally:
            self._release_capture()
            self._close_tracker()
            with QMutexLocker(self._mutex):
                self._running = False

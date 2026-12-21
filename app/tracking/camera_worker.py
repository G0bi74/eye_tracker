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
from typing import Iterator, Mapping, Optional

import cv2
import numpy as np
from PySide6.QtCore import QMutex, QMutexLocker, QObject, QThread, Signal
from PySide6.QtGui import QImage

from app.config.mechanics_loader import MechanicsConfig, load_mechanics
from app.config.settings_store import AppSettings
from app.core.calibration_math import apply_recenter_offsets, compute_recenter_offsets
from app.core.curves import apply_pose_curves
from app.core.filters import PoseFilterBank
from app.core.models import Pose6DoF, default_recenter_offsets
from app.tracking.base import BaseTracker
from app.tracking.haar_tracker import HaarFaceTracker


@contextlib.contextmanager
def _suppress_cv_probe_warnings() -> Iterator[None]:
    """Temporarily lower OpenCV log verbosity while probing camera indices."""
    cv_logging = getattr(getattr(cv2, "utils", None), "logging", None)
    if cv_logging is not None and hasattr(cv_logging, "getLogLevel") and hasattr(cv_logging, "setLogLevel"):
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
    """

    frame_ready = Signal(QImage, object, object)
    cameras_enumerated = Signal(list)
    camera_status = Signal(str, bool)
    recenter_applied = Signal(dict)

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

        self._tracker: BaseTracker = (
            tracker if tracker is not None else HaarFaceTracker()
        )
        self._filter_bank: PoseFilterBank = PoseFilterBank(
            mechanics=self._mechanics,
            smoothing=self._settings.smoothing,
        )

        # Mutex protecting all cross-thread state and pending commands
        self._mutex: QMutex = QMutex()
        self._running: bool = False
        self._stop_requested: bool = False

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
        self._settings_dirty: bool = False

        # Worker-thread-only state (never touched directly by GUI thread after start)
        self._cap: Optional[cv2.VideoCapture] = None
        self._camera_index: int = int(self._settings.camera_index)
        self._applied_cam_fps: int = int(self._settings.fps)
        self._video_path: Optional[str] = str(video_path) if video_path else None
        self._sim_mode: bool = bool(sim_mode)
        self._source_mode: str = "disconnected"  # "camera" | "video" | "sim" | "disconnected"
        self._is_connected: bool = False
        self._read_failures: int = 0
        self._sim_angle: float = 0.0
        self._prev_face_detected: bool = False
        self._last_raw_pose: Pose6DoF = Pose6DoF()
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

    def request_enumerate_cameras(self, max_index: Optional[int] = None) -> None:
        """Queue camera device enumeration on the worker thread."""
        with QMutexLocker(self._mutex):
            self._pending_enumerate = True
            if max_index is not None:
                self._pending_enumerate_max = max(1, int(max_index))

    def request_recenter(self) -> None:
        """Queue a zero-drift recenter based on the worker's latest raw pose."""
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

    def get_recenter_offsets(self) -> dict[str, float]:
        """Return a thread-safe snapshot of the current recenter offsets."""
        with QMutexLocker(self._mutex):
            return dict(self._recenter_offsets)

    # ------------------------------------------------------------------
    # Worker-thread-only capture & command helpers
    # ------------------------------------------------------------------

    def _release_capture(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._is_connected = False
        self._read_failures = 0

    def _open_camera(self, index: int, target_fps: int) -> bool:
        self._release_capture()
        self._camera_index = max(0, int(index))
        self._source_mode = "camera"
        self._tracker.reset()
        self._filter_bank.reset()
        self._prev_face_detected = False

        with _suppress_cv_probe_warnings():
            cap = _open_capture_device(self._camera_index, allow_msmf_fallback=True)

        if cap is not None and cap.isOpened():
            self._cap = cap
            fps_clamped = max(5, int(target_fps))
            try:
                self._cap.set(cv2.CAP_PROP_FPS, float(fps_clamped))
            except Exception:
                pass
            self._applied_cam_fps = fps_clamped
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
        self._tracker.reset()
        self._filter_bank.reset()
        self._prev_face_detected = False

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
        self._tracker.reset()
        self._filter_bank.reset()
        self._prev_face_detected = False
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

    def _drain_pending_commands(self) -> tuple[AppSettings, bool]:
        """Snapshot settings and execute any queued GUI commands on the worker thread."""
        with QMutexLocker(self._mutex):
            running = self._running and not self._stop_requested
            settings_snap = AppSettings.from_dict(
                self._settings.to_dict(), mechanics=self._mechanics
            )
            settings_dirty = self._settings_dirty
            self._settings_dirty = False

            pending_camera_index = self._pending_camera_index
            self._pending_camera_index = None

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
            return settings_snap, False

        if settings_dirty:
            self._filter_bank.set_smoothing(settings_snap.smoothing)
            target_cam_fps = max(5, int(settings_snap.fps))
            if (
                self._cap is not None
                and self._cap.isOpened()
                and self._source_mode == "camera"
                and target_cam_fps != self._applied_cam_fps
            ):
                try:
                    self._cap.set(cv2.CAP_PROP_FPS, float(target_cam_fps))
                except Exception:
                    pass
                self._applied_cam_fps = target_cam_fps

        if pending_video_path_set:
            if pending_video_path:
                self._sim_mode = False
                self._open_video_file(pending_video_path)
            else:
                self._video_path = None
                if self._sim_mode:
                    self._enter_sim_mode()
                else:
                    self._open_camera(self._camera_index, settings_snap.fps)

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
                        self._open_camera(self._camera_index, settings_snap.fps)
                elif was_sim or self._source_mode == "disconnected":
                    if self._video_path:
                        self._open_video_file(self._video_path)
                    else:
                        self._open_camera(self._camera_index, settings_snap.fps)

        if requested_idx is not None:
            already_active = (
                requested_idx == self._camera_index
                and self._source_mode == "camera"
                and self._cap is not None
                and self._cap.isOpened()
            )
            self._camera_index = requested_idx
            if not self._sim_mode and not self._video_path and not already_active:
                self._open_camera(self._camera_index, settings_snap.fps)

        if pending_enumerate:
            self._enumerate_cameras(enumerate_max)

        if pending_recenter_offsets is not None:
            with QMutexLocker(self._mutex):
                self._recenter_offsets = dict(pending_recenter_offsets)
            self._filter_bank.reset()

        if pending_reset_recenter:
            new_offsets = default_recenter_offsets()
            with QMutexLocker(self._mutex):
                self._recenter_offsets = dict(new_offsets)
            self._filter_bank.reset()
            self.recenter_applied.emit(new_offsets)

        if pending_recenter:
            if self._last_raw_pose.face_detected:
                new_offsets = compute_recenter_offsets(self._last_raw_pose)
                with QMutexLocker(self._mutex):
                    self._recenter_offsets = dict(new_offsets)
                self._filter_bank.reset()
                self.recenter_applied.emit(dict(new_offsets))
            else:
                self._filter_bank.reset()

        return settings_snap, True

    # ------------------------------------------------------------------
    # Frame acquisition helpers
    # ------------------------------------------------------------------

    def _generate_sim_frame(self, dt: float) -> tuple[np.ndarray, Pose6DoF]:
        """Generate a synthetic BGR preview frame and 6DoF pose in unified coords."""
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
        gaze_x = yaw * 1.3
        gaze_y = -pitch * 1.3

        cx = w // 2 + int(x_cm * 5.0)
        cy = h // 2 - int(y_cm * 5.0)
        fw, fh = 160, 210
        fx = max(0, min(w - fw, cx - fw // 2))
        fy = max(0, min(h - fh, cy - fh // 2))

        ew, eh = int(fw * 0.28), int(fh * 0.22)
        lx, ly = fx + int(fw * 0.16), fy + int(fh * 0.24)
        rx, ry = fx + int(fw * 0.56), ly

        px_off = int(max(-1.0, min(1.0, gaze_x / 45.0)) * (ew * 0.25))
        py_off = int(max(-1.0, min(1.0, gaze_y / 35.0)) * (eh * 0.25))
        left_pupil = (lx + ew // 2 + px_off, ly + eh // 2 + py_off)
        right_pupil = (rx + ew // 2 + px_off, ry + eh // 2 + py_off)

        # Subtle synthetic silhouette background (tracking overlays are drawn by UI)
        cv2.ellipse(frame, (cx, cy), (76, 102), int(roll), 0, 360, (68, 56, 92), 2)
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
        return frame, Pose6DoF(face_detected=False, confidence=0.0)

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
            ret, frame = self._cap.read()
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
                raw_pose = self._tracker.process(frame)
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

        try:
            # Open initial source strictly on worker thread
            if self._video_path:
                self._open_video_file(self._video_path)
            elif self._sim_mode:
                self._enter_sim_mode()
            else:
                self._open_camera(self._camera_index, initial_fps)

            t_prev = time.monotonic()

            while True:
                loop_start = time.monotonic()
                settings_snap, keep_running = self._drain_pending_commands()
                if not keep_running:
                    break

                dt = max(1e-4, loop_start - t_prev)
                t_prev = loop_start

                acquired = self._acquire_frame(settings_snap, dt)
                if acquired is None:
                    target_fps = max(5, int(settings_snap.fps))
                    elapsed = time.monotonic() - loop_start
                    sleep_sec = (1.0 / float(target_fps)) - elapsed
                    if sleep_sec > 0.0:
                        time.sleep(sleep_sec)
                    continue

                frame_bgr, raw_pose = acquired
                self._last_raw_pose = raw_pose.copy()

                # Pipeline: raw_pose -> recenter -> curves (mechanics limits) -> 1-Euro filter bank
                if raw_pose.face_detected:
                    if not self._prev_face_detected:
                        self._filter_bank.reset()
                    self._prev_face_detected = True

                    with QMutexLocker(self._mutex):
                        offsets_snap = dict(self._recenter_offsets)

                    recentered = apply_recenter_offsets(raw_pose, offsets_snap)
                    if settings_snap.camera_tilt_deg != 0.0:
                        recentered.pitch += float(settings_snap.camera_tilt_deg)

                    curved = apply_pose_curves(
                        recentered, settings_snap, self._mechanics
                    )
                    filtered_pose = self._filter_bank.filter_pose(loop_start, curved)
                else:
                    self._prev_face_detected = False
                    filtered_pose = raw_pose.copy()

                # Convert BGR frame to owned RGB QImage for safe cross-thread delivery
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

                self.frame_ready.emit(q_img, raw_pose, filtered_pose)

                # Elapsed-aware frame pacing synced with AppSettings.fps
                target_fps = max(5, int(settings_snap.fps))
                elapsed = time.monotonic() - loop_start
                sleep_sec = (1.0 / float(target_fps)) - elapsed
                if sleep_sec > 0.0:
                    time.sleep(sleep_sec)
        finally:
            self._release_capture()
            try:
                self._tracker.close()
            except Exception:
                pass
            with QMutexLocker(self._mutex):
                self._running = False

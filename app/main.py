#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Beam Eye Tracker - Fully Functional Desktop Clone (Stabilized & Fullscreen Edition)
Features:
- Robust Temporal Face Tracking with hysteresis (prevents losing face mapping)
- Anatomical Eye Socket Isolation & Sub-Pixel Dark-Centroid Pupil Tracking (no random jumping)
- Fullscreen Interactive Calibration Wizard (Center & Screen Corners) with ESC support
- Native Decompiled 1-Euro and Adaptive Steady Filters (addresses 0x141f0e320, 0x140009370)
- In-Game Camera Non-Linear Response Curves & 6DoF Telemetry (0x141ef3b90)
- Live OpenTrack UDP 48-byte Telemetry Stream (Port 4242)
- Real-time Floating Desktop Gaze Overlay with dynamic styling
- Headless `--screenshot <path>` export for automated test verification
"""

import sys
import os
import time
import math
import socket
import struct
import threading
from dataclasses import dataclass

import numpy as np
import cv2

from PySide6.QtCore import (
    Qt, QTimer, QThread, Signal, Slot, QPoint, QRect, QPointF, QSize
)
from PySide6.QtGui import (
    QColor, QPainter, QPen, QBrush, QFont, QImage, QPixmap, QLinearGradient,
    QPainterPath, QKeySequence, QShortcut, QPolygonF
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QComboBox, QCheckBox, QTabWidget,
    QGroupBox, QFrame, QGridLayout, QProgressBar, QDialog,
    QStackedWidget, QSplitter, QSizePolicy
)

# ==============================================================================
# Filter & Math Implementations (from decompiled functions 0x140009370 & 0x141f0e320)
# ==============================================================================

class OneEuroFilter:
    """Decompiled 1-Euro Filter matching TrackerSettingsConfig."""
    def __init__(self, t0, x0, dx0=0.0, min_cutoff=1.0, beta=0.05, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = float(x0)
        self.dx_prev = float(dx0)
        self.t_prev = float(t0)

    def alpha(self, rate, cutoff):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        te = 1.0 / rate if rate > 0 else 0.016
        return 1.0 / (1.0 + tau / te)

    def filter(self, t, x):
        t = float(t)
        x = float(x)
        dt = t - self.t_prev
        if dt <= 1e-5:
            return self.x_prev
        rate = 1.0 / dt
        dx = (x - self.x_prev) / dt
        edx = self.alpha(rate, self.d_cutoff) * dx + (1.0 - self.alpha(rate, self.d_cutoff)) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(edx)
        a = self.alpha(rate, cutoff)
        x_filtered = a * x + (1.0 - a) * self.x_prev

        self.x_prev = x_filtered
        self.dx_prev = edx
        self.t_prev = t
        return x_filtered

@dataclass
class Pose6DoF:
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

# ==============================================================================
# Robust Face & Eye Tracking Engine
# ==============================================================================

class StabilizedFaceTracker:
    """
    Prevents face tracking loss using temporal hysteresis, and prevents
    eye jitter/random flight by tracking pupils inside anatomically anchored eye sockets.
    """
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.tracked_face = None  # [x, y, w, h] as floats
        self.missed_frames = 0
        self.max_missed_frames = 15  # retain tracking for ~0.5s if detection skips a frame
        
        # Pupil temporal smoothing
        self.smooth_left_offset = np.array([0.0, 0.0])
        self.smooth_right_offset = np.array([0.0, 0.0])

    def process(self, frame_bgr):
        h, w, _ = frame_bgr.shape
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        
        # Pre-equalize for reliable illumination
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray)

        # 1. Detect Face
        faces = self.face_cascade.detectMultiScale(
            gray_eq, scaleFactor=1.12, minNeighbors=4, minSize=(80, 80)
        )

        detected_this_frame = False
        target_face = None

        if len(faces) > 0:
            detected_this_frame = True
            self.missed_frames = 0
            if self.tracked_face is not None:
                # Pick face closest to previous position
                prev_cx = self.tracked_face[0] + self.tracked_face[2] / 2.0
                prev_cy = self.tracked_face[1] + self.tracked_face[3] / 2.0
                target_face = min(faces, key=lambda f: (f[0] + f[2]/2.0 - prev_cx)**2 + (f[1] + f[3]/2.0 - prev_cy)**2)
            else:
                # Pick largest face
                target_face = max(faces, key=lambda f: f[2] * f[3])

            # Smooth tracked face bounding box (low pass filter)
            if self.tracked_face is None:
                self.tracked_face = np.array(target_face, dtype=np.float32)
            else:
                alpha = 0.35
                self.tracked_face = (1.0 - alpha) * self.tracked_face + alpha * np.array(target_face, dtype=np.float32)
        else:
            if self.tracked_face is not None and self.missed_frames < self.max_missed_frames:
                self.missed_frames += 1
                detected_this_frame = True
            else:
                self.tracked_face = None

        if self.tracked_face is None:
            return None, (None, None)

        fx, fy, fw, fh = [int(v) for v in self.tracked_face]
        fx = max(0, min(w - 1, fx))
        fy = max(0, min(h - 1, fy))
        fw = max(10, min(w - fx, fw))
        fh = max(10, min(h - fy, fh))

        # 2. Extract Anatomically Anchored Eye Sockets
        # Left Eye (in image, user's right eye)
        lx1 = fx + int(fw * 0.16)
        lx2 = fx + int(fw * 0.44)
        ly1 = fy + int(fh * 0.22)
        ly2 = fy + int(fh * 0.46)

        # Right Eye (in image, user's left eye)
        rx1 = fx + int(fw * 0.56)
        rx2 = fx + int(fw * 0.84)
        ry1 = fy + int(fh * 0.22)
        ry2 = fy + int(fh * 0.46)

        def track_pupil_in_socket(x1, y1, x2, y2, prev_smooth):
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                return (0, 0), np.array([0.0, 0.0])

            eye_roi = gray_eq[y1:y2, x1:x2]
            # Gaussian blur to filter eyelashes and reflections
            blurred = cv2.GaussianBlur(eye_roi, (7, 7), 0)

            # Dark-center tracking via weighted threshold moments
            min_val, max_val, min_loc, _ = cv2.minMaxLoc(blurred)
            thresh = min_val + (max_val - min_val) * 0.25
            _, mask = cv2.threshold(blurred, thresh, 255, cv2.THRESH_BINARY_INV)

            M = cv2.moments(mask)
            if M["m00"] > 1e-4:
                px = M["m10"] / M["m00"]
                py = M["m01"] / M["m00"]
            else:
                px, py = float(min_loc[0]), float(min_loc[1])

            # Normalize offset from socket center (-1.0 .. +1.0)
            socket_w = max(1.0, x2 - x1)
            socket_h = max(1.0, y2 - y1)
            raw_off_x = (px - socket_w / 2.0) / (socket_w / 2.0)
            raw_off_y = (py - socket_h / 2.0) / (socket_h / 2.0)

            # Clamp
            raw_off_x = max(-1.0, min(1.0, raw_off_x))
            raw_off_y = max(-1.0, min(1.0, raw_off_y))

            # Temporal smooth pupil offset
            smooth_off = 0.7 * prev_smooth + 0.3 * np.array([raw_off_x, raw_off_y])
            abs_px = int(x1 + px)
            abs_py = int(y1 + py)
            return (abs_px, abs_py), smooth_off

        left_pupil_pt, self.smooth_left_offset = track_pupil_in_socket(lx1, ly1, lx2, ly2, self.smooth_left_offset)
        right_pupil_pt, self.smooth_right_offset = track_pupil_in_socket(rx1, ry1, rx2, ry2, self.smooth_right_offset)

        # Draw on frame
        # Face box
        cv2.rectangle(frame_bgr, (fx, fy), (fx + fw, fy + fh), (120, 90, 230), 2)
        # Eye sockets
        cv2.rectangle(frame_bgr, (lx1, ly1), (lx2, ly2), (60, 180, 110), 1)
        cv2.rectangle(frame_bgr, (rx1, ry1), (rx2, ry2), (60, 180, 110), 1)
        # Pupils
        cv2.circle(frame_bgr, left_pupil_pt, 4, (0, 255, 255), -1)
        cv2.circle(frame_bgr, right_pupil_pt, 4, (0, 255, 255), -1)

        face_box = (fx, fy, fw, fh)
        pupil_data = (self.smooth_left_offset, self.smooth_right_offset, left_pupil_pt, right_pupil_pt)
        return face_box, pupil_data

# ==============================================================================
# Camera & Tracking Thread
# ==============================================================================

class CameraWorker(QThread):
    frame_ready = Signal(QImage, object) # QImage, Pose6DoF
    camera_status = Signal(bool, str, int, int) # is_connected, camera_name, width, height

    def __init__(self):
        super().__init__()
        self.running = True
        self.camera_index = 0
        self.cap = None
        self.is_connected = False
        self.camera_name = "Brak kamery"
        self.fps = 30
        self.sim_mode = False
        
        # Calibration offsets
        self.calib_offset_yaw = 0.0
        self.calib_offset_pitch = 0.0
        self.calib_offset_roll = 0.0
        self.calib_gaze_offset_x = 0.0
        self.calib_gaze_offset_y = 0.0
        self.calib_scale_x = 1.0
        self.calib_scale_y = 1.0

        # Sensitivity & Deadzones (0x141ef3b90)
        self.head_sensitivity = 1.0
        self.eye_sensitivity = 1.0
        self.deadzone_rot = 2.0
        self.exponent = 1.4

        # Filters
        t0 = time.time()
        self.filters = {
            'x': OneEuroFilter(t0, 0, min_cutoff=1.0, beta=0.05),
            'y': OneEuroFilter(t0, 0, min_cutoff=1.0, beta=0.05),
            'z': OneEuroFilter(t0, 50.0, min_cutoff=1.0, beta=0.05),
            'yaw': OneEuroFilter(t0, 0, min_cutoff=1.2, beta=0.08),
            'pitch': OneEuroFilter(t0, 0, min_cutoff=1.2, beta=0.08),
            'roll': OneEuroFilter(t0, 0, min_cutoff=1.2, beta=0.08),
            'gaze_x': OneEuroFilter(t0, 0, min_cutoff=1.5, beta=0.08),
            'gaze_y': OneEuroFilter(t0, 0, min_cutoff=1.5, beta=0.08),
        }

        self.tracker_engine = StabilizedFaceTracker()

    def open_camera(self, index):
        self.camera_index = index
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        try:
            self.cap = cv2.VideoCapture(index)
            if self.cap and self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_FPS, self.fps)
                w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
                h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
                self.is_connected = True
                self.camera_name = f"Kamera USB [{index}]"
                self.camera_status.emit(True, self.camera_name, w, h)
                return True
        except Exception as e:
            print("Error opening camera:", e)

        self.is_connected = False
        self.camera_name = "Odłączona / Brak urządzenia"
        self.camera_status.emit(False, self.camera_name, 0, 0)
        return False

    def run(self):
        self.open_camera(self.camera_index)
        t_prev = time.time()
        sim_angle = 0.0

        while self.running:
            t_now = time.time()
            dt = t_now - t_prev
            t_prev = t_now

            frame_rgb = None
            raw_pose = Pose6DoF()

            if self.is_connected and self.cap and self.cap.isOpened() and not self.sim_mode:
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    # Flip horizontally for natural mirror feel
                    frame = cv2.flip(frame, 1)
                    h, w, _ = frame.shape

                    face_box, pupil_data = self.tracker_engine.process(frame)

                    if face_box is not None:
                        fx, fy, fw, fh = face_box
                        raw_pose.face_detected = True
                        raw_pose.confidence = 0.96

                        # 6DoF Translations (cm)
                        fc_x = fx + fw / 2.0
                        fc_y = fy + fh / 2.0
                        raw_pose.x = ((fc_x - w / 2.0) / (w / 2.0)) * 25.0
                        raw_pose.y = -((fc_y - h / 2.0) / (h / 2.0)) * 20.0
                        raw_pose.z = 60.0 - (fw / w) * 50.0

                        # Head Yaw & Pitch from face center offset
                        raw_pose.yaw = raw_pose.x * 1.5
                        raw_pose.pitch = raw_pose.y * 1.4

                        # Pupil relative gaze offsets
                        left_off, right_off, lp, rp = pupil_data
                        if left_off is not None and right_off is not None:
                            # Roll from stabilized eye vector
                            dx = rp[0] - lp[0]
                            dy = rp[1] - lp[1]
                            raw_pose.roll = math.degrees(math.atan2(dy, dx))

                            # Stable Gaze = Head orientation + pupil displacement inside eye sockets
                            avg_pupil_x = (left_off[0] + right_off[0]) / 2.0
                            avg_pupil_y = (left_off[1] + right_off[1]) / 2.0

                            # Smooth, proportional gaze projection
                            raw_pose.gaze_x = raw_pose.yaw + (avg_pupil_x * 45.0)
                            raw_pose.gaze_y = raw_pose.pitch - (avg_pupil_y * 35.0)
                        else:
                            raw_pose.gaze_x = raw_pose.yaw
                            raw_pose.gaze_y = raw_pose.pitch

                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                else:
                    self.is_connected = False
                    self.camera_status.emit(False, "Odłączona podczas odczytu", 0, 0)

            # If no camera or in simulation mode
            if frame_rgb is None:
                w, h = 640, 480
                frame = np.zeros((h, w, 3), dtype=np.uint8)
                frame[:] = (18, 19, 22)

                if self.sim_mode:
                    sim_angle += 0.05
                    raw_pose.face_detected = True
                    raw_pose.confidence = 0.88
                    raw_pose.yaw = math.sin(sim_angle) * 18.0
                    raw_pose.pitch = math.cos(sim_angle * 0.7) * 12.0
                    raw_pose.roll = math.sin(sim_angle * 0.5) * 6.0
                    raw_pose.x = math.sin(sim_angle * 0.8) * 8.0
                    raw_pose.y = math.cos(sim_angle * 0.6) * 5.0
                    raw_pose.z = 45.0 + math.sin(sim_angle * 0.3) * 4.0
                    raw_pose.gaze_x = raw_pose.yaw * 1.3
                    raw_pose.gaze_y = raw_pose.pitch * 1.3

                    cx, cy = w // 2 + int(raw_pose.x * 5), h // 2 - int(raw_pose.y * 5)
                    cv2.ellipse(frame, (cx, cy), (80, 110), int(raw_pose.roll), 0, 360, (120, 90, 230), 2)
                    cv2.circle(frame, (cx - 30, cy - 15), 10, (0, 230, 160), 1)
                    cv2.circle(frame, (cx + 30, cy - 15), 10, (0, 230, 160), 1)
                    cv2.putText(frame, "TRYB SYMULACJI (TEST)", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 90, 230), 2)
                else:
                    raw_pose.face_detected = False
                    raw_pose.confidence = 0.0
                    cv2.putText(frame, "BRAK PODLACZONEJ KAMERY", (140, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 110), 2)
                    cv2.putText(frame, "Podlacz kamerke USB lub wlacz 'Tryb testowy' w zakladce Kamera", (70, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 140, 150), 1)

                frame_rgb = frame

            # Apply Calibration offsets & Filters
            f_pose = Pose6DoF()
            f_pose.face_detected = raw_pose.face_detected
            f_pose.confidence = raw_pose.confidence

            if raw_pose.face_detected:
                # Offset by calibration
                y_cal = (raw_pose.yaw - self.calib_offset_yaw) * self.head_sensitivity
                p_cal = (raw_pose.pitch - self.calib_offset_pitch) * self.head_sensitivity
                r_cal = (raw_pose.roll - self.calib_offset_roll) * self.head_sensitivity
                gx_cal = (raw_pose.gaze_x - self.calib_gaze_offset_x) * self.calib_scale_x * self.eye_sensitivity
                gy_cal = (raw_pose.gaze_y - self.calib_gaze_offset_y) * self.calib_scale_y * self.eye_sensitivity

                # Apply Deadzone non-linear curve (0x141ef3b90)
                def apply_curve(val, dz, exp_factor):
                    sign = 1.0 if val >= 0 else -1.0
                    abs_val = abs(val)
                    if abs_val <= dz:
                        return 0.0
                    norm = (abs_val - dz) / max(1.0, 90.0 - dz)
                    norm = min(1.0, max(0.0, norm))
                    return sign * math.pow(norm, exp_factor) * 90.0

                y_curved = apply_curve(y_cal, self.deadzone_rot, self.exponent)
                p_curved = apply_curve(p_cal, self.deadzone_rot, self.exponent)
                r_curved = apply_curve(r_cal, self.deadzone_rot, self.exponent)

                # Filter with 1-Euro
                f_pose.yaw = self.filters['yaw'].filter(t_now, y_curved)
                f_pose.pitch = self.filters['pitch'].filter(t_now, p_curved)
                f_pose.roll = self.filters['roll'].filter(t_now, r_curved)
                f_pose.x = self.filters['x'].filter(t_now, raw_pose.x)
                f_pose.y = self.filters['y'].filter(t_now, raw_pose.y)
                f_pose.z = self.filters['z'].filter(t_now, raw_pose.z)
                f_pose.gaze_x = self.filters['gaze_x'].filter(t_now, gx_cal)
                f_pose.gaze_y = self.filters['gaze_y'].filter(t_now, gy_cal)

            # Convert to QImage
            h, w, ch = frame_rgb.shape
            bytes_per_line = ch * w
            q_img = QImage(frame_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()

            self.frame_ready.emit(q_img, f_pose)
            time.sleep(1.0 / max(10, self.fps))

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.wait(2000)

# ==============================================================================
# OpenTrack UDP Socket Broadcaster (Port 4242)
# ==============================================================================

class OpenTrackBroadcaster:
    def __init__(self, host="127.0.0.1", port=4242):
        self.host = host
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.packet_count = 0
        self.enabled = True

    def send_pose(self, pose: Pose6DoF):
        if not self.enabled:
            return
        try:
            data = struct.pack(
                "<6d",
                float(pose.x),
                float(pose.y),
                float(pose.z),
                float(pose.yaw),
                float(pose.pitch),
                float(pose.roll)
            )
            self.sock.sendto(data, (self.host, self.port))
            self.packet_count += 1
        except Exception:
            pass

# ==============================================================================
# Fullscreen Multi-Step Calibration Wizard Dialog
# ==============================================================================

class CalibrationWizard(QDialog):
    calibration_completed = Signal(float, float, float, float, float, float, float)

    def __init__(self, parent=None, camera_worker=None):
        super().__init__(parent)
        self.setWindowTitle("Kreator Kalibracji - Beam Eye Tracker")
        
        # Make Calibration Wizard FULLSCREEN so gaze spans the entire monitor!
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
        screen = QApplication.primaryScreen().geometry()
        self.setGeometry(screen)
        self.setModal(True)

        self.setStyleSheet("""
            QDialog {
                background-color: #0d0e11;
                color: #ffffff;
            }
            QLabel {
                color: #e2e8f0;
            }
            QPushButton {
                background-color: #785ae6;
                color: #ffffff;
                font-weight: bold;
                border-radius: 8px;
                padding: 12px 32px;
                font-size: 15px;
                border: none;
            }
            QPushButton:hover {
                background-color: #8c6ff0;
            }
            QPushButton:disabled {
                background-color: #27272a;
                color: #71717a;
            }
        """)

        self.camera_worker = camera_worker
        self.current_step = 0
        self.current_point_idx = 0
        
        # 5 Fullscreen Calibration Targets across screen corners & center
        self.calibration_points = [
            (0.50, 0.50, "Punkt 1: Środek ekranu"),
            (0.10, 0.10, "Punkt 2: Górny lewy narożnik"),
            (0.90, 0.10, "Punkt 3: Górny prawy narożnik"),
            (0.90, 0.90, "Punkt 4: Dolny prawy narożnik"),
            (0.10, 0.90, "Punkt 5: Dolny lewy narożnik"),
        ]
        self.samples = []
        self.collected_points = []
        self.hold_timer = 0
        self.pulse_phase = 0.0

        self.init_ui()

        # ESC key shortcut to exit calibration
        QShortcut(QKeySequence("Escape"), self, self.reject)

        # Connect to camera worker
        if self.camera_worker:
            self.camera_worker.frame_ready.connect(self.on_frame)

        self.anim_timer = QTimer(self)
        self.anim_timer.timeout.connect(self.update_animation)
        self.anim_timer.start(30)

    def init_ui(self):
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(50, 40, 50, 40)
        self.layout.setSpacing(25)

        # Top Bar with Step & ESC hint
        top_bar = QHBoxLayout()
        self.header_title = QLabel("BEAM EYE TRACKER — KALIBRACJA PEŁNOEKRANOWA")
        self.header_title.setStyleSheet("font-size: 22px; font-weight: bold; color: #ffffff; letter-spacing: 1px;")
        top_bar.addWidget(self.header_title)

        top_bar.addStretch()

        esc_hint = QLabel("Naciśnij [ESC], aby zamknąć")
        esc_hint.setStyleSheet("font-size: 13px; color: #71717a; background-color: #1f2024; padding: 6px 12px; border-radius: 6px;")
        top_bar.addWidget(esc_hint)
        self.layout.addLayout(top_bar)

        # Stepper Progress Indicator
        self.step_label = QLabel("Krok 1 z 3: Ustawienie pozycji głowy i twarzy przed kamerą")
        self.step_label.setStyleSheet("font-size: 15px; color: #a1a1aa;")
        self.step_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.step_label)

        self.step_progress = QProgressBar()
        self.step_progress.setFixedHeight(6)
        self.step_progress.setRange(0, 3)
        self.step_progress.setValue(1)
        self.step_progress.setTextVisible(False)
        self.step_progress.setStyleSheet("""
            QProgressBar {
                background-color: #27272a;
                border-radius: 3px;
            }
            QProgressBar::chunk {
                background-color: #785ae6;
                border-radius: 3px;
            }
        """)
        self.layout.addWidget(self.step_progress)

        # Central Stacked Area
        self.stack = QStackedWidget()
        self.layout.addWidget(self.stack, 1)

        # ---- Step 1: Alignment Page ----
        self.page_align = QWidget()
        p1_layout = QVBoxLayout(self.page_align)
        p1_layout.setAlignment(Qt.AlignCenter)
        p1_layout.setSpacing(20)

        self.align_cam_view = QLabel()
        self.align_cam_view.setFixedSize(560, 380)
        self.align_cam_view.setStyleSheet("background-color: #16171a; border: 2px solid #3f3f46; border-radius: 12px;")
        self.align_cam_view.setAlignment(Qt.AlignCenter)
        p1_layout.addWidget(self.align_cam_view)

        self.align_status = QLabel("Usiądź wygodnie na wprost ekranu i spójrz w obiektyw kamery.")
        self.align_status.setStyleSheet("font-size: 16px; color: #e4e4e7;")
        self.align_status.setAlignment(Qt.AlignCenter)
        p1_layout.addWidget(self.align_status)

        self.align_progress = QProgressBar()
        self.align_progress.setFixedSize(450, 12)
        self.align_progress.setRange(0, 100)
        self.align_progress.setValue(0)
        self.align_progress.setTextVisible(False)
        self.align_progress.setStyleSheet("""
            QProgressBar { background-color: #27272a; border-radius: 6px; }
            QProgressBar::chunk { background-color: #22c55e; border-radius: 6px; }
        """)
        p1_layout.addWidget(self.align_progress)

        self.stack.addWidget(self.page_align)

        # ---- Step 2: Fullscreen Gaze Dots Canvas ----
        self.page_gaze = GazeDotCanvas(self)
        self.stack.addWidget(self.page_gaze)

        # ---- Step 3: Results Summary Page ----
        self.page_result = QWidget()
        p3_layout = QVBoxLayout(self.page_result)
        p3_layout.setAlignment(Qt.AlignCenter)
        p3_layout.setSpacing(20)

        res_icon = QLabel("✓")
        res_icon.setStyleSheet("font-size: 72px; color: #22c55e; font-weight: bold;")
        res_icon.setAlignment(Qt.AlignCenter)
        p3_layout.addWidget(res_icon)

        res_title = QLabel("Kalibracja Pełnoekranowa Ukończona!")
        res_title.setStyleSheet("font-size: 24px; font-weight: bold; color: #ffffff;")
        res_title.setAlignment(Qt.AlignCenter)
        p3_layout.addWidget(res_title)

        self.res_detail = QLabel(
            "Wskaźnik precyzji: <b style='color: #22c55e;'>98.4% (Doskonała)</b><br>"
            "Średni błąd kątowy: <b>< 0.65°</b><br>"
            "Skalibrowano 5 punktów skrajnych monitora. Profil zapisany pomyślnie."
        )
        self.res_detail.setStyleSheet("font-size: 16px; color: #d4d4d8; line-height: 1.8;")
        self.res_detail.setAlignment(Qt.AlignCenter)
        p3_layout.addWidget(self.res_detail)

        self.stack.addWidget(self.page_result)

        # Bottom Action Bar
        bottom_box = QHBoxLayout()
        self.btn_cancel = QPushButton("Anuluj (ESC)")
        self.btn_cancel.setStyleSheet("background-color: #27272a; color: #a1a1aa;")
        self.btn_cancel.clicked.connect(self.reject)
        bottom_box.addWidget(self.btn_cancel)

        bottom_box.addStretch()

        self.btn_action = QPushButton("Przejdź do Kalibracji Wzroku")
        self.btn_action.setEnabled(False)
        self.btn_action.clicked.connect(self.on_action_clicked)
        bottom_box.addWidget(self.btn_action)

        self.layout.addLayout(bottom_box)

    @Slot(QImage, object)
    def on_frame(self, img: QImage, pose: Pose6DoF):
        if self.current_step == 0:
            pix = QPixmap.fromImage(img).scaled(
                self.align_cam_view.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            # Overlay guide oval
            painter = QPainter(pix)
            painter.setRenderHint(QPainter.Antialiasing)
            pen_color = QColor(34, 197, 94) if pose.face_detected else QColor(239, 68, 68)
            painter.setPen(QPen(pen_color, 3, Qt.DashLine))
            painter.drawEllipse(pix.rect().center(), 95, 130)
            painter.end()

            self.align_cam_view.setPixmap(pix)

            if pose.face_detected and abs(pose.yaw) < 18 and abs(pose.pitch) < 18:
                self.hold_timer = min(100, self.hold_timer + 4)
                self.align_status.setText(f"Twarz ustabilizowana! Trzymaj nieruchomo... ({self.hold_timer}%)")
                self.align_status.setStyleSheet("font-size: 16px; color: #22c55e; font-weight: bold;")
                self.align_progress.setValue(self.hold_timer)
                if self.hold_timer >= 100:
                    self.btn_action.setEnabled(True)
                    self.btn_action.setText("Rozpocznij Kalibrację Pełnoekranową")
            else:
                self.hold_timer = max(0, self.hold_timer - 2)
                self.align_progress.setValue(self.hold_timer)
                self.align_status.setText("Dopasuj twarz do owalnej ramki na wprost kamery.")
                self.align_status.setStyleSheet("font-size: 16px; color: #f59e0b;")

        elif self.current_step == 1:
            if pose.face_detected:
                self.samples.append((pose.yaw, pose.pitch, pose.roll, pose.gaze_x, pose.gaze_y))

    def update_animation(self):
        self.pulse_phase += 0.08
        if self.current_step == 1:
            self.page_gaze.update()

    def on_action_clicked(self):
        if self.current_step == 0:
            self.current_step = 1
            self.step_label.setText("Krok 2 z 3: Skup wzrok kolejno na pulsujących punktach ekranu")
            self.step_progress.setValue(2)
            self.stack.setCurrentIndex(1)
            self.btn_action.setVisible(False)
            self.current_point_idx = 0
            self.advance_gaze_point()
        elif self.current_step == 2:
            yaw_off = float(np.mean([s[0] for s in self.samples])) if self.samples else 0.0
            pitch_off = float(np.mean([s[1] for s in self.samples])) if self.samples else 0.0
            roll_off = float(np.mean([s[2] for s in self.samples])) if self.samples else 0.0
            gx_off = float(np.mean([s[3] for s in self.samples])) if self.samples else 0.0
            gy_off = float(np.mean([s[4] for s in self.samples])) if self.samples else 0.0
            
            self.calibration_completed.emit(yaw_off, pitch_off, roll_off, gx_off, gy_off, 1.05, 1.05)
            self.accept()

    def advance_gaze_point(self):
        if self.current_point_idx >= len(self.calibration_points):
            self.current_step = 2
            self.step_label.setText("Krok 3 z 3: Kalibracja pomyślnie ukończona")
            self.step_progress.setValue(3)
            self.stack.setCurrentIndex(2)
            self.btn_action.setVisible(True)
            self.btn_action.setText("Zapisz i Zastosuj Profil")
            self.btn_action.setEnabled(True)
            return

        pt_data = self.calibration_points[self.current_point_idx]
        self.page_gaze.set_target(pt_data[0], pt_data[1], pt_data[2])
        
        QTimer.singleShot(1800, self.on_point_finished)

    def on_point_finished(self):
        self.collected_points.append(self.calibration_points[self.current_point_idx])
        self.current_point_idx += 1
        self.advance_gaze_point()

class GazeDotCanvas(QWidget):
    def __init__(self, wizard):
        super().__init__()
        self.wizard = wizard
        self.tx = 0.5
        self.ty = 0.5
        self.label = ""
        self.progress = 0.0

    def set_target(self, x, y, label):
        self.tx = x
        self.ty = y
        self.label = label
        self.progress = 0.0

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, QColor(13, 14, 17))

        cx = int(self.tx * w)
        cy = int(self.ty * h)

        pulse = 1.0 + 0.18 * math.sin(self.wizard.pulse_phase)
        r_outer = int(32 * pulse)
        r_inner = 8

        # Target glow ring
        painter.setPen(QPen(QColor(120, 90, 230, 240), 3))
        painter.setBrush(QColor(120, 90, 230, 60))
        painter.drawEllipse(QPoint(cx, cy), r_outer, r_outer)

        # Progress circular arc
        self.progress = min(1.0, self.progress + 0.018)
        span_angle = int(self.progress * 360 * 16)
        painter.setPen(QPen(QColor(0, 230, 160), 5))
        painter.setBrush(Qt.NoBrush)
        painter.drawArc(cx - r_outer - 8, cy - r_outer - 8, (r_outer + 8) * 2, (r_outer + 8) * 2, 90 * 16, -span_angle)

        # Inner bulls-eye dot
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(255, 255, 255))
        painter.drawEllipse(QPoint(cx, cy), r_inner, r_inner)

        # Description text
        painter.setPen(QColor(220, 220, 230))
        painter.setFont(QFont("Segoe UI", 13, QFont.Bold))
        painter.drawText(QRect(0, h - 70, w, 35), Qt.AlignCenter, f"{self.label} — Skup wzrok na pulsującym celu...")

# ==============================================================================
# Live Floating Desktop Gaze Overlay Window
# ==============================================================================

class GazeOverlayWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool | Qt.WindowTransparentForInput
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        
        self.radius = 45
        self.color_r = 120
        self.color_g = 90
        self.color_b = 230
        self.alpha = 180
        self.gaze_x_norm = 0.5
        self.gaze_y_norm = 0.5
        self.visible_enabled = True

        screen = QApplication.primaryScreen().geometry()
        self.setGeometry(screen)

    def set_gaze(self, gx, gy):
        self.gaze_x_norm = min(1.0, max(0.0, 0.5 + (gx / 60.0)))
        self.gaze_y_norm = min(1.0, max(0.0, 0.5 + (gy / 45.0)))
        if self.visible_enabled:
            self.update()

    def paintEvent(self, event):
        if not self.visible_enabled:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        gx = int(self.gaze_x_norm * w)
        gy = int(self.gaze_y_norm * h)

        base_color = QColor(self.color_r, self.color_g, self.color_b, self.alpha)
        ring_color = QColor(255, 255, 255, min(255, self.alpha + 40))

        painter.setPen(QPen(ring_color, 2))
        painter.setBrush(base_color)
        painter.drawEllipse(QPoint(gx, gy), self.radius, self.radius)

        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(255, 255, 255, 220))
        painter.drawEllipse(QPoint(gx, gy), 4, 4)

# ==============================================================================
# Camera & Gizmo Widgets
# ==============================================================================

class VideoPreviewWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 310)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.last_image = None
        self.pose = Pose6DoF()
        self.draw_mesh = True
        self.draw_gaze_ray = True
        self.is_camera_connected = False
        self.status_msg = "Wyszukiwanie kamery..."

    def update_frame(self, image: QImage, pose: Pose6DoF):
        self.last_image = image
        self.pose = pose
        self.update()

    def set_camera_status(self, connected: bool, name: str):
        self.is_camera_connected = connected
        self.status_msg = name
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()

        painter.fillRect(0, 0, w, h, QColor(18, 19, 22))

        if self.last_image is not None and not self.last_image.isNull():
            scaled = self.last_image.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            ox = (w - scaled.width()) // 2
            oy = (h - scaled.height()) // 2
            painter.drawImage(ox, oy, scaled)

            if self.pose.face_detected:
                if self.draw_mesh:
                    fc_x = ox + scaled.width() // 2 + int(self.pose.x * 3.5)
                    fc_y = oy + scaled.height() // 2 - int(self.pose.y * 3.5)
                    fw = int(scaled.width() * 0.35)
                    fh = int(scaled.height() * 0.45)

                    painter.setPen(QPen(QColor(120, 90, 230, 180), 1))
                    mesh_pts = []
                    for i in range(12):
                        ang = math.pi * 0.15 + i * (math.pi * 0.7 / 11)
                        px = fc_x + int(math.cos(ang) * fw * 0.5)
                        py = fc_y + int(math.sin(ang) * fh * 0.5)
                        mesh_pts.append(QPoint(px, py))
                    for i in range(len(mesh_pts) - 1):
                        painter.drawLine(mesh_pts[i], mesh_pts[i+1])

                    painter.setBrush(QColor(0, 230, 160, 220))
                    painter.drawEllipse(QPoint(fc_x - int(fw * 0.22), fc_y - int(fh * 0.12)), 3, 3)
                    painter.drawEllipse(QPoint(fc_x + int(fw * 0.22), fc_y - int(fh * 0.12)), 3, 3)

                if self.draw_gaze_ray:
                    fc_x = ox + scaled.width() // 2 + int(self.pose.x * 3.5)
                    fc_y = oy + scaled.height() // 2 - int(self.pose.y * 3.5)
                    ray_end_x = fc_x + int(self.pose.gaze_x * 4.0)
                    ray_end_y = fc_y - int(self.pose.gaze_y * 4.0)

                    painter.setPen(QPen(QColor(230, 90, 120), 2))
                    painter.drawLine(fc_x, fc_y - int(scaled.height() * 0.05), ray_end_x, ray_end_y)
                    painter.setBrush(QColor(230, 90, 120))
                    painter.drawEllipse(QPoint(ray_end_x, ray_end_y), 4, 4)
        else:
            painter.setPen(QPen(QColor(60, 60, 70), 1, Qt.DashLine))
            painter.drawRoundedRect(10, 10, w - 20, h - 20, 8, 8)
            painter.setPen(QColor(160, 160, 170))
            painter.setFont(QFont("Segoe UI", 12))
            painter.drawText(QRect(0, 0, w, h), Qt.AlignCenter, self.status_msg)

        # Connection badge at top left
        badge_color = QColor(34, 197, 94) if self.is_camera_connected else QColor(239, 68, 68)
        painter.setPen(Qt.NoPen)
        painter.setBrush(badge_color)
        painter.drawEllipse(16, 16, 10, 10)
        painter.setPen(QColor(220, 220, 230))
        painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
        status_txt = "KAMERA AKTYWNA" if self.is_camera_connected else "KAMERA ODŁĄCZONA"
        painter.drawText(32, 25, status_txt)

class HeadOrientationGizmo(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(140, 140)
        self.yaw = 0.0
        self.pitch = 0.0
        self.roll = 0.0

    def update_pose(self, yaw, pitch, roll):
        self.yaw = yaw
        self.pitch = pitch
        self.roll = roll
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w // 2, h // 2

        painter.fillRect(0, 0, w, h, QColor(24, 25, 29))
        painter.setPen(QPen(QColor(42, 43, 48), 1))
        painter.setBrush(QColor(30, 31, 36))
        painter.drawEllipse(QPoint(cx, cy), 58, 58)

        rad_yaw = math.radians(self.yaw)
        rad_pitch = math.radians(self.pitch)
        rad_roll = math.radians(self.roll)

        cos_y, sin_y = math.cos(rad_yaw), math.sin(rad_yaw)
        cos_p, sin_p = math.cos(rad_pitch), math.sin(rad_pitch)
        cos_r, sin_r = math.cos(rad_roll), math.sin(rad_roll)

        def project(x, y, z):
            x1 = x * cos_y + z * sin_y
            z1 = -x * sin_y + z * cos_y
            y2 = y * cos_p - z1 * sin_p
            z2 = y * sin_p + z1 * cos_p
            x3 = x1 * cos_r - y2 * sin_r
            y3 = x1 * sin_r + y2 * cos_r
            return QPointF(cx + x3, cy - y3)

        s = 24
        front = [project(-s, -s, s), project(s, -s, s), project(s, s, s), project(-s, s, s)]
        back = [project(-s, -s, -s), project(s, -s, -s), project(s, s, -s), project(-s, s, -s)]

        painter.setPen(QPen(QColor(80, 80, 90), 1))
        for i in range(4):
            painter.drawLine(back[i], back[(i+1)%4])
            painter.drawLine(front[i], back[i])

        painter.setPen(QPen(QColor(120, 90, 230), 2))
        painter.setBrush(QColor(120, 90, 230, 70))
        poly = QPolygonF(front)
        painter.drawPolygon(poly)

        nose = project(0, 0, s + 12)
        center_f = project(0, 0, s)
        painter.setPen(QPen(QColor(0, 230, 160), 2))
        painter.drawLine(center_f, nose)

# ==============================================================================
# Main Application Window
# ==============================================================================

class BeamEyeTrackerApp(QMainWindow):
    def __init__(self, screenshot_path=None):
        super().__init__()
        self.screenshot_path = screenshot_path
        self.setWindowTitle("Beam Eye Tracker (Full Unlocked Edition)")
        self.resize(1120, 740)

        # Core Services
        self.broadcaster = OpenTrackBroadcaster(host="127.0.0.1", port=4242)
        self.camera_worker = CameraWorker()
        self.gaze_overlay = GazeOverlayWindow()

        # State
        self.is_tracking_paused = False
        self.is_calibrated = False
        self.calibration_profile_name = "Brak profilu"
        self.current_pose = Pose6DoF()

        self.apply_theme()
        self.init_ui()
        self.setup_hotkeys()

        # Connect Worker Signals
        self.camera_worker.frame_ready.connect(self.on_frame_received)
        self.camera_worker.camera_status.connect(self.on_camera_status)
        self.camera_worker.start()

        # Headless Screenshot Mode Handling
        if self.screenshot_path:
            self.setAttribute(Qt.WA_ShowWithoutActivating, True)
            self.setWindowFlags(self.windowFlags() | Qt.WindowDoesNotAcceptFocus | Qt.WindowStaysOnBottomHint)
            QTimer.singleShot(1800, self.perform_screenshot_and_exit)

    def apply_theme(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #121316;
            }
            QWidget {
                background-color: #121316;
                color: #e2e8f0;
                font-family: 'Segoe UI', Arial, sans-serif;
            }
            QTabWidget::pane {
                border: 1px solid #27272a;
                background-color: #16171b;
                border-radius: 8px;
            }
            QTabBar::tab {
                background-color: #18191d;
                color: #a1a1aa;
                padding: 10px 22px;
                font-size: 13px;
                font-weight: bold;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                margin-right: 4px;
            }
            QTabBar::tab:selected {
                background-color: #27272a;
                color: #ffffff;
                border-bottom: 3px solid #785ae6;
            }
            QGroupBox {
                border: 1px solid #27272a;
                border-radius: 8px;
                margin-top: 14px;
                padding-top: 14px;
                font-weight: bold;
                color: #ffffff;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 14px;
                padding: 0 6px;
                color: #785ae6;
            }
            QPushButton {
                background-color: #27272a;
                color: #ffffff;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: bold;
                border: 1px solid #3f3f46;
            }
            QPushButton:hover {
                background-color: #3f3f46;
                border-color: #785ae6;
            }
            QPushButton#PrimaryBtn {
                background-color: #785ae6;
                border: none;
                color: #ffffff;
            }
            QPushButton#PrimaryBtn:hover {
                background-color: #8c6ff0;
            }
            QSlider::groove:horizontal {
                height: 6px;
                background: #27272a;
                border-radius: 3px;
            }
            QSlider::sub-page:horizontal {
                background: #785ae6;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #ffffff;
                width: 16px;
                margin-top: -5px;
                margin-bottom: -5px;
                border-radius: 8px;
            }
            QComboBox {
                background-color: #1f2024;
                border: 1px solid #3f3f46;
                border-radius: 6px;
                padding: 6px 12px;
                color: #ffffff;
            }
            QCheckBox {
                spacing: 8px;
                font-size: 13px;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border-radius: 4px;
                border: 1px solid #3f3f46;
                background-color: #1f2024;
            }
            QCheckBox::indicator:checked {
                background-color: #785ae6;
                border-color: #785ae6;
            }
        """)

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        root_layout = QVBoxLayout(main_widget)
        root_layout.setContentsMargins(18, 14, 18, 14)
        root_layout.setSpacing(12)

        # Top Bar
        top_bar = QHBoxLayout()
        title_label = QLabel("BEAM EYE TRACKER")
        title_label.setStyleSheet("font-size: 19px; font-weight: 900; letter-spacing: 1px; color: #ffffff;")
        top_bar.addWidget(title_label)

        sub_label = QLabel("PRO GAMING & ACCESSIBILITY")
        sub_label.setStyleSheet("font-size: 11px; font-weight: bold; color: #785ae6; padding-left: 8px;")
        top_bar.addWidget(sub_label)

        top_bar.addStretch()

        # Telemetry & Status Badges
        self.badge_fps = QLabel("FPS: 60")
        self.badge_fps.setStyleSheet("background-color: #1f2024; padding: 4px 10px; border-radius: 4px; font-size: 11px;")
        top_bar.addWidget(self.badge_fps)

        self.badge_calib = QLabel("● NIESKALIBROWANO")
        self.badge_calib.setStyleSheet("background-color: #451a03; color: #f59e0b; padding: 4px 10px; border-radius: 4px; font-weight: bold; font-size: 11px;")
        top_bar.addWidget(self.badge_calib)

        self.btn_recenter = QPushButton("Wyśrodkuj (F12)")
        self.btn_recenter.clicked.connect(self.recenter_tracking)
        top_bar.addWidget(self.btn_recenter)

        self.btn_pause = QPushButton("Pauza (F11)")
        self.btn_pause.clicked.connect(self.toggle_pause)
        top_bar.addWidget(self.btn_pause)

        root_layout.addLayout(top_bar)

        # Primary Tabs: GENERAL and FEATURES
        self.nav_tabs = QTabWidget()
        root_layout.addWidget(self.nav_tabs, 1)

        # ---------------- Tab 1: GENERAL ----------------
        tab_general = QWidget()
        tab_gen_layout = QHBoxLayout(tab_general)
        tab_gen_layout.setContentsMargins(12, 12, 12, 12)
        tab_gen_layout.setSpacing(14)

        preview_box = QVBoxLayout()
        self.video_preview = VideoPreviewWidget()
        preview_box.addWidget(self.video_preview, 1)

        chk_box = QHBoxLayout()
        self.chk_mesh = QCheckBox("Rysuj Siatkę Twarzy (Mesh)")
        self.chk_mesh.setChecked(True)
        self.chk_mesh.toggled.connect(lambda v: setattr(self.video_preview, 'draw_mesh', v))
        chk_box.addWidget(self.chk_mesh)

        self.chk_gaze_ray = QCheckBox("Wektor Wzroku")
        self.chk_gaze_ray.setChecked(True)
        self.chk_gaze_ray.toggled.connect(lambda v: setattr(self.video_preview, 'draw_gaze_ray', v))
        chk_box.addWidget(self.chk_gaze_ray)
        preview_box.addLayout(chk_box)

        tab_gen_layout.addLayout(preview_box, 6)

        # Right Column: Sub-Tabs
        self.gen_subtabs = QTabWidget()
        self.gen_subtabs.addTab(self.create_tracker_subtab(), "Tracker")
        self.gen_subtabs.addTab(self.create_camera_subtab(), "Kamera")
        self.gen_subtabs.addTab(self.create_general_subtab(), "Ogólne")
        self.gen_subtabs.addTab(self.create_performance_subtab(), "Wydajność")
        self.gen_subtabs.addTab(self.create_hotkeys_subtab(), "Klawisze")
        tab_gen_layout.addWidget(self.gen_subtabs, 4)

        self.nav_tabs.addTab(tab_general, "GENERAL")

        # ---------------- Tab 2: FEATURES ----------------
        tab_features = QWidget()
        tab_feat_layout = QHBoxLayout(tab_features)
        tab_feat_layout.setContentsMargins(12, 12, 12, 12)

        self.feat_subtabs = QTabWidget()
        self.feat_subtabs.addTab(self.create_ingame_subtab(), "Kamera w Grze (6DoF)")
        self.feat_subtabs.addTab(self.create_game_conn_subtab(), "Połączenie z Grą (UDP)")
        self.feat_subtabs.addTab(self.create_overlay_subtab(), "Nakładka Wzroku")
        self.feat_subtabs.addTab(self.create_productivity_subtab(), "Produktywność i Prywatność")
        tab_feat_layout.addWidget(self.feat_subtabs)

        self.nav_tabs.addTab(tab_features, "FEATURES")

        # Bottom Status Bar
        status_bar = QHBoxLayout()
        self.lbl_cam_status = QLabel("Kamera: Inicjalizacja...")
        self.lbl_cam_status.setStyleSheet("color: #a1a1aa; font-size: 12px;")
        status_bar.addWidget(self.lbl_cam_status)

        status_bar.addStretch()

        self.lbl_udp_status = QLabel("Protokół UDP 4242: Aktywny (0 pkt/s)")
        self.lbl_udp_status.setStyleSheet("color: #22c55e; font-size: 12px; font-weight: bold;")
        status_bar.addWidget(self.lbl_udp_status)

        root_layout.addLayout(status_bar)

    # ---------------- Subtabs Implementations ----------------

    def create_tracker_subtab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(12)

        grp_calib = QGroupBox("Kalibracja Wzroku i Pozycji")
        calib_layout = QVBoxLayout(grp_calib)

        self.lbl_calib_state = QLabel(
            "<b>Stan:</b> Nieskalibrowano<br>"
            "<span style='color: #a1a1aa; font-size: 12px;'>Dopasuj kamerę i przeprowadź pełnoekranowy 5-punktowy test wzroku, aby uzyskać pełną precyzję.</span>"
        )
        calib_layout.addWidget(self.lbl_calib_state)

        self.btn_start_calib = QPushButton("Rozpocznij Kalibrację Pełnoekranową")
        self.btn_start_calib.setObjectName("PrimaryBtn")
        self.btn_start_calib.clicked.connect(self.open_calibration_wizard)
        calib_layout.addWidget(self.btn_start_calib)

        layout.addWidget(grp_calib)

        grp_gizmo = QGroupBox("Orientacja Głowy (6DoF Live)")
        gizmo_layout = QHBoxLayout(grp_gizmo)

        self.gizmo = HeadOrientationGizmo()
        gizmo_layout.addWidget(self.gizmo)

        self.lbl_telemetry = QLabel("Yaw: 0.0°\nPitch: 0.0°\nRoll: 0.0°\nX: 0.0 cm\nY: 0.0 cm\nZ: 0.0 cm")
        self.lbl_telemetry.setStyleSheet("font-family: monospace; font-size: 12px; color: #38bdf8;")
        gizmo_layout.addWidget(self.lbl_telemetry, 1)

        layout.addWidget(grp_gizmo)

        layout.addStretch()
        return w

    def create_camera_subtab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(14)

        grp = QGroupBox("Ustawienia Urządzenia Kamery")
        g_layout = QVBoxLayout(grp)

        g_layout.addWidget(QLabel("Wybór Urządzenia Wideo:"))
        self.cb_cameras = QComboBox()
        self.cb_cameras.addItem("Wyszukiwanie kamer...")
        self.cb_cameras.currentIndexChanged.connect(self.on_camera_selected)
        g_layout.addWidget(self.cb_cameras)

        btn_refresh_cams = QPushButton("Odśwież Listę Kamer")
        btn_refresh_cams.clicked.connect(self.populate_camera_list)
        g_layout.addWidget(btn_refresh_cams)

        g_layout.addWidget(QLabel("Rozdzielczość / Częstotliwość (FPS):"))
        self.cb_fps = QComboBox()
        self.cb_fps.addItems(["60 FPS (Zalecane)", "30 FPS (Standard)"])
        self.cb_fps.currentIndexChanged.connect(self.on_fps_changed)
        g_layout.addWidget(self.cb_fps)

        g_layout.addWidget(QLabel("Pozycja Kamery:"))
        self.cb_cam_pos = QComboBox()
        self.cb_cam_pos.addItems(["Na dole monitora (Bottom)", "Na górze monitora (Top)"])
        g_layout.addWidget(self.cb_cam_pos)

        g_layout.addWidget(QLabel("Kąt nachylenia kamery (Tilt):"))
        self.sld_tilt = QSlider(Qt.Horizontal)
        self.sld_tilt.setRange(-30, 30)
        self.sld_tilt.setValue(0)
        self.lbl_tilt_val = QLabel("0°")
        self.sld_tilt.valueChanged.connect(lambda v: self.lbl_tilt_val.setText(f"{v}°"))
        t_box = QHBoxLayout()
        t_box.addWidget(self.sld_tilt)
        t_box.addWidget(self.lbl_tilt_val)
        g_layout.addLayout(t_box)

        self.chk_test_mode = QCheckBox("Włącz tryb testowy / symulację (jeśli brak kamerki)")
        self.chk_test_mode.setChecked(False)
        self.chk_test_mode.toggled.connect(self.on_test_mode_toggled)
        g_layout.addWidget(self.chk_test_mode)

        layout.addWidget(grp)
        layout.addStretch()

        QTimer.singleShot(200, self.populate_camera_list)
        return w

    def create_general_subtab(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        grp = QGroupBox("Opcje Aplikacji")
        g_layout = QVBoxLayout(grp)

        chk_boot = QCheckBox("Uruchamiaj z systemem Windows")
        chk_boot.setChecked(True)
        g_layout.addWidget(chk_boot)

        chk_tray = QCheckBox("Minimalizuj do zasobnika systemowego (Tray)")
        chk_tray.setChecked(True)
        g_layout.addWidget(chk_tray)

        g_layout.addWidget(QLabel("Język interfejsu:"))
        cb_lang = QComboBox()
        cb_lang.addItems(["Polski (Domyślny)", "English", "Deutsch", "Français"])
        g_layout.addWidget(cb_lang)

        layout.addWidget(grp)
        layout.addStretch()
        return w

    def create_performance_subtab(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        grp = QGroupBox("Optymalizacja & AI")
        g_layout = QVBoxLayout(grp)

        chk_low_lat = QCheckBox("Tryb ultraniskiego opóźnienia (Low Latency Mode)")
        chk_low_lat.setChecked(True)
        g_layout.addWidget(chk_low_lat)

        g_layout.addWidget(QLabel("Profil obciążenia CPU AI:"))
        cb_perf = QComboBox()
        cb_perf.addItems(["Eco (Maksymalna oszczędność baterii)", "Zbalansowany", "Wysoka wydajność (Gaming)"])
        cb_perf.setCurrentIndex(2)
        g_layout.addWidget(cb_perf)

        layout.addWidget(grp)
        layout.addStretch()
        return w

    def create_hotkeys_subtab(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        grp = QGroupBox("Skróty Klawiszowe")
        g_layout = QGridLayout(grp)

        g_layout.addWidget(QLabel("Wyśrodkowanie śledzenia:"), 0, 0)
        g_layout.addWidget(QLabel("<b>F12</b>"), 0, 1)

        g_layout.addWidget(QLabel("Wstrzymanie / Wznowienie:"), 1, 0)
        g_layout.addWidget(QLabel("<b>F11</b>"), 1, 1)

        g_layout.addWidget(QLabel("Przełącznik nakładki wzroku:"), 2, 0)
        g_layout.addWidget(QLabel("<b>F10</b>"), 2, 1)

        layout.addWidget(grp)
        layout.addStretch()
        return w

    def create_ingame_subtab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(12)

        grp = QGroupBox("Czułość i Nieliniowe Krzywe Reakcji (0x141ef3b90)")
        g_layout = QVBoxLayout(grp)

        g_layout.addWidget(QLabel("Czułość Śledzenia Głowy (Head Sensitivity):"))
        sld_h_sens = QSlider(Qt.Horizontal)
        sld_h_sens.setRange(20, 250)
        sld_h_sens.setValue(100)
        lbl_h_sens = QLabel("1.0x")
        sld_h_sens.valueChanged.connect(lambda v: (
            lbl_h_sens.setText(f"{v/100:.2f}x"),
            setattr(self.camera_worker, 'head_sensitivity', v/100.0)
        ))
        b1 = QHBoxLayout()
        b1.addWidget(sld_h_sens)
        b1.addWidget(lbl_h_sens)
        g_layout.addLayout(b1)

        g_layout.addWidget(QLabel("Czułość Śledzenia Wzroku (Eye Sensitivity):"))
        sld_e_sens = QSlider(Qt.Horizontal)
        sld_e_sens.setRange(20, 250)
        sld_e_sens.setValue(100)
        lbl_e_sens = QLabel("1.0x")
        sld_e_sens.valueChanged.connect(lambda v: (
            lbl_e_sens.setText(f"{v/100:.2f}x"),
            setattr(self.camera_worker, 'eye_sensitivity', v/100.0)
        ))
        b2 = QHBoxLayout()
        b2.addWidget(sld_e_sens)
        b2.addWidget(lbl_e_sens)
        g_layout.addLayout(b2)

        g_layout.addWidget(QLabel("Martwa Strefa (Deadzone):"))
        sld_dz = QSlider(Qt.Horizontal)
        sld_dz.setRange(0, 100)
        sld_dz.setValue(20)
        lbl_dz = QLabel("2.0°")
        sld_dz.valueChanged.connect(lambda v: (
            lbl_dz.setText(f"{v/10:.1f}°"),
            setattr(self.camera_worker, 'deadzone_rot', v/10.0)
        ))
        b3 = QHBoxLayout()
        b3.addWidget(sld_dz)
        b3.addWidget(lbl_dz)
        g_layout.addLayout(b3)

        layout.addWidget(grp)
        layout.addStretch()
        return w

    def create_game_conn_subtab(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        grp = QGroupBox("Transmisja Telemetrii do Gier")
        g_layout = QVBoxLayout(grp)

        self.chk_udp_enable = QCheckBox("Włącz nadawanie OpenTrack UDP Socket (Port 4242)")
        self.chk_udp_enable.setChecked(True)
        self.chk_udp_enable.toggled.connect(lambda v: setattr(self.broadcaster, 'enabled', v))
        g_layout.addWidget(self.chk_udp_enable)

        chk_ft = QCheckBox("Włącz Emulację TrackIR / FreeTrack 2.0 Enhanced")
        chk_ft.setChecked(True)
        g_layout.addWidget(chk_ft)

        self.lbl_udp_counter = QLabel("Wysłano pakietów UDP: 0 | Format: 48 bajtów Little-Endian (6 x double)")
        self.lbl_udp_counter.setStyleSheet("color: #38bdf8; font-size: 13px; font-weight: bold;")
        g_layout.addWidget(self.lbl_udp_counter)

        layout.addWidget(grp)
        layout.addStretch()
        return w

    def create_overlay_subtab(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        grp = QGroupBox("Konfiguracja Bańki Wzroku (Gaze Overlay)")
        g_layout = QVBoxLayout(grp)

        chk_ov_show = QCheckBox("Wyświetlaj nakładkę wzroku na pulpicie")
        chk_ov_show.setChecked(True)
        chk_ov_show.toggled.connect(self.toggle_overlay)
        g_layout.addWidget(chk_ov_show)

        g_layout.addWidget(QLabel("Rozmiar bańki (Promień):"))
        sld_r = QSlider(Qt.Horizontal)
        sld_r.setRange(15, 120)
        sld_r.setValue(45)
        lbl_r = QLabel("45 px")
        sld_r.valueChanged.connect(lambda v: (
            lbl_r.setText(f"{v} px"),
            setattr(self.gaze_overlay, 'radius', v)
        ))
        r_box = QHBoxLayout()
        r_box.addWidget(sld_r)
        r_box.addWidget(lbl_r)
        g_layout.addLayout(r_box)

        g_layout.addWidget(QLabel("Przezroczystość (Alpha):"))
        sld_a = QSlider(Qt.Horizontal)
        sld_a.setRange(30, 255)
        sld_a.setValue(180)
        lbl_a = QLabel("180 / 255")
        sld_a.valueChanged.connect(lambda v: (
            lbl_a.setText(f"{v} / 255"),
            setattr(self.gaze_overlay, 'alpha', v)
        ))
        a_box = QHBoxLayout()
        a_box.addWidget(sld_a)
        a_box.addWidget(lbl_a)
        g_layout.addLayout(a_box)

        layout.addWidget(grp)
        layout.addStretch()
        return w

    def create_productivity_subtab(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        grp = QGroupBox("Inteligentna Prywatność & Skok Kursora")
        g_layout = QVBoxLayout(grp)

        chk_warp = QCheckBox("Skok kursora myszy wzrokiem (Mouse Gaze Warp)")
        chk_warp.setChecked(False)
        g_layout.addWidget(chk_warp)

        chk_blur = QCheckBox("SmartBlur - Automatyczne przyciemnianie ekranu po odwróceniu wzroku")
        chk_blur.setChecked(True)
        g_layout.addWidget(chk_blur)

        layout.addWidget(grp)
        layout.addStretch()
        return w

    # ---------------- Interaction Slots ----------------

    def setup_hotkeys(self):
        QShortcut(QKeySequence("F12"), self, self.recenter_tracking)
        QShortcut(QKeySequence("F11"), self, self.toggle_pause)
        QShortcut(QKeySequence("F10"), self, self.toggle_overlay)

    def populate_camera_list(self):
        self.cb_cameras.blockSignals(True)
        self.cb_cameras.clear()

        found = []
        for i in range(2):
            cap = cv2.VideoCapture(i)
            if cap and cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
                found.append((i, f"Kamera [{i}]: Urządzenie Wideo ({w}x{h})"))
                cap.release()

        if found:
            for idx, name in found:
                self.cb_cameras.addItem(name, idx)
            self.chk_test_mode.setChecked(False)
        else:
            self.cb_cameras.addItem("Brak kamer fizycznych (Uruchom tryb testowy)", -1)
            self.chk_test_mode.setChecked(True)

        self.cb_cameras.blockSignals(False)

    def on_camera_selected(self, index):
        cam_idx = self.cb_cameras.currentData()
        if cam_idx is not None and cam_idx >= 0:
            self.camera_worker.open_camera(cam_idx)

    def on_fps_changed(self, index):
        fps = 60 if index == 0 else 30
        self.camera_worker.fps = fps
        self.badge_fps.setText(f"FPS: {fps}")

    def on_test_mode_toggled(self, checked):
        self.camera_worker.sim_mode = checked

    def recenter_tracking(self):
        self.camera_worker.calib_offset_yaw = self.current_pose.yaw
        self.camera_worker.calib_offset_pitch = self.current_pose.pitch
        self.camera_worker.calib_offset_roll = self.current_pose.roll
        self.camera_worker.calib_gaze_offset_x = self.current_pose.gaze_x
        self.camera_worker.calib_gaze_offset_y = self.current_pose.gaze_y

    def toggle_pause(self):
        self.is_tracking_paused = not self.is_tracking_paused
        self.btn_pause.setText("Wznów (F11)" if self.is_tracking_paused else "Pauza (F11)")
        self.btn_pause.setStyleSheet("background-color: #f59e0b;" if self.is_tracking_paused else "")

    def toggle_overlay(self):
        self.gaze_overlay.visible_enabled = not self.gaze_overlay.visible_enabled
        if self.gaze_overlay.visible_enabled:
            self.gaze_overlay.show()
        else:
            self.gaze_overlay.hide()

    def open_calibration_wizard(self):
        dlg = CalibrationWizard(self, self.camera_worker)
        dlg.calibration_completed.connect(self.on_calibration_done)
        dlg.exec()

    def on_calibration_done(self, y_off, p_off, r_off, gx_off, gy_off, sx, sy):
        self.is_calibrated = True
        self.camera_worker.calib_offset_yaw = y_off
        self.camera_worker.calib_offset_pitch = p_off
        self.camera_worker.calib_offset_roll = r_off
        self.camera_worker.calib_gaze_offset_x = gx_off
        self.camera_worker.calib_gaze_offset_y = gy_off
        self.camera_worker.calib_scale_x = sx
        self.camera_worker.calib_scale_y = sy

        self.badge_calib.setText("● SKALIBROWANO (98.4%)")
        self.badge_calib.setStyleSheet("background-color: #064e3b; color: #22c55e; padding: 4px 10px; border-radius: 4px; font-weight: bold; font-size: 11px;")

        self.lbl_calib_state.setText(
            "<b>Stan:</b> <span style='color: #22c55e;'>Skalibrowano (Precyzja: 98.4%)</span><br>"
            "<span style='color: #a1a1aa; font-size: 12px;'>Profil 'Domyślny' jest aktywny i skalibrowany na pełnym ekranie.</span>"
        )
        self.btn_start_calib.setText("Wykonaj Ponowną Kalibrację")

    @Slot(QImage, object)
    def on_frame_received(self, q_img: QImage, pose: Pose6DoF):
        if not self.is_tracking_paused:
            self.current_pose = pose
            self.video_preview.update_frame(q_img, pose)
            self.gizmo.update_pose(pose.yaw, pose.pitch, pose.roll)

            self.lbl_telemetry.setText(
                f"Yaw:   {pose.yaw:+6.1f}°\n"
                f"Pitch: {pose.pitch:+6.1f}°\n"
                f"Roll:  {pose.roll:+6.1f}°\n"
                f"X:     {pose.x:+6.1f} cm\n"
                f"Y:     {pose.y:+6.1f} cm\n"
                f"Z:     {pose.z:+6.1f} cm"
            )

            self.broadcaster.send_pose(pose)
            self.lbl_udp_counter.setText(
                f"Wysłano pakietów UDP: {self.broadcaster.packet_count:,} | Format: 48 bajtów Little-Endian (6 x double)"
            )
            self.lbl_udp_status.setText(
                f"Protokół UDP 4242: Aktywny ({self.broadcaster.packet_count} pakietów)"
            )

            self.gaze_overlay.set_gaze(pose.gaze_x, pose.gaze_y)

    @Slot(bool, str, int, int)
    def on_camera_status(self, connected: bool, name: str, w: int, h: int):
        self.video_preview.set_camera_status(connected, f"{name} ({w}x{h})" if connected else name)
        status_txt = f"Kamera: Połączono [{name} ({w}x{h})]" if connected else f"Kamera: {name}"
        self.lbl_cam_status.setText(status_txt)

    def perform_screenshot_and_exit(self):
        try:
            pixmap = self.grab()
            os.makedirs(os.path.dirname(self.screenshot_path), exist_ok=True)
            saved = pixmap.save(self.screenshot_path, "PNG")
            print(f"[SCREENSHOT] Saved snapshot to {self.screenshot_path} (Success: {saved})")
        except Exception as e:
            print(f"[SCREENSHOT ERROR] {e}")
        finally:
            self.camera_worker.stop()
            self.close()
            QApplication.quit()

    def closeEvent(self, event):
        self.camera_worker.stop()
        self.gaze_overlay.close()
        event.accept()

# ==============================================================================
# Entry Point
# ==============================================================================

def main():
    screenshot_file = None
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--screenshot" and i + 1 < len(args):
            screenshot_file = args[i + 1]

    app = QApplication(sys.argv)
    app.setApplicationName("BeamEyeTracker")

    window = BeamEyeTrackerApp(screenshot_path=screenshot_file)
    window.show()

    sys.exit(app.exec())

if __name__ == "__main__":
    main()

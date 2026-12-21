"""Custom preview and 3D head orientation telemetry widgets.

Follows the unified coordinate convention from ``app.core.models``:
- Head translation (cm): ``+x`` right, ``+y`` up, ``+z`` away from camera
- Head rotation (deg): ``+yaw`` right, ``+pitch`` up, ``+roll`` clockwise (right ear down)
- Gaze vector (screen-space Y-down): ``+gaze_x`` right, ``+gaze_y`` down
"""

from __future__ import annotations

import math
from typing import Optional

from PySide6.QtCore import QPoint, QPointF, QRect, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from app.core.models import Pose6DoF


class VideoPreviewWidget(QWidget):
    """Renders camera frames with MediaPipe face mesh/irises or Haar fallback overlays."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 310)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.last_image: Optional[QImage] = None
        self.pose: Pose6DoF = Pose6DoF()
        self.draw_mesh: bool = True
        self.draw_gaze_ray: bool = True
        self.is_camera_connected: bool = False
        self.status_msg: str = "Wyszukiwanie kamery..."

    def update_frame(self, image: QImage, pose: Pose6DoF) -> None:
        """Update displayed video frame and associated pose metadata."""
        self.last_image = image
        self.pose = pose
        self.update()

    def set_camera_status(self, connected: bool, name: str) -> None:
        """Update connection indicator state and status message."""
        self.is_camera_connected = bool(connected)
        self.status_msg = str(name)
        self.update()

    @staticmethod
    def _map_point(
        px: float,
        py: float,
        ox: int,
        oy: int,
        scale_x: float,
        scale_y: float,
    ) -> QPoint:
        return QPoint(
            ox + int(round(px * scale_x)),
            oy + int(round(py * scale_y)),
        )

    @staticmethod
    def _map_pointf(
        px: float,
        py: float,
        ox: int,
        oy: int,
        scale_x: float,
        scale_y: float,
    ) -> QPointF:
        return QPointF(
            float(ox) + float(px) * scale_x,
            float(oy) + float(py) * scale_y,
        )

    @staticmethod
    def _map_rect(
        rect: tuple[int, int, int, int],
        ox: int,
        oy: int,
        scale_x: float,
        scale_y: float,
    ) -> QRect:
        rx, ry, rw, rh = rect
        return QRect(
            ox + int(round(rx * scale_x)),
            oy + int(round(ry * scale_y)),
            max(1, int(round(rw * scale_x))),
            max(1, int(round(rh * scale_y))),
        )

    def _draw_mesh_contours(
        self,
        painter: QPainter,
        ox: int,
        oy: int,
        scale_x: float,
        scale_y: float,
        is_blinking: bool,
    ) -> None:
        """Draw lightweight MediaPipe/sim face contours (oval, eyes, brows, nose, lips)."""
        contours = self.pose.mesh_contours or []
        for idx, contour in enumerate(contours):
            if len(contour) < 2:
                continue

            if idx == 0:
                # Face oval
                pen = QPen(QColor(120, 90, 230, 185), 1.6)
            elif idx in (1, 2):
                # Left & right eye outlines — dimmed during blink
                if is_blinking:
                    pen = QPen(QColor(245, 158, 11, 120), 1.5, Qt.DashLine)
                else:
                    pen = QPen(QColor(56, 189, 248, 215), 1.6)
            elif idx in (3, 4):
                # Eyebrows
                pen = QPen(QColor(167, 139, 250, 155), 1.3)
            elif idx in (5, 6):
                # Nose bridge & base
                pen = QPen(QColor(148, 163, 184, 150), 1.2)
            else:
                # Lips and any additional contours
                pen = QPen(QColor(192, 132, 252, 160), 1.3)

            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            poly = QPolygonF(
                [
                    self._map_pointf(pt[0], pt[1], ox, oy, scale_x, scale_y)
                    for pt in contour
                ]
            )
            painter.drawPolyline(poly)

    def _draw_haar_fallback(
        self,
        painter: QPainter,
        face_rect_w: Optional[QRect],
        left_pupil_w: Optional[QPoint],
        right_pupil_w: Optional[QPoint],
        ox: int,
        oy: int,
        scale_x: float,
        scale_y: float,
    ) -> None:
        """Draw classic Haar bounding box, eye sockets, and pupils when mesh_contours absent."""
        if face_rect_w is not None:
            painter.setPen(QPen(QColor(120, 90, 230, 190), 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(face_rect_w, 8, 8)

            fc_x = face_rect_w.center().x()
            fc_y = face_rect_w.center().y()
            fw = face_rect_w.width()
            fh = face_rect_w.height()
            painter.setPen(QPen(QColor(120, 90, 230, 130), 1))
            mesh_pts: list[QPoint] = []
            for i in range(12):
                ang = math.pi * 0.15 + i * (math.pi * 0.7 / 11.0)
                px = fc_x + int(round(math.cos(ang) * fw * 0.45))
                py = fc_y + int(round(math.sin(ang) * fh * 0.45))
                mesh_pts.append(QPoint(px, py))
            for i in range(len(mesh_pts) - 1):
                painter.drawLine(mesh_pts[i], mesh_pts[i + 1])

        painter.setPen(QPen(QColor(56, 189, 248, 170), 1))
        painter.setBrush(Qt.NoBrush)
        if self.pose.left_eye_rect is not None:
            painter.drawRect(
                self._map_rect(self.pose.left_eye_rect, ox, oy, scale_x, scale_y)
            )
        if self.pose.right_eye_rect is not None:
            painter.drawRect(
                self._map_rect(self.pose.right_eye_rect, ox, oy, scale_x, scale_y)
            )

        painter.setPen(QPen(QColor(0, 230, 160, 240), 1))
        painter.setBrush(QColor(0, 230, 160, 220))
        for pupil_pt in (left_pupil_w, right_pupil_w):
            if pupil_pt is not None:
                painter.drawEllipse(pupil_pt, 4, 4)

    def _draw_irises(
        self,
        painter: QPainter,
        left_iris_w: Optional[QPointF],
        right_iris_w: Optional[QPointF],
        is_blinking: bool,
    ) -> None:
        """Draw crisp iris rings and center dots (dimmed during blink)."""
        ring_color = (
            QColor(245, 158, 11, 110) if is_blinking else QColor(0, 230, 160, 235)
        )
        fill_color = (
            QColor(245, 158, 11, 45) if is_blinking else QColor(0, 230, 160, 70)
        )
        dot_color = (
            QColor(245, 158, 11, 150) if is_blinking else QColor(255, 255, 255, 235)
        )

        for iris_pt in (left_iris_w, right_iris_w):
            if iris_pt is None:
                continue
            painter.setPen(QPen(ring_color, 1.8))
            painter.setBrush(fill_color)
            painter.drawEllipse(iris_pt, 6.0, 6.0)
            painter.setPen(Qt.NoPen)
            painter.setBrush(dot_color)
            painter.drawEllipse(iris_pt, 2.2, 2.2)

    def _draw_tracking_overlay(
        self,
        painter: QPainter,
        ox: int,
        oy: int,
        scaled_w: int,
        scaled_h: int,
        src_w: int,
        src_h: int,
    ) -> None:
        scale_x = float(scaled_w) / float(max(1, src_w))
        scale_y = float(scaled_h) / float(max(1, src_h))
        is_blinking = bool(self.pose.is_blinking)

        face_rect_w: Optional[QRect] = None
        if self.pose.face_rect is not None:
            face_rect_w = self._map_rect(
                self.pose.face_rect, ox, oy, scale_x, scale_y
            )

        left_iris_w: Optional[QPointF] = (
            self._map_pointf(
                self.pose.left_iris_center[0],
                self.pose.left_iris_center[1],
                ox,
                oy,
                scale_x,
                scale_y,
            )
            if self.pose.left_iris_center is not None
            else None
        )
        right_iris_w: Optional[QPointF] = (
            self._map_pointf(
                self.pose.right_iris_center[0],
                self.pose.right_iris_center[1],
                ox,
                oy,
                scale_x,
                scale_y,
            )
            if self.pose.right_iris_center is not None
            else None
        )

        left_pupil_w: Optional[QPoint] = (
            self._map_point(
                self.pose.left_pupil[0],
                self.pose.left_pupil[1],
                ox,
                oy,
                scale_x,
                scale_y,
            )
            if self.pose.left_pupil is not None
            else None
        )
        right_pupil_w: Optional[QPoint] = (
            self._map_point(
                self.pose.right_pupil[0],
                self.pose.right_pupil[1],
                ox,
                oy,
                scale_x,
                scale_y,
            )
            if self.pose.right_pupil is not None
            else None
        )

        if self.draw_mesh:
            if self.pose.mesh_contours:
                self._draw_mesh_contours(
                    painter, ox, oy, scale_x, scale_y, is_blinking
                )
                self._draw_irises(painter, left_iris_w, right_iris_w, is_blinking)
            else:
                self._draw_haar_fallback(
                    painter,
                    face_rect_w,
                    left_pupil_w,
                    right_pupil_w,
                    ox,
                    oy,
                    scale_x,
                    scale_y,
                )
                if left_iris_w is not None or right_iris_w is not None:
                    self._draw_irises(
                        painter, left_iris_w, right_iris_w, is_blinking
                    )
                elif self.pose.landmarks:
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(QColor(120, 90, 230, 190))
                    for lm_x, lm_y in self.pose.landmarks:
                        pt = self._map_point(
                            lm_x, lm_y, ox, oy, scale_x, scale_y
                        )
                        painter.drawEllipse(pt, 2, 2)

        if self.draw_gaze_ray:
            # Anchor gaze ray at iris midpoint -> pupil midpoint -> face center
            if left_iris_w is not None and right_iris_w is not None:
                origin_x = int(round((left_iris_w.x() + right_iris_w.x()) * 0.5))
                origin_y = int(round((left_iris_w.y() + right_iris_w.y()) * 0.5))
            elif left_pupil_w is not None and right_pupil_w is not None:
                origin_x = (left_pupil_w.x() + right_pupil_w.x()) // 2
                origin_y = (left_pupil_w.y() + right_pupil_w.y()) // 2
            elif face_rect_w is not None:
                origin_x = face_rect_w.center().x()
                origin_y = face_rect_w.top() + int(
                    round(face_rect_w.height() * 0.36)
                )
            else:
                origin_x = ox + scaled_w // 2 + int(round(self.pose.x * 3.5))
                origin_y = oy + scaled_h // 2 - int(round(self.pose.y * 3.5))

            # Unified screen-space Y-down convention: +gaze_x right, +gaze_y down
            ray_end_x = origin_x + int(round(self.pose.gaze_x * 4.0))
            ray_end_y = origin_y + int(round(self.pose.gaze_y * 4.0))

            # Clamp ray endpoint inside drawn video bounds
            ray_end_x = max(ox, min(ox + scaled_w, ray_end_x))
            ray_end_y = max(oy, min(oy + scaled_h, ray_end_y))

            if is_blinking:
                painter.setPen(QPen(QColor(230, 90, 120, 110), 1.5, Qt.DashLine))
                painter.setBrush(QColor(230, 90, 120, 110))
            else:
                painter.setPen(QPen(QColor(230, 90, 120), 2))
                painter.setBrush(QColor(230, 90, 120))
            painter.drawLine(origin_x, origin_y, ray_end_x, ray_end_y)
            painter.drawEllipse(QPoint(ray_end_x, ray_end_y), 4, 4)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()

        painter.fillRect(0, 0, w, h, QColor(18, 19, 22))

        if self.last_image is not None and not self.last_image.isNull():
            scaled = self.last_image.scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            ox = (w - scaled.width()) // 2
            oy = (h - scaled.height()) // 2
            painter.drawImage(ox, oy, scaled)

            if self.pose.face_detected:
                self._draw_tracking_overlay(
                    painter,
                    ox,
                    oy,
                    scaled.width(),
                    scaled.height(),
                    self.last_image.width(),
                    self.last_image.height(),
                )
        else:
            painter.setPen(QPen(QColor(60, 60, 70), 1, Qt.DashLine))
            painter.drawRoundedRect(10, 10, w - 20, h - 20, 8, 8)
            painter.setPen(QColor(160, 160, 170))
            painter.setFont(QFont("Segoe UI", 12))
            painter.drawText(QRect(0, 0, w, h), Qt.AlignCenter, self.status_msg)

        # Connection badge at top left
        badge_color = (
            QColor(34, 197, 94) if self.is_camera_connected else QColor(239, 68, 68)
        )
        painter.setPen(Qt.NoPen)
        painter.setBrush(badge_color)
        painter.drawEllipse(16, 16, 10, 10)
        painter.setPen(QColor(220, 220, 230))
        painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
        status_txt = (
            "KAMERA AKTYWNA" if self.is_camera_connected else "KAMERA ODŁĄCZONA"
        )
        painter.drawText(32, 25, status_txt)

        # Subtle blink indicator at top right when eyes are blinking
        if self.pose.face_detected and self.pose.is_blinking:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(245, 158, 11, 160))
            painter.drawRoundedRect(w - 114, 12, 100, 20, 4, 4)
            painter.setPen(QColor(18, 19, 22))
            painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
            painter.drawText(
                QRect(w - 114, 12, 100, 20), Qt.AlignCenter, "MRUGNIĘCIE"
            )

        painter.end()


class HeadOrientationGizmo(QWidget):
    """140x140 3D wireframe cube visualizing live head yaw/pitch/roll orientation."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(140, 140)
        self.yaw: float = 0.0
        self.pitch: float = 0.0
        self.roll: float = 0.0

    def update_pose(self, yaw: float, pitch: float, roll: float) -> None:
        self.yaw = float(yaw)
        self.pitch = float(pitch)
        self.roll = float(roll)
        self.update()

    def paintEvent(self, event) -> None:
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

        def project(x: float, y: float, z: float) -> QPointF:
            # +yaw turns nose right (+x)
            x1 = x * cos_y + z * sin_y
            z1 = -x * sin_y + z * cos_y
            # +pitch tilts nose up (+y)
            y2 = y * cos_p + z1 * sin_p
            # +roll tilts clockwise (right ear down)
            x3 = x1 * cos_r + y2 * sin_r
            y3 = -x1 * sin_r + y2 * cos_r
            return QPointF(cx + x3, cy - y3)

        s = 24.0
        front = [
            project(-s, -s, s),
            project(s, -s, s),
            project(s, s, s),
            project(-s, s, s),
        ]
        back = [
            project(-s, -s, -s),
            project(s, -s, -s),
            project(s, s, -s),
            project(-s, s, -s),
        ]

        painter.setPen(QPen(QColor(80, 80, 90), 1))
        for i in range(4):
            painter.drawLine(back[i], back[(i + 1) % 4])
            painter.drawLine(front[i], back[i])

        painter.setPen(QPen(QColor(120, 90, 230), 2))
        painter.setBrush(QColor(120, 90, 230, 70))
        painter.drawPolygon(QPolygonF(front))

        nose = project(0.0, 0.0, s + 12.0)
        center_f = project(0.0, 0.0, s)
        painter.setPen(QPen(QColor(0, 230, 160), 2))
        painter.drawLine(center_f, nose)
        painter.end()

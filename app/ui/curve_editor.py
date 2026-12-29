"""Interactive graphical 6DoF response curve editor widget for Beam Eye Tracker."""

from __future__ import annotations

import math
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from app.config.i18n import DEFAULT_LANGUAGE, tr
from app.config.mechanics_loader import MechanicsConfig
from app.config.settings_store import AppSettings
from app.core.curves import (
    default_control_points_for_axis,
    evaluate_custom_curve,
    sample_axis_curve,
)

ROTATION_AXES = ("yaw", "pitch", "roll")


class ResponseCurveEditorWidget(QWidget):
    """Interactive dark-themed 2D response curve canvas for one 6DoF axis.

    Mouse interactions:
    - Left-drag on a control point: promotes a parametric curve to editable
      points on first drag, clamps within ``[0..max_in] x [0..max_out]``,
      locks point ``0`` to ``x = 0.0``, keeps monotonic ``x`` spacing
      (``>= 0.5``), and emits ``curve_changed(axis, points)`` live.
    - Double-click LMB on the plot area: inserts a new control point (up to
      8 points) and emits ``curve_changed``.
    - Right-click (RMB) on a control point (``idx > 0`` when ``> 2`` points):
      removes that control point and emits ``curve_changed``.
    """

    curve_changed = Signal(str, list)

    MAX_CONTROL_POINTS: int = 8
    MIN_POINT_SPACING_X: float = 0.5
    HIT_RADIUS_PX: float = 12.0
    LIVE_UPDATE_EPS: float = 0.08

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(QSize(340, 220))
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)

        self._axis: str = "yaw"
        self._lang: str = DEFAULT_LANGUAGE
        self._max_in: float = 45.0
        self._max_out: float = 90.0
        self._axis_enabled: bool = True
        self._is_custom: bool = False

        self._curve_xs: list[float] = [0.0, 45.0]
        self._curve_ys: list[float] = [0.0, 90.0]
        self._control_points: list[tuple[float, float]] = [
            (0.0, 0.0),
            (11.25, 16.0),
            (22.5, 38.0),
            (33.75, 64.0),
            (45.0, 90.0),
        ]

        self._live_point: Optional[tuple[float, float]] = None
        self._hover_index: Optional[int] = None
        self._drag_index: Optional[int] = None

    def sizeHint(self) -> QSize:
        return QSize(420, 235)

    @property
    def axis(self) -> str:
        return self._axis

    @property
    def is_custom_curve(self) -> bool:
        return self._is_custom

    @property
    def control_points(self) -> list[tuple[float, float]]:
        return list(self._control_points)

    def set_context(
        self,
        axis: str,
        settings: AppSettings,
        mechanics: Optional[MechanicsConfig] = None,
        lang: str = DEFAULT_LANGUAGE,
    ) -> None:
        """Bind the editor to ``axis`` and refresh curve samples & control points."""
        key = str(axis).strip().lower() or "yaw"
        axis_switched = key != self._axis
        self._axis = key
        self._lang = str(lang or DEFAULT_LANGUAGE).strip().lower()

        xs, ys, max_in, max_out = sample_axis_curve(
            key, settings, mechanics, num_samples=64
        )
        self._curve_xs = list(xs)
        self._curve_ys = list(ys)
        self._max_in = max(1.0, float(max_in))
        self._max_out = max(1.0, float(max_out))

        axis_cfgs = getattr(settings, "axis_configs", None)
        cfg = axis_cfgs.get(key) if isinstance(axis_cfgs, dict) else None
        self._axis_enabled = bool(cfg.enabled) if cfg is not None else True

        if cfg is not None and cfg.curve_points:
            self._is_custom = True
            pts = [
                (
                    max(0.0, min(self._max_in, float(px))),
                    max(0.0, min(self._max_out, float(py))),
                )
                for px, py in cfg.curve_points
            ]
            pts.sort(key=lambda p: p[0])
            if not pts or pts[0][0] > 1e-3:
                pts.insert(0, (0.0, 0.0))
            self._control_points = pts
        else:
            self._is_custom = False
            self._control_points = default_control_points_for_axis(
                key, settings, mechanics, num_points=5
            )

        if axis_switched:
            self._drag_index = None
            self._hover_index = None
            self._live_point = None
            self.unsetCursor()
        elif self._drag_index is not None and self._drag_index >= len(
            self._control_points
        ):
            self._drag_index = None

        self.update()

    def set_live_point(self, raw_in_abs: float, out_abs: float) -> None:
        """Update the live telemetry marker ``(|raw_in|, |out|)`` on the graph."""
        rx = float(raw_in_abs)
        oy = float(out_abs)
        if not (math.isfinite(rx) and math.isfinite(oy)):
            return
        nx = max(0.0, min(self._max_in, abs(rx)))
        ny = max(0.0, min(self._max_out, abs(oy)))

        prev = self._live_point
        self._live_point = (nx, ny)
        if not self.isVisible():
            return
        if (
            prev is None
            or abs(nx - prev[0]) >= self.LIVE_UPDATE_EPS
            or abs(ny - prev[1]) >= self.LIVE_UPDATE_EPS
        ):
            self.update()

    def clear_live_point(self) -> None:
        if self._live_point is not None:
            self._live_point = None
            self.update()

    # ---------------- Coordinate Helpers ----------------

    def _plot_rect(self) -> QRectF:
        left = 50.0
        top = 18.0
        right = 18.0
        bottom = 34.0
        w = max(40.0, float(self.width()) - left - right)
        h = max(40.0, float(self.height()) - top - bottom)
        return QRectF(left, top, w, h)

    def _data_to_screen(self, x: float, y: float) -> QPointF:
        rect = self._plot_rect()
        nx = max(0.0, min(1.0, float(x) / max(1e-6, self._max_in)))
        ny = max(0.0, min(1.0, float(y) / max(1e-6, self._max_out)))
        sx = rect.left() + nx * rect.width()
        sy = rect.bottom() - ny * rect.height()
        return QPointF(sx, sy)

    def _screen_to_data(self, pos: QPointF) -> tuple[float, float]:
        rect = self._plot_rect()
        nx = (pos.x() - rect.left()) / max(1e-6, rect.width())
        ny = (rect.bottom() - pos.y()) / max(1e-6, rect.height())
        dx = max(0.0, min(self._max_in, nx * self._max_in))
        dy = max(0.0, min(self._max_out, ny * self._max_out))
        return (dx, dy)

    def _find_hit_point(self, pos: QPointF) -> Optional[int]:
        best_idx: Optional[int] = None
        best_dist_sq = self.HIT_RADIUS_PX * self.HIT_RADIUS_PX
        for idx, (px, py) in enumerate(self._control_points):
            sp = self._data_to_screen(px, py)
            dx = pos.x() - sp.x()
            dy = pos.y() - sp.y()
            d2 = dx * dx + dy * dy
            if d2 <= best_dist_sq:
                best_dist_sq = d2
                best_idx = idx
        return best_idx

    def _rebuild_custom_samples(self) -> None:
        n = 64
        xs = [self._max_in * i / (n - 1) for i in range(n)]
        if not self._axis_enabled:
            ys = [0.0 for _ in xs]
        else:
            ys = [
                abs(evaluate_custom_curve(x, self._control_points, self._max_out))
                for x in xs
            ]
        self._curve_xs = xs
        self._curve_ys = ys

    def _promote_to_custom(self) -> None:
        if self._is_custom:
            return
        self._is_custom = True
        if not self._control_points:
            self._control_points = [(0.0, 0.0), (self._max_in, self._max_out)]
        elif self._control_points[0][0] > 1e-3:
            self._control_points.insert(0, (0.0, 0.0))

    def _unit_suffix(self) -> str:
        return "°" if self._axis in ROTATION_AXES else " cm"

    def _axis_titles(self) -> tuple[str, str]:
        if self._axis in ROTATION_AXES:
            return (
                tr("curve_axis_in_deg", self._lang),
                tr("curve_axis_out_deg", self._lang),
            )
        return (
            tr("curve_axis_in_cm", self._lang),
            tr("curve_axis_out_cm", self._lang),
        )

    # ---------------- Mouse Interaction ----------------

    def mousePressEvent(self, event) -> None:
        pos = event.position()
        hit = self._find_hit_point(pos)

        if event.button() == Qt.LeftButton:
            if hit is not None:
                self._drag_index = hit
                self._hover_index = hit
                self.setCursor(Qt.ClosedHandCursor)
                self.update()
                event.accept()
                return
        elif event.button() == Qt.RightButton:
            if (
                hit is not None
                and hit > 0
                and len(self._control_points) > 2
            ):
                self._promote_to_custom()
                self._control_points.pop(hit)
                self._drag_index = None
                self._hover_index = self._find_hit_point(pos)
                self._rebuild_custom_samples()
                self.curve_changed.emit(self._axis, list(self._control_points))
                self.update()
                event.accept()
                return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()

        if self._drag_index is not None and 0 <= self._drag_index < len(
            self._control_points
        ):
            idx = self._drag_index
            dx, dy = self._screen_to_data(pos)

            if idx == 0:
                dx = 0.0
                if dy < self._max_out * 0.015:
                    dy = 0.0
            else:
                prev_x = self._control_points[idx - 1][0]
                min_x = min(self._max_in, prev_x + self.MIN_POINT_SPACING_X)
                if idx + 1 < len(self._control_points):
                    next_x = self._control_points[idx + 1][0]
                    max_x = max(min_x, next_x - self.MIN_POINT_SPACING_X)
                else:
                    max_x = self._max_in
                dx = max(min_x, min(max_x, dx))

            dy = max(0.0, min(self._max_out, dy))
            new_pt = (round(dx, 2), round(dy, 2))
            if new_pt != self._control_points[idx]:
                self._promote_to_custom()
                self._control_points[idx] = new_pt
                self._rebuild_custom_samples()
                self.curve_changed.emit(self._axis, list(self._control_points))
            self.update()
            event.accept()
            return

        hit = self._find_hit_point(pos)
        if hit != self._hover_index:
            self._hover_index = hit
            if hit is not None:
                self.setCursor(Qt.OpenHandCursor)
            else:
                self.unsetCursor()
            self.update()

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._drag_index is not None:
            self._drag_index = None
            hit = self._find_hit_point(event.position())
            self._hover_index = hit
            if hit is not None:
                self.setCursor(Qt.OpenHandCursor)
            else:
                self.unsetCursor()
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() != Qt.LeftButton:
            super().mouseDoubleClickEvent(event)
            return

        pos = event.position()
        rect = self._plot_rect().adjusted(-8.0, -8.0, 8.0, 8.0)
        if not rect.contains(pos):
            super().mouseDoubleClickEvent(event)
            return

        if self._find_hit_point(pos) is not None:
            event.accept()
            return

        if len(self._control_points) >= self.MAX_CONTROL_POINTS:
            event.accept()
            return

        dx, dy = self._screen_to_data(pos)
        dx = max(self.MIN_POINT_SPACING_X, min(self._max_in, dx))
        dy = max(0.0, min(self._max_out, dy))

        # Respect minimum horizontal spacing from existing control points
        if any(
            abs(dx - px) < self.MIN_POINT_SPACING_X
            for px, _ in self._control_points
        ):
            event.accept()
            return

        self._promote_to_custom()
        self._control_points.append((round(dx, 2), round(dy, 2)))
        self._control_points.sort(key=lambda p: p[0])
        self._rebuild_custom_samples()
        self.curve_changed.emit(self._axis, list(self._control_points))
        self.update()
        event.accept()

    def leaveEvent(self, event) -> None:
        if self._drag_index is None and self._hover_index is not None:
            self._hover_index = None
            self.unsetCursor()
            self.update()
        super().leaveEvent(event)

    # ---------------- Painting ----------------

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        outer = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        painter.setPen(QPen(QColor("#27272a"), 1.0))
        painter.setBrush(QColor("#14151a"))
        painter.drawRoundedRect(outer, 8.0, 8.0)

        rect = self._plot_rect()
        self._paint_grid_and_axes(painter, rect)
        self._paint_curve(painter, rect)
        self._paint_live_point(painter, rect)
        self._paint_control_points(painter)
        self._paint_active_tooltip(painter, rect)

        painter.end()

    def _paint_grid_and_axes(self, painter: QPainter, rect: QRectF) -> None:
        # Plot area subtle fill
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#111217"))
        painter.drawRect(rect)

        grid_pen = QPen(QColor("#27272a"), 1.0, Qt.DotLine)
        tick_font = QFont()
        tick_font.setPixelSize(10)
        painter.setFont(tick_font)

        steps = 4
        for i in range(steps + 1):
            frac = i / steps
            # Vertical grid line & X tick label
            gx = rect.left() + frac * rect.width()
            painter.setPen(grid_pen if 0 < i < steps else QPen(QColor("#27272a"), 1.0))
            painter.drawLine(QPointF(gx, rect.top()), QPointF(gx, rect.bottom()))

            x_val = frac * self._max_in
            painter.setPen(QColor("#71717a"))
            painter.drawText(
                QRectF(gx - 22.0, rect.bottom() + 2.0, 44.0, 14.0),
                Qt.AlignHCenter | Qt.AlignTop,
                f"{x_val:.0f}",
            )

            # Horizontal grid line & Y tick label
            gy = rect.bottom() - frac * rect.height()
            painter.setPen(grid_pen if 0 < i < steps else QPen(QColor("#27272a"), 1.0))
            painter.drawLine(QPointF(rect.left(), gy), QPointF(rect.right(), gy))

            y_val = frac * self._max_out
            painter.setPen(QColor("#71717a"))
            painter.drawText(
                QRectF(4.0, gy - 7.0, rect.left() - 10.0, 14.0),
                Qt.AlignRight | Qt.AlignVCenter,
                f"{y_val:.0f}",
            )

        # Diagonal reference line
        ref_pen = QPen(QColor(113, 113, 122, 45), 1.0, Qt.DashLine)
        painter.setPen(ref_pen)
        painter.drawLine(
            QPointF(rect.left(), rect.bottom()),
            QPointF(rect.right(), rect.top()),
        )

        # Axis titles
        in_title, out_title = self._axis_titles()
        title_font = QFont()
        title_font.setPixelSize(10)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(QColor("#a1a1aa"))

        painter.drawText(
            QRectF(rect.left(), self.height() - 16.0, rect.width(), 14.0),
            Qt.AlignHCenter | Qt.AlignBottom,
            in_title,
        )

        painter.save()
        painter.translate(12.0, rect.center().y())
        painter.rotate(-90.0)
        painter.drawText(
            QRectF(-rect.height() / 2.0, -8.0, rect.height(), 16.0),
            Qt.AlignCenter,
            out_title,
        )
        painter.restore()

    def _paint_curve(self, painter: QPainter, rect: QRectF) -> None:
        if len(self._curve_xs) < 2 or len(self._curve_xs) != len(self._curve_ys):
            return

        line_path = QPainterPath()
        first_pt = self._data_to_screen(self._curve_xs[0], self._curve_ys[0])
        line_path.moveTo(first_pt)
        for x, y in zip(self._curve_xs[1:], self._curve_ys[1:]):
            line_path.lineTo(self._data_to_screen(x, y))

        # Soft violet fill beneath the response curve
        fill_path = QPainterPath(line_path)
        last_pt = self._data_to_screen(self._curve_xs[-1], self._curve_ys[-1])
        fill_path.lineTo(QPointF(last_pt.x(), rect.bottom()))
        fill_path.lineTo(QPointF(first_pt.x(), rect.bottom()))
        fill_path.closeSubpath()

        grad = QLinearGradient(rect.left(), rect.top(), rect.left(), rect.bottom())
        top_alpha = 85 if self._axis_enabled else 25
        grad.setColorAt(0.0, QColor(120, 90, 230, top_alpha))
        grad.setColorAt(1.0, QColor(120, 90, 230, 8))
        painter.setPen(Qt.NoPen)
        painter.setBrush(grad)
        painter.drawPath(fill_path)

        # Primary purple curve stroke
        stroke_color = QColor("#785ae6") if self._axis_enabled else QColor(120, 90, 230, 110)
        stroke_style = Qt.SolidLine if self._axis_enabled else Qt.DashLine
        painter.setPen(QPen(stroke_color, 2.5, stroke_style, Qt.RoundCap, Qt.RoundJoin))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(line_path)

    def _paint_live_point(self, painter: QPainter, rect: QRectF) -> None:
        if self._live_point is None:
            return
        lx, ly = self._live_point
        pt = self._data_to_screen(lx, ly)

        # Subtle crosshair guides to the axes
        guide_pen = QPen(QColor(56, 189, 248, 70), 1.0, Qt.DashLine)
        painter.setPen(guide_pen)
        painter.drawLine(QPointF(pt.x(), rect.bottom()), pt)
        painter.drawLine(QPointF(rect.left(), pt.y()), pt)

        # Outer warm amber glow + cyan core
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(245, 158, 11, 55))
        painter.drawEllipse(pt, 12.0, 12.0)

        painter.setBrush(QColor(245, 158, 11, 140))
        painter.drawEllipse(pt, 7.5, 7.5)

        painter.setPen(QPen(QColor("#ffffff"), 1.5))
        painter.setBrush(QColor("#22d3ee"))
        painter.drawEllipse(pt, 4.5, 4.5)

    def _paint_control_points(self, painter: QPainter) -> None:
        for idx, (px, py) in enumerate(self._control_points):
            sp = self._data_to_screen(px, py)
            is_drag = idx == self._drag_index
            is_hover = idx == self._hover_index

            if is_drag:
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(56, 189, 248, 85))
                painter.drawEllipse(sp, 12.0, 12.0)
                painter.setPen(QPen(QColor("#ffffff"), 2.0))
                painter.setBrush(QColor("#00e6a0"))
                painter.drawEllipse(sp, 6.5, 6.5)
            elif is_hover:
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(0, 230, 160, 70))
                painter.drawEllipse(sp, 11.0, 11.0)
                painter.setPen(QPen(QColor("#14151a"), 1.8))
                painter.setBrush(QColor("#00e6a0"))
                painter.drawEllipse(sp, 6.5, 6.5)
            elif self._is_custom:
                painter.setPen(QPen(QColor("#14151a"), 1.6))
                painter.setBrush(QColor("#00e6a0"))
                painter.drawEllipse(sp, 5.5, 5.5)
            else:
                # Parametric mode: translucent circles ready to grab
                painter.setPen(QPen(QColor(0, 230, 160, 145), 1.5))
                painter.setBrush(QColor(0, 230, 160, 50))
                painter.drawEllipse(sp, 5.0, 5.0)

    def _paint_active_tooltip(self, painter: QPainter, rect: QRectF) -> None:
        active_idx = (
            self._drag_index if self._drag_index is not None else self._hover_index
        )
        if active_idx is None or not (0 <= active_idx < len(self._control_points)):
            return

        px, py = self._control_points[active_idx]
        sp = self._data_to_screen(px, py)
        unit = self._unit_suffix()
        label = f"{px:.1f}{unit} → {py:.1f}{unit}"

        font = QFont()
        font.setPixelSize(11)
        font.setBold(True)
        painter.setFont(font)
        fm = QFontMetrics(font)
        text_w = fm.horizontalAdvance(label)
        text_h = fm.height()

        pad_x = 8.0
        pad_y = 4.0
        box_w = text_w + 2.0 * pad_x
        box_h = text_h + 2.0 * pad_y

        bx = sp.x() - box_w / 2.0
        by = sp.y() - box_h - 12.0
        if by < rect.top() + 2.0:
            by = sp.y() + 14.0
        bx = max(rect.left() + 2.0, min(rect.right() - box_w - 2.0, bx))
        by = max(rect.top() + 2.0, min(rect.bottom() - box_h - 2.0, by))

        tip_rect = QRectF(bx, by, box_w, box_h)
        painter.setPen(QPen(QColor("#00e6a0"), 1.0))
        painter.setBrush(QColor(20, 21, 26, 235))
        painter.drawRoundedRect(tip_rect, 5.0, 5.0)

        painter.setPen(QColor("#f4f4f5"))
        painter.drawText(tip_rect, Qt.AlignCenter, label)

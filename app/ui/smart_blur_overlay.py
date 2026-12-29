"""Click-through translucent fullscreen SmartBlur privacy veil overlay window."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QApplication, QWidget


class SmartBlurOverlayWindow(QWidget):
    """Frameless click-through privacy screen that dims the monitor when user looks away."""

    HIDE_EPSILON: float = 0.005
    BANNER_MIN_OPACITY: float = 0.35

    def __init__(
        self,
        screen_index: int = 0,
        banner_text: str = "SmartBlur — Ochrona prywatności",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)

        self.screen_index: int = 0
        self.dim_opacity: float = 0.0
        self.banner_text: str = str(banner_text)
        self.set_screen_index(screen_index)

    def set_screen_index(self, screen_index: int) -> int:
        """Move and resize privacy veil to match ``QApplication.screens()[screen_index]``."""
        screens = QApplication.screens()
        if screens:
            clamped = max(0, min(len(screens) - 1, int(screen_index)))
            self.screen_index = clamped
            self.setGeometry(screens[clamped].geometry())
            return clamped

        primary = QApplication.primaryScreen()
        self.screen_index = 0
        if primary is not None:
            self.setGeometry(primary.geometry())
        return 0

    def set_banner_text(self, text: str) -> None:
        """Update the subtle centered privacy banner text (live i18n)."""
        self.banner_text = str(text)
        if self.isVisible():
            self.update()

    def set_dim_opacity(self, alpha: float, allow_show: bool = True) -> None:
        """Set veil opacity in ``[0.0, 0.95]``; hides completely when <= 0.005 or disallowed."""
        clamped = max(0.0, min(0.95, float(alpha)))
        if (not allow_show) or clamped <= self.HIDE_EPSILON:
            self.dim_opacity = 0.0
            if self.isVisible():
                self.hide()
            return

        changed = abs(clamped - self.dim_opacity) > 0.002
        self.dim_opacity = clamped
        if not self.isVisible():
            self.show()
            self.update()
        elif changed:
            self.update()

    def paintEvent(self, event) -> None:
        if self.dim_opacity <= self.HIDE_EPSILON:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        alpha_byte = max(0, min(245, int(round(self.dim_opacity * 255.0))))
        painter.fillRect(0, 0, w, h, QColor(10, 11, 16, alpha_byte))

        if self.dim_opacity >= self.BANNER_MIN_OPACITY and self.banner_text:
            pill_w = min(440, max(240, w - 40))
            pill_h = 46
            pill_rect = QRect(
                (w - pill_w) // 2,
                (h - pill_h) // 2,
                pill_w,
                pill_h,
            )
            text_alpha = max(
                80,
                min(
                    230,
                    int(
                        round(
                            ((self.dim_opacity - self.BANNER_MIN_OPACITY) / 0.30)
                            * 150.0
                            + 80.0
                        )
                    ),
                ),
            )
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(24, 25, 32, min(210, text_alpha)))
            painter.drawRoundedRect(pill_rect, 10, 10)

            painter.setPen(QColor(226, 232, 240, text_alpha))
            painter.setFont(QFont("Segoe UI", 12, QFont.Bold))
            painter.drawText(pill_rect, Qt.AlignCenter, self.banner_text)

        painter.end()

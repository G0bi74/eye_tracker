"""Thin CLI entry point for Beam Eye Tracker.

Supports execution via:
- ``python -m app.main`` (from repo root)
- ``python app/main.py`` (from repo root)
- ``python main.py`` (from ``app/``)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from PySide6.QtWidgets import QApplication  # noqa: E402

from app.ui.main_window import BeamEyeTrackerApp  # noqa: E402


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the desktop tracker application."""
    parser = argparse.ArgumentParser(
        prog="beam-eye-tracker",
        description="Beam Eye Tracker — 6DoF Head & Eye Tracking Desktop App",
    )
    parser.add_argument(
        "--screenshot",
        type=str,
        default=None,
        metavar="PATH",
        help="Capture a PNG screenshot of the main window and exit automatically.",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        metavar="PATH",
        help="Replay a local video file in a loop instead of opening a physical webcam.",
    )
    parser.add_argument(
        "--sim",
        action="store_true",
        help="Force synthetic simulation mode (no physical camera required).",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        choices=("mediapipe", "haar"),
        default=None,
        help="Select tracking backend engine ('mediapipe' 3D or 'haar' fallback).",
    )
    parser.add_argument(
        "--settings",
        type=str,
        default=None,
        metavar="PATH",
        help="Optional custom path to settings JSON file.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Launch the PySide6 desktop application."""
    args = parse_args(argv)

    qt_app = QApplication(sys.argv)
    qt_app.setApplicationName("BeamEyeTracker")

    window = BeamEyeTrackerApp(
        screenshot_path=args.screenshot,
        video_path=args.video,
        sim_mode=args.sim,
        settings_path=args.settings,
        tracker_backend=args.tracker,
    )
    window.show()

    exit_code = int(qt_app.exec())
    return exit_code


if __name__ == "__main__":
    sys.exit(main())

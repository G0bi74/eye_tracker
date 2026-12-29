"""Portable PyInstaller packaging helper for Beam Eye Tracker Clone.

Usage:
    python scripts/build_exe.py --check-only
    python scripts/build_exe.py --onedir
    python scripts/build_exe.py --onefile
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
APP_ENTRY: Path = REPO_ROOT / "app" / "main.py"
MECHANICS_PATH: Path = REPO_ROOT / "app" / "mechanics.json"
DEFAULT_MODEL_PATH: Path = REPO_ROOT / "app" / "models" / "face_landmarker.task"
APP_NAME: str = "BeamEyeTrackerClone"


def _find_haar_cascade() -> Optional[Path]:
    try:
        import cv2  # type: ignore[import-not-found]

        candidate = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if candidate.is_file():
            return candidate
    except Exception:
        pass
    return None


def build_pyinstaller_command(
    onefile: bool = False,
    include_model: bool = True,
    name: str = APP_NAME,
) -> list[str]:
    """Construct the portable PyInstaller CLI command with bundled data assets."""
    sep = os.pathsep
    cmd: list[str] = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--name",
        str(name),
        "--onefile" if onefile else "--onedir",
    ]

    if MECHANICS_PATH.is_file():
        cmd.extend(["--add-data", f"{MECHANICS_PATH}{sep}app"])

    haar_path = _find_haar_cascade()
    if haar_path is not None:
        cmd.extend(["--add-data", f"{haar_path}{sep}cv2/data"])

    if include_model and DEFAULT_MODEL_PATH.is_file():
        cmd.extend(["--add-data", f"{DEFAULT_MODEL_PATH}{sep}app/models"])

    for hidden in (
        "PySide6.QtCore",
        "PySide6.QtGui",
        "PySide6.QtWidgets",
        "mediapipe.tasks.python.vision",
    ):
        cmd.extend(["--hidden-import", hidden])

    cmd.append(str(APP_ENTRY))
    return cmd


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build standalone Windows executable for Beam Eye Tracker Clone via PyInstaller."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--onedir",
        action="store_true",
        help="Build a directory bundle (faster startup, default).",
    )
    mode_group.add_argument(
        "--onefile",
        action="store_true",
        help="Build a single-file executable.",
    )
    parser.add_argument(
        "--no-model",
        action="store_true",
        help="Exclude app/models/face_landmarker.task from the bundle.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify required assets and print the PyInstaller command without running it.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    onefile = bool(args.onefile)
    include_model = not bool(args.no_model)

    pyinstaller_available = importlib.util.find_spec("PyInstaller") is not None
    haar_path = _find_haar_cascade()
    cmd = build_pyinstaller_command(onefile=onefile, include_model=include_model)

    print(f"Entry point : {APP_ENTRY} (exists={APP_ENTRY.is_file()})")
    print(f"Mechanics   : {MECHANICS_PATH} (exists={MECHANICS_PATH.is_file()})")
    print(f"Haar XML    : {haar_path} (exists={haar_path is not None})")
    print(f"MP Model    : {DEFAULT_MODEL_PATH} (exists={DEFAULT_MODEL_PATH.is_file()})")
    print(f"PyInstaller : {'available' if pyinstaller_available else 'not installed'}")
    print("Command     :", " ".join(cmd))

    if args.check_only:
        return 0 if (APP_ENTRY.is_file() and MECHANICS_PATH.is_file()) else 1

    if not pyinstaller_available:
        print(
            "PyInstaller is not installed. Install it with: pip install pyinstaller",
            file=sys.stderr,
        )
        return 1

    completed = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    sys.exit(main())

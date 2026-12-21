"""Model discovery and optional download manager for MediaPipe FaceLandmarker."""

from __future__ import annotations

import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Optional, Union

DEFAULT_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_MODEL_FILENAME: str = "face_landmarker.task"
APP_CONFIG_DIR_NAME: str = "BeamEyeTrackerClone"


def get_repo_model_path() -> Path:
    """Return the workspace-local model path ``app/models/face_landmarker.task``."""
    return Path(__file__).resolve().parent.parent / "models" / DEFAULT_MODEL_FILENAME


def get_user_model_path() -> Path:
    """Return the per-user cached model path under ``%APPDATA%`` (or ``~/.config``)."""
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / APP_CONFIG_DIR_NAME / "models" / DEFAULT_MODEL_FILENAME
    return Path.home() / ".config" / APP_CONFIG_DIR_NAME / "models" / DEFAULT_MODEL_FILENAME


def _is_valid_model_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def find_face_landmarker_model(
    custom_path: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Locate an existing ``face_landmarker.task`` file on disk.

    If ``custom_path`` is provided, ONLY that explicit path is checked (returning
    ``None`` if missing so explicit-path fallback tests behave deterministically).
    Otherwise checks:
    1. ``<repo_root>/app/models/face_landmarker.task``
    2. ``%APPDATA%\\BeamEyeTrackerClone\\models\\face_landmarker.task``
    """
    if custom_path is not None:
        candidate = Path(custom_path)
        return candidate if _is_valid_model_file(candidate) else None

    for candidate in (get_repo_model_path(), get_user_model_path()):
        if _is_valid_model_file(candidate):
            return candidate
    return None


def _download_model_atomic(url: str, destination: Path, timeout_sec: float = 30.0) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".face_landmarker_",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    try:
        with os.fdopen(fd, "wb") as out_file:
            with urllib.request.urlopen(url, timeout=float(timeout_sec)) as resp:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out_file.write(chunk)
            out_file.flush()
            os.fsync(out_file.fileno())

        tmp_path = Path(tmp_name)
        if not _is_valid_model_file(tmp_path):
            raise OSError(f"Downloaded model from {url} is empty")
        os.replace(tmp_name, destination)
        return destination
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def ensure_face_landmarker_model(
    custom_path: Optional[Union[str, Path]] = None,
    allow_download: bool = True,
    url: str = DEFAULT_MODEL_URL,
    timeout_sec: float = 30.0,
) -> Path:
    """Return a valid path to ``face_landmarker.task``, optionally downloading it.

    Raises ``FileNotFoundError`` if the model is missing and ``allow_download`` is ``False``.
    """
    found = find_face_landmarker_model(custom_path=custom_path)
    if found is not None:
        return found

    if not allow_download:
        searched = (
            str(Path(custom_path))
            if custom_path is not None
            else f"{get_repo_model_path()} or {get_user_model_path()}"
        )
        raise FileNotFoundError(
            f"MediaPipe FaceLandmarker model not found at {searched} "
            "(download disabled)."
        )

    if custom_path is not None:
        return _download_model_atomic(url, Path(custom_path), timeout_sec=timeout_sec)

    # Prefer repo-local models directory; fall back to user AppData if read-only
    primary = get_repo_model_path()
    try:
        return _download_model_atomic(url, primary, timeout_sec=timeout_sec)
    except OSError:
        return _download_model_atomic(url, get_user_model_path(), timeout_sec=timeout_sec)

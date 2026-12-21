"""Configuration loaders and persistent user settings store."""

from app.config.mechanics_loader import (
    DEFAULT_MECHANICS_PATH,
    MECHANICS_KEYS,
    MechanicsConfig,
    load_mechanics,
)
from app.config.settings_store import (
    DEFAULT_HOTKEYS,
    VALID_CALIBRATION_POINTS,
    VALID_CAMERA_POSITIONS,
    VALID_LOST_FACE_MODES,
    VALID_PERFORMANCE_PROFILES,
    VALID_TRACKER_BACKENDS,
    AppSettings,
    SettingsStore,
    default_hotkeys,
    get_default_settings_path,
    load_settings,
    save_settings,
)

__all__ = [
    "AppSettings",
    "DEFAULT_HOTKEYS",
    "DEFAULT_MECHANICS_PATH",
    "MECHANICS_KEYS",
    "MechanicsConfig",
    "SettingsStore",
    "VALID_CALIBRATION_POINTS",
    "VALID_CAMERA_POSITIONS",
    "VALID_LOST_FACE_MODES",
    "VALID_PERFORMANCE_PROFILES",
    "VALID_TRACKER_BACKENDS",
    "default_hotkeys",
    "get_default_settings_path",
    "load_mechanics",
    "load_settings",
    "save_settings",
]

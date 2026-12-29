"""JSON persistence for application settings and calibration profiles."""

from __future__ import annotations

import copy
import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

from app.config.mechanics_loader import MechanicsConfig
from app.core.models import CalibrationProfile

VALID_LOST_FACE_MODES: tuple[str, ...] = ("hold", "center")
VALID_CAMERA_POSITIONS: tuple[str, ...] = ("top", "bottom", "left", "right")
VALID_TRACKER_BACKENDS: tuple[str, ...] = ("mediapipe", "haar")
VALID_CALIBRATION_POINTS: tuple[int, ...] = (5, 9)
VALID_PERFORMANCE_PROFILES: tuple[str, ...] = ("eco", "balanced", "gaming")
VALID_LANGUAGES: tuple[str, ...] = ("pl", "en")
SIXDOF_AXES: tuple[str, ...] = ("yaw", "pitch", "roll", "x", "y", "z")
VALID_GAMING_PRESETS: tuple[str, ...] = ("default", "ets2", "flight")
DEFAULT_HOTKEYS: dict[str, str] = {
    "recenter_6dof": "F12",
    "recenter_gaze": "Shift+F12",
    "toggle_pause": "F11",
    "toggle_overlay": "F10",
}
APP_CONFIG_DIR_NAME: str = "BeamEyeTrackerClone"
SETTINGS_FILENAME: str = "settings.json"


def default_hotkeys() -> dict[str, str]:
    """Return a fresh copy of the default action -> key sequence hotkey map."""
    return dict(DEFAULT_HOTKEYS)


def _sanitize_curve_points(raw: Any, max_points: int = 12) -> list[tuple[float, float]]:
    """Sanitize custom curve control points: finite >= 0 pairs, sorted by x, deduplicated."""
    if not isinstance(raw, (list, tuple)):
        return []
    parsed: list[tuple[float, float]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        try:
            x = float(item[0])
            y = float(item[1])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        if x < 0.0 or y < 0.0:
            continue
        parsed.append((x, y))

    if not parsed:
        return []

    parsed.sort(key=lambda pt: pt[0])
    deduped: list[tuple[float, float]] = []
    for x, y in parsed:
        if deduped and abs(x - deduped[-1][0]) < 1e-3:
            deduped[-1] = (x, y)
        else:
            deduped.append((x, y))
        if len(deduped) >= max_points:
            break
    return deduped


@dataclass
class AxisConfig:
    """Per-axis 6DoF gaming control: enable toggle, output scale ``[0.0..3.0]``, inversion, and optional custom curve."""

    enabled: bool = True
    scale: float = 1.0
    invert: bool = False
    curve_points: list[tuple[float, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "scale": max(0.0, min(3.0, float(self.scale))),
            "invert": bool(self.invert),
            "curve_points": [
                [float(x), float(y)] for x, y in _sanitize_curve_points(self.curve_points)
            ],
        }

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> AxisConfig:
        if not isinstance(data, dict):
            return cls()
        defaults = cls()
        raw_enabled = data.get("enabled", defaults.enabled)
        enabled = bool(raw_enabled) if isinstance(raw_enabled, (bool, int)) else defaults.enabled
        raw_invert = data.get("invert", defaults.invert)
        invert = bool(raw_invert) if isinstance(raw_invert, (bool, int)) else defaults.invert
        try:
            scale = max(0.0, min(3.0, float(data.get("scale", defaults.scale))))
        except (TypeError, ValueError):
            scale = defaults.scale
        curve_points = _sanitize_curve_points(data.get("curve_points"))
        return cls(enabled=enabled, scale=scale, invert=invert, curve_points=curve_points)


def default_axis_configs() -> dict[str, AxisConfig]:
    """Return default 1:1 enabled ``AxisConfig`` map for all 6DoF axes."""
    return {axis: AxisConfig() for axis in SIXDOF_AXES}


def get_default_settings_path() -> Path:
    """Return the default user settings path (``%APPDATA%\\BeamEyeTrackerClone\\settings.json`` on Windows)."""
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / APP_CONFIG_DIR_NAME / SETTINGS_FILENAME
    return Path.home() / ".config" / APP_CONFIG_DIR_NAME / SETTINGS_FILENAME


@dataclass
class AppSettings:
    """User-configurable application settings persisted to JSON."""

    # Camera settings
    camera_index: int = 0
    fps: int = 30
    mirror: bool = True
    camera_position: str = "top"
    camera_tilt_deg: float = 0.0

    # Tracking & response curve settings
    tracker_backend: str = "mediapipe"
    calibration_points: int = 9
    show_mesh: bool = True
    show_gaze_ray: bool = True
    head_tracking_enabled: bool = True
    eye_tracking_enabled: bool = True
    head_sensitivity: float = 1.0
    eye_sensitivity: float = 1.0
    deadzone_rot: float = 2.0
    curve_exponent: float = 1.4
    smoothing: float = 0.5

    # Gaze-Assisted 6DoF (Extended View) & per-axis 6DoF configuration
    active_profile_id: str = "default"
    custom_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)
    gaze_assisted_6dof: bool = False
    gaze_assist_strength: float = 0.35
    gaze_assist_deadzone: float = 0.12
    gaze_assist_max_yaw_deg: float = 25.0
    gaze_assist_max_pitch_deg: float = 12.0
    axis_configs: dict[str, AxisConfig] = field(default_factory=default_axis_configs)

    # Gaze overlay settings
    overlay_enabled: bool = True
    overlay_radius: int = 45
    overlay_alpha: int = 180
    overlay_color_rgb: tuple[int, int, int] = (120, 90, 230)
    overlay_screen_index: int = 0
    overlay_hide_from_capture: bool = False

    # OpenTrack UDP & FreeTrack 2.0 output settings
    udp_enabled: bool = True
    udp_host: str = "127.0.0.1"
    udp_port: int = 4242
    lost_face_mode: str = "hold"
    freetrack_enabled: bool = False

    # Windows UX, performance profiles, i18n, and configurable global hotkeys (no OS autostart)
    language: str = "pl"
    minimize_to_tray: bool = False
    performance_profile: str = "balanced"
    low_latency_mode: bool = False
    hotkeys: dict[str, str] = field(default_factory=default_hotkeys)

    # Productivity & Privacy (Mouse Gaze Warp & SmartBlur)
    mouse_warp_enabled: bool = False
    mouse_warp_min_distance_px: int = 180
    mouse_warp_cooldown_sec: float = 0.6
    smart_blur_enabled: bool = False
    smart_blur_delay_sec: float = 1.2
    smart_blur_dim_intensity: float = 0.65
    smart_blur_away_yaw_deg: float = 32.0

    # Gaze calibration & recenter profile
    calibration: CalibrationProfile = field(default_factory=CalibrationProfile)

    @classmethod
    def from_mechanics(cls, mechanics: Optional[MechanicsConfig] = None) -> AppSettings:
        """Create default ``AppSettings`` seeded from ``MechanicsConfig``."""
        m = mechanics if mechanics is not None else MechanicsConfig()
        return cls(
            deadzone_rot=m.head_rotation_deadzone,
            curve_exponent=m.head_rotation_curve_exponent,
            overlay_radius=m.gaze_overlay_radius_percentage,
            overlay_alpha=m.gaze_overlay_color_alpha,
            overlay_color_rgb=m.gaze_overlay_color_rgb,
            udp_host=m.opentrack_default_host,
            udp_port=m.opentrack_default_udp_port,
            smart_blur_dim_intensity=m.privacy_dim_intensity,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize settings to a JSON-compatible dictionary."""
        return {
            "camera_index": int(self.camera_index),
            "fps": int(self.fps),
            "mirror": bool(self.mirror),
            "camera_position": str(self.camera_position),
            "camera_tilt_deg": float(self.camera_tilt_deg),
            "tracker_backend": str(self.tracker_backend),
            "calibration_points": int(self.calibration_points),
            "show_mesh": bool(self.show_mesh),
            "show_gaze_ray": bool(self.show_gaze_ray),
            "head_tracking_enabled": bool(self.head_tracking_enabled),
            "eye_tracking_enabled": bool(self.eye_tracking_enabled),
            "head_sensitivity": float(self.head_sensitivity),
            "eye_sensitivity": float(self.eye_sensitivity),
            "deadzone_rot": float(self.deadzone_rot),
            "curve_exponent": float(self.curve_exponent),
            "smoothing": float(self.smoothing),
            "active_profile_id": str(self.active_profile_id).strip() or "default",
            "custom_profiles": {
                str(pid): copy.deepcopy(entry)
                for pid, entry in (self.custom_profiles or {}).items()
                if isinstance(pid, str) and pid.strip() and isinstance(entry, dict)
            },
            "gaze_assisted_6dof": bool(self.gaze_assisted_6dof),
            "gaze_assist_strength": max(0.0, min(1.0, float(self.gaze_assist_strength))),
            "gaze_assist_deadzone": max(0.0, min(0.40, float(self.gaze_assist_deadzone))),
            "gaze_assist_max_yaw_deg": max(0.0, min(60.0, float(self.gaze_assist_max_yaw_deg))),
            "gaze_assist_max_pitch_deg": max(0.0, min(35.0, float(self.gaze_assist_max_pitch_deg))),
            "axis_configs": {
                axis: (
                    self.axis_configs[axis].to_dict()
                    if isinstance(self.axis_configs, dict) and axis in self.axis_configs
                    else AxisConfig().to_dict()
                )
                for axis in SIXDOF_AXES
            },
            "overlay_enabled": bool(self.overlay_enabled),
            "overlay_radius": int(self.overlay_radius),
            "overlay_alpha": int(self.overlay_alpha),
            "overlay_color_rgb": [int(c) for c in self.overlay_color_rgb[:3]],
            "overlay_screen_index": int(self.overlay_screen_index),
            "overlay_hide_from_capture": bool(self.overlay_hide_from_capture),
            "udp_enabled": bool(self.udp_enabled),
            "udp_host": str(self.udp_host),
            "udp_port": int(self.udp_port),
            "lost_face_mode": str(self.lost_face_mode),
            "freetrack_enabled": bool(self.freetrack_enabled),
            "language": str(self.language),
            "minimize_to_tray": bool(self.minimize_to_tray),
            "performance_profile": str(self.performance_profile),
            "low_latency_mode": bool(self.low_latency_mode),
            "mouse_warp_enabled": bool(self.mouse_warp_enabled),
            "mouse_warp_min_distance_px": int(self.mouse_warp_min_distance_px),
            "mouse_warp_cooldown_sec": float(self.mouse_warp_cooldown_sec),
            "smart_blur_enabled": bool(self.smart_blur_enabled),
            "smart_blur_delay_sec": float(self.smart_blur_delay_sec),
            "smart_blur_dim_intensity": float(self.smart_blur_dim_intensity),
            "smart_blur_away_yaw_deg": float(self.smart_blur_away_yaw_deg),
            "hotkeys": {
                action: (
                    str(self.hotkeys.get(action, default_seq)).strip() or default_seq
                )
                for action, default_seq in DEFAULT_HOTKEYS.items()
            },
            "calibration": self.calibration.to_dict(),
        }

    @classmethod
    def from_dict(
        cls,
        data: Optional[dict[str, Any]],
        mechanics: Optional[MechanicsConfig] = None,
    ) -> AppSettings:
        """Deserialize ``AppSettings`` from a dictionary with validation and safe defaults."""
        defaults = cls.from_mechanics(mechanics)
        if not isinstance(data, dict):
            return defaults

        def _int(key: str, default: int, lo: int, hi: int) -> int:
            try:
                return max(lo, min(hi, int(data.get(key, default))))
            except (TypeError, ValueError):
                return default

        def _float(key: str, default: float, lo: float, hi: float) -> float:
            try:
                return max(lo, min(hi, float(data.get(key, default))))
            except (TypeError, ValueError):
                return default

        def _bool(key: str, default: bool) -> bool:
            val = data.get(key, default)
            return bool(val) if isinstance(val, (bool, int)) else default

        cam_pos = str(data.get("camera_position", defaults.camera_position)).lower()
        if cam_pos not in VALID_CAMERA_POSITIONS:
            cam_pos = defaults.camera_position

        lost_mode = str(data.get("lost_face_mode", defaults.lost_face_mode)).lower()
        if lost_mode not in VALID_LOST_FACE_MODES:
            lost_mode = defaults.lost_face_mode

        backend = str(data.get("tracker_backend", defaults.tracker_backend)).strip().lower()
        if backend not in VALID_TRACKER_BACKENDS:
            backend = defaults.tracker_backend

        try:
            cal_pts = int(data.get("calibration_points", defaults.calibration_points))
        except (TypeError, ValueError):
            cal_pts = defaults.calibration_points
        if cal_pts not in VALID_CALIBRATION_POINTS:
            cal_pts = defaults.calibration_points

        raw_rgb = data.get("overlay_color_rgb", defaults.overlay_color_rgb)
        if isinstance(raw_rgb, (list, tuple)) and len(raw_rgb) >= 3:
            try:
                rgb = (
                    max(0, min(255, int(raw_rgb[0]))),
                    max(0, min(255, int(raw_rgb[1]))),
                    max(0, min(255, int(raw_rgb[2]))),
                )
            except (TypeError, ValueError):
                rgb = defaults.overlay_color_rgb
        else:
            rgb = defaults.overlay_color_rgb

        udp_host = str(data.get("udp_host", defaults.udp_host)).strip() or defaults.udp_host

        perf_profile = str(
            data.get("performance_profile", defaults.performance_profile)
        ).strip().lower()
        if perf_profile not in VALID_PERFORMANCE_PROFILES:
            perf_profile = defaults.performance_profile

        language = str(data.get("language", defaults.language)).strip().lower()
        if language not in VALID_LANGUAGES:
            language = "pl"

        hotkeys = default_hotkeys()
        raw_hotkeys = data.get("hotkeys")
        if isinstance(raw_hotkeys, dict):
            for action, default_seq in DEFAULT_HOTKEYS.items():
                raw_val = raw_hotkeys.get(action)
                if isinstance(raw_val, str) and raw_val.strip():
                    hotkeys[action] = raw_val.strip()
                else:
                    hotkeys[action] = default_seq

        axis_configs = default_axis_configs()
        raw_axes = data.get("axis_configs")
        if isinstance(raw_axes, dict):
            for axis in SIXDOF_AXES:
                if axis in raw_axes:
                    axis_configs[axis] = AxisConfig.from_dict(raw_axes.get(axis))

        active_profile_id = (
            str(data.get("active_profile_id", defaults.active_profile_id)).strip()
            or defaults.active_profile_id
        )
        custom_profiles: dict[str, dict[str, Any]] = {}
        raw_customs = data.get("custom_profiles")
        if isinstance(raw_customs, dict):
            for pid, entry in raw_customs.items():
                if isinstance(pid, str) and pid.strip() and isinstance(entry, dict):
                    custom_profiles[pid.strip()] = copy.deepcopy(entry)

        return cls(
            camera_index=_int("camera_index", defaults.camera_index, 0, 32),
            fps=_int("fps", defaults.fps, 5, 240),
            mirror=_bool("mirror", defaults.mirror),
            camera_position=cam_pos,
            camera_tilt_deg=_float("camera_tilt_deg", defaults.camera_tilt_deg, -45.0, 45.0),
            tracker_backend=backend,
            calibration_points=cal_pts,
            show_mesh=_bool("show_mesh", defaults.show_mesh),
            show_gaze_ray=_bool("show_gaze_ray", defaults.show_gaze_ray),
            head_tracking_enabled=_bool("head_tracking_enabled", defaults.head_tracking_enabled),
            eye_tracking_enabled=_bool("eye_tracking_enabled", defaults.eye_tracking_enabled),
            head_sensitivity=_float("head_sensitivity", defaults.head_sensitivity, 0.1, 5.0),
            eye_sensitivity=_float("eye_sensitivity", defaults.eye_sensitivity, 0.1, 5.0),
            deadzone_rot=_float("deadzone_rot", defaults.deadzone_rot, 0.0, 30.0),
            curve_exponent=_float("curve_exponent", defaults.curve_exponent, 0.5, 4.0),
            smoothing=_float("smoothing", defaults.smoothing, 0.0, 1.0),
            active_profile_id=active_profile_id,
            custom_profiles=custom_profiles,
            gaze_assisted_6dof=_bool("gaze_assisted_6dof", defaults.gaze_assisted_6dof),
            gaze_assist_strength=_float(
                "gaze_assist_strength", defaults.gaze_assist_strength, 0.0, 1.0
            ),
            gaze_assist_deadzone=_float(
                "gaze_assist_deadzone", defaults.gaze_assist_deadzone, 0.0, 0.40
            ),
            gaze_assist_max_yaw_deg=_float(
                "gaze_assist_max_yaw_deg", defaults.gaze_assist_max_yaw_deg, 0.0, 60.0
            ),
            gaze_assist_max_pitch_deg=_float(
                "gaze_assist_max_pitch_deg", defaults.gaze_assist_max_pitch_deg, 0.0, 35.0
            ),
            axis_configs=axis_configs,
            overlay_enabled=_bool("overlay_enabled", defaults.overlay_enabled),
            overlay_radius=_int("overlay_radius", defaults.overlay_radius, 8, 250),
            overlay_alpha=_int("overlay_alpha", defaults.overlay_alpha, 10, 255),
            overlay_color_rgb=rgb,
            overlay_screen_index=_int("overlay_screen_index", defaults.overlay_screen_index, 0, 16),
            overlay_hide_from_capture=_bool(
                "overlay_hide_from_capture", defaults.overlay_hide_from_capture
            ),
            udp_enabled=_bool("udp_enabled", defaults.udp_enabled),
            udp_host=udp_host,
            udp_port=_int("udp_port", defaults.udp_port, 1, 65535),
            lost_face_mode=lost_mode,
            freetrack_enabled=_bool("freetrack_enabled", defaults.freetrack_enabled),
            language=language,
            minimize_to_tray=_bool("minimize_to_tray", defaults.minimize_to_tray),
            performance_profile=perf_profile,
            low_latency_mode=_bool("low_latency_mode", defaults.low_latency_mode),
            mouse_warp_enabled=_bool("mouse_warp_enabled", defaults.mouse_warp_enabled),
            mouse_warp_min_distance_px=_int(
                "mouse_warp_min_distance_px", defaults.mouse_warp_min_distance_px, 40, 600
            ),
            mouse_warp_cooldown_sec=_float(
                "mouse_warp_cooldown_sec", defaults.mouse_warp_cooldown_sec, 0.1, 3.0
            ),
            smart_blur_enabled=_bool("smart_blur_enabled", defaults.smart_blur_enabled),
            smart_blur_delay_sec=_float(
                "smart_blur_delay_sec", defaults.smart_blur_delay_sec, 0.2, 5.0
            ),
            smart_blur_dim_intensity=_float(
                "smart_blur_dim_intensity", defaults.smart_blur_dim_intensity, 0.1, 0.95
            ),
            smart_blur_away_yaw_deg=_float(
                "smart_blur_away_yaw_deg", defaults.smart_blur_away_yaw_deg, 15.0, 65.0
            ),
            hotkeys=hotkeys,
            calibration=CalibrationProfile.from_dict(data.get("calibration")),
        )


def apply_gaming_preset(settings: AppSettings, preset_name: str) -> AppSettings:
    """Backwards-compatible wrapper applying a named built-in or custom game profile.

    Delegates to ``app.config.profiles.apply_game_profile`` (supporting all 8 built-in
    profiles, the ``"flight"`` -> ``"flight_civil"`` alias, and user custom profiles).
    """
    from app.config.profiles import apply_game_profile

    return apply_game_profile(settings, preset_name)


def load_settings(
    path: Optional[Union[str, Path]] = None,
    mechanics: Optional[MechanicsConfig] = None,
) -> AppSettings:
    """Load ``AppSettings`` from JSON file, falling back to safe defaults if missing/corrupt."""
    target = Path(path) if path is not None else get_default_settings_path()
    if not target.is_file():
        return AppSettings.from_mechanics(mechanics)

    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return AppSettings.from_mechanics(mechanics)

    return AppSettings.from_dict(raw, mechanics=mechanics)


def save_settings(
    settings: AppSettings,
    path: Optional[Union[str, Path]] = None,
) -> Path:
    """Atomically save ``AppSettings`` as formatted JSON and return the written path."""
    target = Path(path) if path is not None else get_default_settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)

    payload = json.dumps(settings.to_dict(), indent=2, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(prefix=".settings_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(payload)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

    return target


class SettingsStore:
    """Convenience wrapper around ``load_settings`` / ``save_settings`` bound to a file path."""

    def __init__(
        self,
        path: Optional[Union[str, Path]] = None,
        mechanics: Optional[MechanicsConfig] = None,
    ) -> None:
        self.path: Path = Path(path) if path is not None else get_default_settings_path()
        self.mechanics: Optional[MechanicsConfig] = mechanics

    def load(self) -> AppSettings:
        return load_settings(self.path, mechanics=self.mechanics)

    def save(self, settings: AppSettings) -> Path:
        return save_settings(settings, self.path)

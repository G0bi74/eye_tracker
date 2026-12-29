"""Typed loader for the 19 decompiled mechanics constants in ``app/mechanics.json``."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

DEFAULT_MECHANICS_PATH: Path = Path(__file__).resolve().parent.parent / "mechanics.json"

MECHANICS_KEYS: tuple[str, ...] = (
    "head_tracking_translation_beta",
    "head_tracking_translation_fcmin",
    "head_tracking_rotation_beta",
    "head_tracking_rotation_fcmin",
    "head_rotation_adaptive_exponent",
    "head_rotation_adaptive_importance",
    "opentrack_default_udp_port",
    "head_yaw_max_output",
    "head_pitch_max_output",
    "head_roll_max_output",
    "head_rotation_deadzone",
    "gaze_overlay_color_red",
    "gaze_overlay_color_green",
    "gaze_overlay_color_blue",
    "gaze_overlay_color_alpha",
    "gaze_overlay_radius_percentage",
    "mouse_jump_mode",
    "blur_intensity",
    "dim_intensity",
)

_FIELD_TYPES: dict[str, type] = {
    "head_tracking_translation_beta": float,
    "head_tracking_translation_fcmin": float,
    "head_tracking_rotation_beta": float,
    "head_tracking_rotation_fcmin": float,
    "head_rotation_adaptive_exponent": float,
    "head_rotation_adaptive_importance": float,
    "opentrack_default_udp_port": int,
    "head_yaw_max_output": float,
    "head_pitch_max_output": float,
    "head_roll_max_output": float,
    "head_rotation_deadzone": float,
    "gaze_overlay_color_red": int,
    "gaze_overlay_color_green": int,
    "gaze_overlay_color_blue": int,
    "gaze_overlay_color_alpha": int,
    "gaze_overlay_radius_percentage": int,
    "mouse_jump_mode": bool,
    "blur_intensity": int,
    "dim_intensity": int,
}


@dataclass
class MechanicsConfig:
    """Typed container for all 19 mechanics constants plus documented defaults."""

    # 1-Euro & adaptive steady filter parameters (0x141f0e320)
    head_tracking_translation_beta: float = 0.05
    head_tracking_translation_fcmin: float = 1.0
    head_tracking_rotation_beta: float = 0.08
    head_tracking_rotation_fcmin: float = 1.2
    head_rotation_adaptive_exponent: float = 1.5
    head_rotation_adaptive_importance: float = 0.5

    # Network / OpenTrack UDP defaults (0x141f0fae0)
    opentrack_default_udp_port: int = 4242
    opentrack_default_host: str = "127.0.0.1"

    # Gaming response curve limits & deadzone (0x141ef3f88 - 0x141ef4101)
    head_yaw_max_output: float = 90.0
    head_pitch_max_output: float = 60.0
    head_roll_max_output: float = 45.0
    head_rotation_deadzone: float = 2.0
    head_rotation_curve_exponent: float = 1.4

    # Gaze filter defaults
    gaze_tracking_fcmin: float = 1.5
    gaze_tracking_beta: float = 0.08

    # Gaze overlay defaults (0x141f0cf50)
    gaze_overlay_color_red: int = 120
    gaze_overlay_color_green: int = 90
    gaze_overlay_color_blue: int = 230
    gaze_overlay_color_alpha: int = 180
    gaze_overlay_radius_percentage: int = 45

    # Productivity & privacy defaults (0x141f0e020)
    mouse_jump_mode: bool = True
    blur_intensity: int = 70
    dim_intensity: int = 60

    # Provenance metadata loaded from mechanics.json (constant_name -> source address)
    sources: dict[str, str] = field(default_factory=dict)

    @property
    def gaze_overlay_color_rgb(self) -> tuple[int, int, int]:
        return (
            self.gaze_overlay_color_red,
            self.gaze_overlay_color_green,
            self.gaze_overlay_color_blue,
        )

    @property
    def privacy_dim_intensity(self) -> float:
        """SmartBlur dim opacity ``[0.1..0.95]`` derived from ``dim_intensity`` percentage."""
        return max(0.1, min(0.95, float(self.dim_intensity) / 100.0))


def _coerce_value(raw: Any, target_type: type, default: Any) -> Any:
    if target_type is bool:
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, (int, float)):
            return bool(raw)
        if isinstance(raw, str):
            low = raw.strip().lower()
            if low in ("true", "1", "yes"):
                return True
            if low in ("false", "0", "no"):
                return False
        return default
    try:
        return target_type(raw)
    except (TypeError, ValueError):
        return default


def load_mechanics(path: Optional[Union[str, Path]] = None) -> MechanicsConfig:
    """Load ``MechanicsConfig`` from ``app/mechanics.json`` with safe fallback defaults."""
    target_path = Path(path) if path is not None else DEFAULT_MECHANICS_PATH
    config = MechanicsConfig()

    if not target_path.is_file():
        return config

    try:
        raw_data = json.loads(target_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return config

    values = raw_data.get("values") if isinstance(raw_data, dict) else None
    if not isinstance(values, list):
        return config

    for entry in values:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if name not in _FIELD_TYPES:
            continue
        default_val = getattr(config, name)
        coerced = _coerce_value(entry.get("value"), _FIELD_TYPES[name], default_val)
        setattr(config, name, coerced)
        source = entry.get("source")
        if isinstance(source, str) and source:
            config.sources[name] = source

    # Sanity-clamp critical bounds
    config.opentrack_default_udp_port = max(1, min(65535, int(config.opentrack_default_udp_port)))
    config.head_yaw_max_output = max(1.0, float(config.head_yaw_max_output))
    config.head_pitch_max_output = max(1.0, float(config.head_pitch_max_output))
    config.head_roll_max_output = max(1.0, float(config.head_roll_max_output))
    config.head_rotation_deadzone = max(0.0, float(config.head_rotation_deadzone))

    return config

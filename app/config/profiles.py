"""Built-in and user-defined 6DoF gaming profiles (non-mutating payload application)."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any, Mapping

from app.config.settings_store import (
    SIXDOF_AXES,
    AppSettings,
    AxisConfig,
)

PROFILE_ALIASES: dict[str, str] = {
    "flight": "flight_civil",
}

PROFILE_PAYLOAD_KEYS: tuple[str, ...] = (
    "head_sensitivity",
    "eye_sensitivity",
    "deadzone_rot",
    "curve_exponent",
    "smoothing",
    "low_latency_mode",
    "lost_face_mode",
    "gaze_assisted_6dof",
    "gaze_assist_strength",
    "gaze_assist_deadzone",
    "gaze_assist_max_yaw_deg",
    "gaze_assist_max_pitch_deg",
    "axis_configs",
)


def _axes_dict(
    yaw: tuple[bool, float, bool] = (True, 1.0, False),
    pitch: tuple[bool, float, bool] = (True, 1.0, False),
    roll: tuple[bool, float, bool] = (True, 1.0, False),
    x: tuple[bool, float, bool] = (True, 1.0, False),
    y: tuple[bool, float, bool] = (True, 1.0, False),
    z: tuple[bool, float, bool] = (True, 1.0, False),
) -> dict[str, dict[str, Any]]:
    raw = {"yaw": yaw, "pitch": pitch, "roll": roll, "x": x, "y": y, "z": z}
    return {
        axis: AxisConfig(enabled=en, scale=sc, invert=inv).to_dict()
        for axis, (en, sc, inv) in raw.items()
    }


@dataclass(frozen=True)
class GameProfileSpec:
    """Metadata and 6DoF gaming parameter payload for a predefined or custom game profile."""

    profile_id: str
    name_pl: str
    name_en: str
    games_hint: str
    desc_pl: str
    desc_en: str
    payload: dict[str, Any]
    builtin: bool = True

    def display_name(self, lang: str = "pl") -> str:
        return self.name_en if str(lang).strip().lower() == "en" else self.name_pl

    def description(self, lang: str = "pl") -> str:
        return self.desc_en if str(lang).strip().lower() == "en" else self.desc_pl


BUILTIN_GAME_PROFILES: dict[str, GameProfileSpec] = {
    "default": GameProfileSpec(
        profile_id="default",
        name_pl="Domyślny 1:1",
        name_en="Default 1:1",
        games_hint="Universal / 1:1",
        desc_pl="Neutralny profil startowy: wszystkie 6 osi 1.0×, Extended View wyłączony, umiarkowane wygładzanie.",
        desc_en="Neutral baseline: all 6 axes at 1.0×, Extended View off, balanced smoothing.",
        payload={
            "head_sensitivity": 1.0,
            "deadzone_rot": 2.0,
            "smoothing": 0.50,
            "low_latency_mode": False,
            "gaze_assisted_6dof": False,
            "gaze_assist_strength": 0.35,
            "gaze_assist_deadzone": 0.12,
            "gaze_assist_max_yaw_deg": 25.0,
            "gaze_assist_max_pitch_deg": 12.0,
            "axis_configs": _axes_dict(),
        },
    ),
    "ets2": GameProfileSpec(
        profile_id="ets2",
        name_pl="ETS2 / ATS (Symulator ciężarówki)",
        name_en="ETS2 / ATS (Truck Simulator)",
        games_hint="Euro Truck Simulator 2, American Truck Simulator",
        desc_pl="Poziomy horyzont (Roll wyłączony), łatwe zerkanie w lusterka i na skrzyżowania dzięki Extended View.",
        desc_en="Level cabin horizon (Roll off), effortless mirror and intersection checks with Extended View.",
        payload={
            "head_sensitivity": 1.15,
            "deadzone_rot": 1.8,
            "smoothing": 0.50,
            "low_latency_mode": False,
            "lost_face_mode": "hold",
            "gaze_assisted_6dof": True,
            "gaze_assist_strength": 0.45,
            "gaze_assist_deadzone": 0.14,
            "gaze_assist_max_yaw_deg": 28.0,
            "gaze_assist_max_pitch_deg": 10.0,
            "axis_configs": _axes_dict(
                yaw=(True, 1.35, False),
                pitch=(True, 0.85, False),
                roll=(False, 0.0, False),
                x=(True, 0.50, False),
                y=(True, 0.50, False),
                z=(True, 0.50, False),
            ),
        },
    ),
    "racing_drift": GameProfileSpec(
        profile_id="racing_drift",
        name_pl="Assetto Corsa / Drift / Simracing",
        name_en="Assetto Corsa / Drift / Simracing",
        games_hint="Assetto Corsa, ACC, iRacing, DiRT Rally, Forza",
        desc_pl="Ultraszybkie patrzenie w apex i przez boczną szybę w drifcie: Low Latency, Roll wyłączony, minimalny Pitch i fotel kubełkowy.",
        desc_en="Fast apex & side-window drift look: Low Latency, Roll off, low Pitch jitter, tight bucket-seat translation.",
        payload={
            "head_sensitivity": 1.20,
            "deadzone_rot": 1.0,
            "smoothing": 0.25,
            "low_latency_mode": True,
            "lost_face_mode": "hold",
            "gaze_assisted_6dof": True,
            "gaze_assist_strength": 0.40,
            "gaze_assist_deadzone": 0.10,
            "gaze_assist_max_yaw_deg": 32.0,
            "gaze_assist_max_pitch_deg": 6.0,
            "axis_configs": _axes_dict(
                yaw=(True, 1.45, False),
                pitch=(True, 0.45, False),
                roll=(False, 0.0, False),
                x=(True, 0.25, False),
                y=(True, 0.25, False),
                z=(True, 0.25, False),
            ),
        },
    ),
    "flight_civil": GameProfileSpec(
        profile_id="flight_civil",
        name_pl="MSFS / X-Plane (Lotnictwo cywilne)",
        name_en="MSFS / X-Plane (Civil Aviation)",
        games_hint="Microsoft Flight Simulator, X-Plane 12, Prepar3D",
        desc_pl="Płynne pełne 6DoF do odczytu przyrządów w kokpicie i rozglądania się przy podejściu do lądowania.",
        desc_en="Smooth full 6DoF tuned for cockpit instrument scanning and VFR approach situational awareness.",
        payload={
            "head_sensitivity": 1.25,
            "deadzone_rot": 1.2,
            "smoothing": 0.40,
            "low_latency_mode": False,
            "lost_face_mode": "hold",
            "gaze_assisted_6dof": True,
            "gaze_assist_strength": 0.35,
            "gaze_assist_deadzone": 0.10,
            "gaze_assist_max_yaw_deg": 25.0,
            "gaze_assist_max_pitch_deg": 18.0,
            "axis_configs": _axes_dict(
                yaw=(True, 1.20, False),
                pitch=(True, 1.10, False),
                roll=(True, 0.75, False),
                x=(True, 0.90, False),
                y=(True, 0.90, False),
                z=(True, 0.90, False),
            ),
        },
    ),
    "flight_combat": GameProfileSpec(
        profile_id="flight_combat",
        name_pl="DCS World / IL-2 / War Thunder (Lotnictwo bojowe)",
        name_en="DCS World / IL-2 / War Thunder (Combat Flight)",
        games_hint="DCS World, IL-2 Sturmovik, War Thunder, Falcon BMS",
        desc_pl="Błyskawiczne „check six” i wychylanie za ramy owiewki: wysoki Yaw/Pitch, pełne 6DoF, tryb Low Latency.",
        desc_en="Rapid check-six dogfighting & canopy peek: high Yaw/Pitch gain, full 6DoF translation, Low Latency.",
        payload={
            "head_sensitivity": 1.30,
            "deadzone_rot": 0.8,
            "smoothing": 0.25,
            "low_latency_mode": True,
            "lost_face_mode": "hold",
            "gaze_assisted_6dof": True,
            "gaze_assist_strength": 0.45,
            "gaze_assist_deadzone": 0.08,
            "gaze_assist_max_yaw_deg": 35.0,
            "gaze_assist_max_pitch_deg": 25.0,
            "axis_configs": _axes_dict(
                yaw=(True, 1.65, False),
                pitch=(True, 1.45, False),
                roll=(True, 0.70, False),
                x=(True, 1.00, False),
                y=(True, 1.00, False),
                z=(True, 1.00, False),
            ),
        },
    ),
    "space_sim": GameProfileSpec(
        profile_id="space_sim",
        name_pl="Star Citizen / Elite Dangerous (Symulator kosmiczny)",
        name_en="Star Citizen / Elite Dangerous (Space Sim)",
        games_hint="Star Citizen, Elite Dangerous, X4: Foundations",
        desc_pl="Pełna świadomość 360° kokpitu i mocny Extended View do celowania wzrokiem oraz obsługi paneli MFD.",
        desc_en="Full 360° cockpit awareness with strong Extended View for target tracking and MFD panels.",
        payload={
            "head_sensitivity": 1.25,
            "deadzone_rot": 1.0,
            "smoothing": 0.35,
            "low_latency_mode": False,
            "lost_face_mode": "hold",
            "gaze_assisted_6dof": True,
            "gaze_assist_strength": 0.55,
            "gaze_assist_deadzone": 0.10,
            "gaze_assist_max_yaw_deg": 32.0,
            "gaze_assist_max_pitch_deg": 22.0,
            "axis_configs": _axes_dict(
                yaw=(True, 1.50, False),
                pitch=(True, 1.40, False),
                roll=(True, 0.80, False),
                x=(True, 0.85, False),
                y=(True, 0.85, False),
                z=(True, 0.85, False),
            ),
        },
    ),
    "tactical_fps": GameProfileSpec(
        profile_id="tactical_fps",
        name_pl="Arma 3 / DayZ / Squad (Taktyczny FPS)",
        name_en="Arma 3 / DayZ / Squad (Tactical FPS)",
        games_hint="Arma 3, Arma Reforger, DayZ, Squad",
        desc_pl="Czysty free-look rotacyjny bez bujania celownikiem: Roll oraz X/Y/Z wyłączone, Low Latency i subtelny Extended View.",
        desc_en="Clean rotational free-look without sight sway: Roll & X/Y/Z disabled, Low Latency, subtle Extended View.",
        payload={
            "head_sensitivity": 1.15,
            "deadzone_rot": 1.5,
            "smoothing": 0.30,
            "low_latency_mode": True,
            "lost_face_mode": "hold",
            "gaze_assisted_6dof": True,
            "gaze_assist_strength": 0.25,
            "gaze_assist_deadzone": 0.18,
            "gaze_assist_max_yaw_deg": 18.0,
            "gaze_assist_max_pitch_deg": 10.0,
            "axis_configs": _axes_dict(
                yaw=(True, 1.30, False),
                pitch=(True, 1.10, False),
                roll=(False, 0.0, False),
                x=(False, 0.0, False),
                y=(False, 0.0, False),
                z=(False, 0.0, False),
            ),
        },
    ),
    "offroad_sim": GameProfileSpec(
        profile_id="offroad_sim",
        name_pl="Farming Simulator / SnowRunner (Maszyny i Off-road)",
        name_en="Farming Simulator / SnowRunner (Machinery & Off-road)",
        games_hint="Farming Simulator 22/25, SnowRunner, Expeditions",
        desc_pl="Spokojna, stabilna kamera kabiny i ładowacza: wyższe wygładzanie, Roll wyłączony, delikatna translacja X/Y/Z.",
        desc_en="Calm, steady cab & loader camera: higher smoothing, Roll off, gentle X/Y/Z translation.",
        payload={
            "head_sensitivity": 1.10,
            "deadzone_rot": 2.0,
            "smoothing": 0.55,
            "low_latency_mode": False,
            "lost_face_mode": "hold",
            "gaze_assisted_6dof": True,
            "gaze_assist_strength": 0.35,
            "gaze_assist_deadzone": 0.14,
            "gaze_assist_max_yaw_deg": 24.0,
            "gaze_assist_max_pitch_deg": 14.0,
            "axis_configs": _axes_dict(
                yaw=(True, 1.25, False),
                pitch=(True, 1.05, False),
                roll=(False, 0.0, False),
                x=(True, 0.40, False),
                y=(True, 0.40, False),
                z=(True, 0.40, False),
            ),
        },
    ),
}


def list_builtin_profiles() -> list[GameProfileSpec]:
    """Return all built-in game profiles in display order."""
    return list(BUILTIN_GAME_PROFILES.values())


def get_builtin_profile(profile_id: str) -> GameProfileSpec:
    """Look up a built-in profile by ID or alias (e.g. ``'flight'`` -> ``'flight_civil'``)."""
    key = str(profile_id).strip().lower()
    canonical = PROFILE_ALIASES.get(key, key)
    spec = BUILTIN_GAME_PROFILES.get(canonical)
    if spec is None:
        raise ValueError(
            f"Unknown built-in game profile {profile_id!r}; expected one of {tuple(BUILTIN_GAME_PROFILES)}"
        )
    return spec


def get_custom_profile_name(entry: Mapping[str, Any], profile_id: str) -> str:
    """Extract display name for a stored custom profile entry."""
    raw_name = entry.get("name")
    if isinstance(raw_name, str) and raw_name.strip():
        return raw_name.strip()
    return profile_id.removeprefix("custom:")


def extract_profile_payload(settings: AppSettings) -> dict[str, Any]:
    """Extract only 6DoF gaming parameters from ``settings`` (never camera, calibration, or UDP)."""
    full = settings.to_dict()
    payload: dict[str, Any] = {}
    for key in PROFILE_PAYLOAD_KEYS:
        if key in full:
            payload[key] = copy.deepcopy(full[key])
    return payload


def apply_profile_payload(
    settings: AppSettings,
    payload: Mapping[str, Any],
    profile_id: str,
) -> AppSettings:
    """Return a copy of ``settings`` with gaming ``payload`` overlaid and ``active_profile_id`` set.

    Preserves camera, calibration, UDP/FreeTrack endpoints, hotkeys, language, and overlay settings.
    """
    merged = settings.to_dict()
    for key in PROFILE_PAYLOAD_KEYS:
        if key not in payload:
            continue
        if key == "axis_configs" and isinstance(payload[key], Mapping):
            axes_merged = dict(merged.get("axis_configs") or {})
            for axis in SIXDOF_AXES:
                if axis in payload[key]:
                    val = payload[key][axis]
                    axes_merged[axis] = (
                        val.to_dict() if isinstance(val, AxisConfig) else copy.deepcopy(val)
                    )
            merged["axis_configs"] = axes_merged
        else:
            merged[key] = copy.deepcopy(payload[key])

    merged["active_profile_id"] = str(profile_id).strip() or "default"
    return AppSettings.from_dict(merged)


def apply_game_profile(settings: AppSettings, profile_id: str) -> AppSettings:
    """Apply a built-in (including aliases) or custom profile to a fresh copy of ``settings``."""
    raw_key = str(profile_id).strip()
    low_key = raw_key.lower()
    canonical = PROFILE_ALIASES.get(low_key, low_key)

    if canonical in BUILTIN_GAME_PROFILES:
        spec = BUILTIN_GAME_PROFILES[canonical]
        return apply_profile_payload(settings, spec.payload, spec.profile_id)

    customs = settings.custom_profiles if isinstance(settings.custom_profiles, dict) else {}
    matched_id: str | None = None
    if raw_key in customs:
        matched_id = raw_key
    else:
        for cid in customs:
            if cid.lower() == low_key:
                matched_id = cid
                break

    if matched_id is not None:
        entry = customs[matched_id]
        if isinstance(entry, Mapping):
            payload = entry.get("payload") if isinstance(entry.get("payload"), Mapping) else entry
            return apply_profile_payload(settings, payload, matched_id)

    raise ValueError(f"Unknown game profile: {profile_id!r}")


def _slugify_custom_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return f"custom:{slug or 'profile'}"


def save_custom_profile(settings: AppSettings, name: str) -> tuple[AppSettings, str]:
    """Save current 6DoF gaming parameters as a custom user profile and return ``(updated, profile_id)``."""
    clean_name = str(name).strip()
    if not clean_name:
        raise ValueError("Custom profile name must not be empty")

    updated = AppSettings.from_dict(settings.to_dict())
    profile_id = _slugify_custom_id(clean_name)

    # Reuse ID if updating an existing custom profile with the same name; otherwise disambiguate slug collision
    existing = updated.custom_profiles.get(profile_id)
    if existing is not None and get_custom_profile_name(existing, profile_id).lower() != clean_name.lower():
        suffix = 2
        while f"{profile_id}_{suffix}" in updated.custom_profiles:
            suffix += 1
        profile_id = f"{profile_id}_{suffix}"

    updated.custom_profiles[profile_id] = {
        "name": clean_name,
        "payload": extract_profile_payload(updated),
    }
    updated.active_profile_id = profile_id
    return updated, profile_id


def delete_custom_profile(settings: AppSettings, profile_id: str) -> AppSettings:
    """Delete a user custom profile by ID (built-in profiles cannot be deleted)."""
    raw_key = str(profile_id).strip()
    low_key = raw_key.lower()
    canonical = PROFILE_ALIASES.get(low_key, low_key)

    if canonical in BUILTIN_GAME_PROFILES:
        raise ValueError(f"Cannot delete built-in game profile: {profile_id!r}")

    updated = AppSettings.from_dict(settings.to_dict())
    if raw_key not in updated.custom_profiles:
        raise ValueError(f"Custom game profile not found: {profile_id!r}")

    del updated.custom_profiles[raw_key]
    if updated.active_profile_id == raw_key:
        updated.active_profile_id = "default"
    return updated

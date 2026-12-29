"""Lightweight Polish / English internationalization dictionary for the desktop UI."""

from __future__ import annotations

from typing import Any

DEFAULT_LANGUAGE: str = "pl"

TRANSLATIONS: dict[str, dict[str, str]] = {
    "pl": {
        # Main window & top bar
        "app_title": "Beam Eye Tracker — 6DoF & Śledzenie Wzroku",
        "btn_recenter": "Wyśrodkuj ({key})",
        "btn_pause": "Pauza ({key})",
        "btn_resume": "Wznów ({key})",
        "badge_paused": "WSTRZYMANO",
        "badge_tracking": "ŚLEDZENIE AKTYWNE",
        "badge_no_face": "BRAK TWARZY",
        "badge_calibrated": "Skalibrowano ({acc:.1f}% | {err:.2f}°)",
        "badge_uncalibrated": "Nieskalibrowano",
        # Main tabs
        "tab_general": "GENERAL",
        "tab_features": "FEATURES",
        # GENERAL subtabs
        "subtab_tracker": "Tracker",
        "subtab_camera": "Kamera",
        "subtab_general": "Ogólne",
        "subtab_performance": "Wydajność",
        "subtab_hotkeys": "Klawisze",
        # FEATURES subtabs
        "subtab_ingame": "Kamera w Grze (6DoF)",
        "subtab_game_conn": "Połączenie z Grą",
        "subtab_overlay": "Nakładka Wzroku",
        "subtab_productivity": "Produktywność i Prywatność",
        # Tracker subtab
        "grp_engine": "Silnik Śledzenia i Podgląd",
        "lbl_engine": "Silnik śledzenia:",
        "chk_show_mesh": "Pokaż siatkę twarzy i tęczówki",
        "chk_show_gaze_ray": "Pokaż wektor wzroku",
        "grp_calib": "Kalibracja Wzroku",
        "lbl_calib_mode": "Tryb kalibracji:",
        "lbl_calib_monitor": "Monitor kalibracji:",
        "btn_start_calib": "Rozpocznij pełnoekranową kalibrację",
        "grp_telemetry": "Telemetria 6DoF na żywo",
        # Camera subtab
        "grp_camera_device": "Urządzenie Kamery",
        "lbl_camera_select": "Wybierz kamerę:",
        "btn_refresh_cameras": "Odśwież",
        "lbl_target_fps": "Docelowe FPS:",
        "chk_mirror": "Odbicie lustrzane podglądu",
        "chk_sim_mode": "Tryb testowy (symulacja bez kamery)",
        "grp_camera_mount": "Położenie i Pochylenie Kamery",
        "lbl_camera_pos": "Pozycja kamery:",
        "lbl_camera_tilt": "Kąt pochylenia:",
        # General subtab
        "grp_general_app": "Ustawienia Aplikacji",
        "lbl_language": "Język interfejsu:",
        "chk_minimize_tray": "Minimalizuj do zasobnika systemowego (System Tray)",
        # Performance subtab
        "grp_perf_profile": "Wydajność i Opóźnienia",
        "lbl_perf_profile": "Profil wydajności:",
        "chk_low_latency": "Tryb niskich opóźnień (Low Latency)",
        # Hotkeys subtab
        "grp_hotkeys": "Globalne Skróty Klawiszowe (działają w grach)",
        "hk_recenter_6dof": "Wyśrodkuj śledzenie głowy (6DoF):",
        "hk_recenter_gaze": "Wyśrodkuj wzrok (korekta środka):",
        "hk_toggle_pause": "Wstrzymaj / Wznów śledzenie:",
        "hk_toggle_overlay": "Pokaż / Ukryj nakładkę wzroku:",
        "btn_reset_hotkeys": "Przywróć domyślne skróty",
        # In-Game 6DoF subtab
        "grp_presets": "Szybkie Presety Gier",
        "btn_preset_ets2": "Preset: ETS2 / Jazda",
        "btn_preset_flight": "Preset: Lot (MSFS/DCS)",
        "btn_preset_default": "Domyślne 1:1",
        "grp_basic_6dof": "Podstawowe Sterowanie 6DoF",
        "chk_head_tracking": "Włącz śledzenie głowy (6DoF)",
        "chk_eye_tracking": "Włącz śledzenie oczu",
        "lbl_head_sens": "Czułość głowy:",
        "lbl_eye_sens": "Czułość oczu:",
        "lbl_deadzone": "Strefa martwa obrotu:",
        "lbl_smoothing": "Wygładzanie filtru:",
        "grp_extended_view": "Gaze-Assisted 6DoF (Extended View — Oczy + Głowa)",
        "chk_gaze_assist": "Domieszaj ruch oczu do kamery w grze (Extended View)",
        "lbl_gaze_strength": "Siła domieszania oczu:",
        "lbl_gaze_deadzone": "Martwa strefa środka:",
        "lbl_gaze_max_yaw": "Maks. obrót Yaw oczami:",
        "lbl_gaze_max_pitch": "Maks. pochylenie Pitch oczami:",
        "grp_axis_controls": "Regulacja Poszczególnych Osi (6DoF)",
        "col_axis_enable": "Włącz",
        "col_axis_name": "Oś",
        "col_axis_scale": "Skala",
        "col_axis_invert": "Odwróć",
        # Game connection subtab
        "grp_udp": "OpenTrack UDP (Sieć lokalna)",
        "chk_udp_enabled": "Włącz transmisję OpenTrack UDP",
        "lbl_udp_host": "Adres IP hosta:",
        "lbl_udp_port": "Port UDP:",
        "lbl_lost_face": "Po utracie twarzy:",
        "grp_freetrack": "Natywny protokół FreeTrack 2.0 / TrackIR",
        "chk_freetrack": "Emulacja FreeTrack 2.0 / TrackIR (FT_SharedMem)",
        # Overlay subtab
        "grp_overlay_settings": "Wygląd i Zachowanie Nakładki",
        "chk_overlay_show": "Pokaż pływającą nakładkę wzroku ({key})",
        "lbl_overlay_monitor": "Monitor nakładki:",
        "lbl_overlay_radius": "Promień bańki:",
        "lbl_overlay_alpha": "Przezroczystość:",
        "btn_overlay_color": "Kolor bańki wzroku (RGB)...",
        "chk_overlay_obs": "Ukryj nakładkę w OBS / przechwytywaniu ekranu (Windows)",
        "lbl_overlay_smoothing": "Stabilność i płynność nakładki (Blokada fiksacji):",
        "grp_overlay_vor": "Kompensacja Ruchów Głowy (VOR) i Korekta Środka",
        "lbl_vor_yaw": "Kompensacja głowy VOR — Poziom (Yaw):",
        "lbl_vor_pitch": "Kompensacja głowy VOR — Pion (Pitch):",
        "btn_recenter_gaze": "Wyśrodkuj wzrok ({key})",
        "btn_reset_gaze_offset": "Resetuj korektę",
        # Productivity & Privacy subtab
        "grp_mouse_warp": "Mouse Gaze Warp (Skok kursora myszy)",
        "chk_mouse_warp": "Włącz Mouse Gaze Warp (skok kursora do miejsca wzroku po ruchu myszą)",
        "lbl_warp_dist": "Min. dystans skoku kursora:",
        "lbl_warp_cooldown": "Odstęp (cooldown):",
        "grp_smart_blur": "SmartBlur — Ochrona Prywatności Ekranu",
        "chk_smart_blur": "Włącz SmartBlur (przyciemnienie ekranu gdy odwrócisz wzrok)",
        "lbl_blur_delay": "Opóźnienie aktywacji:",
        "lbl_blur_dim": "Poziom przyciemnienia:",
        "lbl_blur_yaw": "Kąt odwrócenia głowy:",
        "smart_blur_banner": "SmartBlur — Ochrona prywatności",
        # Tray menu
        "tray_show": "Pokaż okno",
        "tray_recenter_6dof": "Wyśrodkuj 6DoF",
        "tray_recenter_gaze": "Wyśrodkuj wzrok",
        "tray_pause": "Pauza / Wznów",
        "tray_overlay": "Nakładka Wzroku",
        "tray_quit": "Zakończ",
    },
    "en": {
        # Main window & top bar
        "app_title": "Beam Eye Tracker — 6DoF & Eye Tracking",
        "btn_recenter": "Recenter ({key})",
        "btn_pause": "Pause ({key})",
        "btn_resume": "Resume ({key})",
        "badge_paused": "PAUSED",
        "badge_tracking": "TRACKING ACTIVE",
        "badge_no_face": "NO FACE",
        "badge_calibrated": "Calibrated ({acc:.1f}% | {err:.2f}°)",
        "badge_uncalibrated": "Uncalibrated",
        # Main tabs
        "tab_general": "GENERAL",
        "tab_features": "FEATURES",
        # GENERAL subtabs
        "subtab_tracker": "Tracker",
        "subtab_camera": "Camera",
        "subtab_general": "General",
        "subtab_performance": "Performance",
        "subtab_hotkeys": "Hotkeys",
        # FEATURES subtabs
        "subtab_ingame": "In-Game Camera (6DoF)",
        "subtab_game_conn": "Game Connection",
        "subtab_overlay": "Gaze Overlay",
        "subtab_productivity": "Productivity & Privacy",
        # Tracker subtab
        "grp_engine": "Tracking Engine & Preview",
        "lbl_engine": "Tracking engine:",
        "chk_show_mesh": "Show face mesh & irises",
        "chk_show_gaze_ray": "Show gaze ray",
        "grp_calib": "Eye Gaze Calibration",
        "lbl_calib_mode": "Calibration mode:",
        "lbl_calib_monitor": "Calibration monitor:",
        "btn_start_calib": "Start fullscreen calibration",
        "grp_telemetry": "Live 6DoF Telemetry",
        # Camera subtab
        "grp_camera_device": "Camera Device",
        "lbl_camera_select": "Select camera:",
        "btn_refresh_cameras": "Refresh",
        "lbl_target_fps": "Target FPS:",
        "chk_mirror": "Mirror camera preview",
        "chk_sim_mode": "Test mode (synthetic simulation)",
        "grp_camera_mount": "Camera Position & Tilt",
        "lbl_camera_pos": "Camera position:",
        "lbl_camera_tilt": "Tilt angle:",
        # General subtab
        "grp_general_app": "Application Settings",
        "lbl_language": "Interface language:",
        "chk_minimize_tray": "Minimize to system tray",
        # Performance subtab
        "grp_perf_profile": "Performance & Latency",
        "lbl_perf_profile": "Performance profile:",
        "chk_low_latency": "Low Latency mode",
        # Hotkeys subtab
        "grp_hotkeys": "Global Hotkeys (work in fullscreen games)",
        "hk_recenter_6dof": "Recenter head tracking (6DoF):",
        "hk_recenter_gaze": "Recenter gaze (center offset):",
        "hk_toggle_pause": "Pause / Resume tracking:",
        "hk_toggle_overlay": "Show / Hide gaze overlay:",
        "btn_reset_hotkeys": "Restore default hotkeys",
        # In-Game 6DoF subtab
        "grp_presets": "Quick Gaming Presets",
        "btn_preset_ets2": "Preset: ETS2 / Driving",
        "btn_preset_flight": "Preset: Flight (MSFS/DCS)",
        "btn_preset_default": "Default 1:1",
        "grp_basic_6dof": "Basic 6DoF Controls",
        "chk_head_tracking": "Enable head tracking (6DoF)",
        "chk_eye_tracking": "Enable eye tracking",
        "lbl_head_sens": "Head sensitivity:",
        "lbl_eye_sens": "Eye sensitivity:",
        "lbl_deadzone": "Rotation deadzone:",
        "lbl_smoothing": "Filter smoothing:",
        "grp_extended_view": "Gaze-Assisted 6DoF (Extended View — Eyes + Head)",
        "chk_gaze_assist": "Blend eye gaze into in-game camera (Extended View)",
        "lbl_gaze_strength": "Eye blend strength:",
        "lbl_gaze_deadzone": "Center deadzone:",
        "lbl_gaze_max_yaw": "Max eye Yaw angle:",
        "lbl_gaze_max_pitch": "Max eye Pitch angle:",
        "grp_axis_controls": "Per-Axis Controls (6DoF)",
        "col_axis_enable": "Enable",
        "col_axis_name": "Axis",
        "col_axis_scale": "Scale",
        "col_axis_invert": "Invert",
        # Game connection subtab
        "grp_udp": "OpenTrack UDP (Local Network)",
        "chk_udp_enabled": "Enable OpenTrack UDP stream",
        "lbl_udp_host": "Host IP address:",
        "lbl_udp_port": "UDP port:",
        "lbl_lost_face": "On lost face:",
        "grp_freetrack": "Native FreeTrack 2.0 / TrackIR Protocol",
        "chk_freetrack": "FreeTrack 2.0 / TrackIR emulation (FT_SharedMem)",
        # Overlay subtab
        "grp_overlay_settings": "Overlay Appearance & Behavior",
        "chk_overlay_show": "Show floating gaze overlay ({key})",
        "lbl_overlay_monitor": "Overlay monitor:",
        "lbl_overlay_radius": "Bubble radius:",
        "lbl_overlay_alpha": "Opacity:",
        "btn_overlay_color": "Gaze bubble color (RGB)...",
        "chk_overlay_obs": "Hide overlay from OBS / screen capture (Windows)",
        "lbl_overlay_smoothing": "Overlay stability & smoothness (Fixation lock):",
        "grp_overlay_vor": "Head Motion Compensation (VOR) & Center Offset",
        "lbl_vor_yaw": "Head VOR compensation — Horizontal (Yaw):",
        "lbl_vor_pitch": "Head VOR compensation — Vertical (Pitch):",
        "btn_recenter_gaze": "Center gaze ({key})",
        "btn_reset_gaze_offset": "Reset offset",
        # Productivity & Privacy subtab
        "grp_mouse_warp": "Mouse Gaze Warp",
        "chk_mouse_warp": "Enable Mouse Gaze Warp (jump cursor to gaze on mouse move)",
        "lbl_warp_dist": "Min warp distance:",
        "lbl_warp_cooldown": "Cooldown:",
        "grp_smart_blur": "SmartBlur — Screen Privacy Protection",
        "chk_smart_blur": "Enable SmartBlur (dim screen when looking away)",
        "lbl_blur_delay": "Activation delay:",
        "lbl_blur_dim": "Dimming level:",
        "lbl_blur_yaw": "Look-away head angle:",
        "smart_blur_banner": "SmartBlur — Privacy Protection",
        # Tray menu
        "tray_show": "Show window",
        "tray_recenter_6dof": "Recenter 6DoF",
        "tray_recenter_gaze": "Center gaze",
        "tray_pause": "Pause / Resume",
        "tray_overlay": "Gaze Overlay",
        "tray_quit": "Quit",
    },
}


def tr(key: str, /, lang: str = DEFAULT_LANGUAGE, **kwargs: Any) -> str:
    """Translate ``key`` for ``lang`` (``"pl"`` or ``"en"``) with safe fallback and formatting."""
    lang_key = str(lang or DEFAULT_LANGUAGE).strip().lower()
    if lang_key not in TRANSLATIONS:
        lang_key = DEFAULT_LANGUAGE

    text = TRANSLATIONS[lang_key].get(key)
    if text is None:
        text = TRANSLATIONS[DEFAULT_LANGUAGE].get(key, key)

    if kwargs:
        try:
            return text.format(**kwargs)
        except (KeyError, ValueError, IndexError):
            return text
    return text

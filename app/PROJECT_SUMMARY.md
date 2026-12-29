# Beam Eye Tracker Clone — AI & Developer Technical Handoff

Skondensowane kompendium architektury, niezmienników matematycznych i wniosków z realnych testów na kamerze. Przeczytanie tego pliku wystarcza, aby bezpiecznie rozwijać projekt bez łamania działających mechanizmów.

---

## 1. Aktualny stan i historia etapów

- **Status**: Etapy **1 → 2 → 2.5–2.10 → 3 → 4 (4A–4D)** ukończone.
- **Testy**: Pełny zestaw testów jednostkowych `unittest` / `pytest` w 12 plikach (`python -m unittest discover -s tests -v`) + dry-run `python scripts/build_exe.py --check-only` + headless GUI smoke test (`python app/main.py --sim --screenshot smoke.png`).
- **Wydajność referencyjna (CPU XNNPACK)**: MediaPipe FaceLandmarker 478-pkt działa w `~2.1 ms/klatkę` (640×480) i `~4.4 ms/klatkę` (1280×720).
- **Kamienie milowe**:
  - **Etap 1**: Rozbicie monolitu na pakiety (`config/`, `core/`, `tracking/`, `outputs/`, `ui/`), naprawa wyścigów kamery (`QMutex`), `mechanics.json` (19 stałych), limity krzywych `90°/60°/45°`, recenter na `raw_pose`, prawdziwa regresja + RMSE, persystencja JSON.
  - **Etap 2 (i 2.5–2.10)**: `MediaPipeLandmarkTracker` (Tasks API, 468-pkt macierz + `solvePnP` fallback), oś Y oczu względem sztywnych kącików (`0.25 * eye_w`), fuzja `eyeLook*` blendshapes + blink hold, 720p MJPG, 2-stanowy `GazeFixationFilter` + animacja 60 Hz, kalibracja 1:1 pełny ekran (5/9-pkt) + fizyczny model **VOR** (`eye_vor_linear`) z 6s auto-kalibracją `fit_vor_head_gains` i wygładzaniem `yaw`/`pitch` w nakładce.
  - **Etap 3**: `FreeTrackBroadcaster` (`FT_SharedMem`), globalne skróty Win32 (`RegisterHotKey`/`WM_HOTKEY`) z rebindingiem, zasobnik systemowy (`QSystemTrayIcon` z wyłączaniem `QImage`), profile wydajności `eco`/`balanced`/`gaming` + `Low Latency`, usunięcie autostartu Windows.
  - **Etap 4 (4A–4D)**: Gaze-Assisted 6DoF (Extended View), pełna regulacja 6 osi (`AxisConfig`), **8 predefiniowanych profili gier + własne profile + podmenu w zasobniku**, **graficzny edytor krzywych 6DoF na żywo** (`ResponseCurveEditorWidget` + `AxisConfig.curve_points`), wybór koloru RGB i ukrywanie nakładki w OBS (`SetWindowDisplayAffinity`), `Mouse Gaze Warp`, `SmartBlur`, live i18n `PL`/`EN`, przenośny skrypt `scripts/build_exe.py`.

---

## 2. Mapa modułów i przepływ danych

| Ścieżka | Odpowiedzialność |
|---|---|
| `app/main.py` | Cienki entrypoint CLI (`--screenshot`, `--video`, `--sim`, `--tracker`, `--settings`). |
| `app/mechanics.json`, `app/MECHANICS.md` | 19 zdekompilowanych stałych i wzorów referencyjnych. |
| `app/config/mechanics_loader.py` | Typowany loader `MechanicsConfig` (w tym `privacy_dim_intensity`) z fallbackiem przy braku pliku. |
| `app/config/settings_store.py` | Atomowy zapis/odczyt `AppSettings`, `AxisConfig` (z `curve_points`), walidacja i `DEFAULT_HOTKEYS` (**brak pola autostartu**). |
| `app/config/profiles.py` | `BUILTIN_GAME_PROFILES` (8 profili gier + alias `flight`), `apply_game_profile()`, `save_custom_profile()`, `delete_custom_profile()` (nie nadpisują kamery/kalibracji/UDP). |
| `app/config/i18n.py` | Symetryczny słownik `TRANSLATIONS` (`pl`/`en`) i `tr(key, /, lang=..., **kwargs)`. |
| `app/core/models.py` | `Pose6DoF`, `TrackingFrame`, `CalibrationProfile` (`effective_head_comp_gain_x/y()`, clamp VOR `[0.0, 3.5]`). |
| `app/core/head_pose_math.py` | `decompose_facial_matrix()` (OpenGL 4×4 → 6DoF), `solve_head_pose_pnp()`, `apply_camera_mount_compensation()`, `compute_iris_gaze_features()`. |
| `app/core/calibration_math.py` | `get_calibration_targets(5\|9)`, `trim_saccade_samples()`, `reject_outliers_mad()`, `fit_gaze_calibration()` (`eye_vor_linear` + starsze modele), `fit_vor_head_gains()`, `apply_gaze_calibration()`, `compute_recenter_offsets()`. |
| `app/core/filters.py` | `OneEuroFilter`, `PoseFilterBank` (8 osi), 2-stanowy `GazeFixationFilter` (`create_gaze_screen_filter()`). |
| `app/core/curves.py` | `apply_curve()`, `evaluate_custom_curve()`, `sample_axis_curve()`, `default_control_points_for_axis()`, `compute_gaze_assist_angles()`, `apply_pose_curves()` (limity `90°/60°/45°`). |
| `app/core/privacy.py` | `SmartBlurController` — czysta, deterministyczna maszyna stanów (delay, fade-in/out, brak zależności Qt/OS). |
| `app/tracking/base.py`, `model_manager.py` | Abstrakcja `BaseTracker` i wyszukiwanie/pobieranie `face_landmarker.task`. |
| `app/tracking/landmark_tracker.py` | `MediaPipeLandmarkTracker` (Tasks API `FaceLandmarker`, 468-pkt macierz primary + `solvePnP` fallback, EMA cech oka + blink hold, lekkie `mesh_contours`). |
| `app/tracking/haar_tracker.py` | `HaarFaceTracker` (fallback CPU, jednokrotny `CLAHE`, histereza, bez mutacji klatki). |
| `app/tracking/camera_worker.py` | `CameraWorker(QThread)` — wyłączny właściciel `cv2.VideoCapture` (`QMutex`), `create_tracker()`, potok Extended View z blink hold, profile `eco`/`balanced`/`gaming`, `low_latency_mode`, `set_preview_enabled()`. |
| `app/outputs/opentrack_udp.py` | `OpenTrackBroadcaster` (48 B `<6d` UDP, `lost_face_mode` `hold`/`center`). |
| `app/outputs/freetrack_shm.py` | `FreeTrackBroadcaster` (`FT_SharedMem`, 92 B `FTData` `<I2i6f6f8f` w buforze 128 B, radiany/mm, `DataID`). |
| `app/system/global_hotkeys.py` | `parse_hotkey_string()` + `GlobalHotkeyManager` (`RegisterHotKey`/`WM_HOTKEY`, `enabled=False` dla headless/testów). |
| `app/system/mouse_warp.py` | `MouseGazeWarper` (Win32 `GetCursorPos`/`SetCursorPos`, próg intencjonalnego ruchu, min. dystans, cooldown, ochrona przed self-retriggerem). |
| `app/ui/widgets.py` | `VideoPreviewWidget` (`mesh_contours`/tęczówki/wektor wzroku lub fallback Haar), `HeadOrientationGizmo` (3D sześcian). |
| `app/ui/curve_editor.py` | `ResponseCurveEditorWidget` — interaktywny graficzny edytor krzywych 6DoF (LPM drag, 2× klik dodaj, PPM usuń, żywy wskaźnik). |
| `app/ui/gaze_overlay.py` | `GazeOverlayWindow` (click-through, wybór monitora, `_yaw_filter`/`_pitch_filter`, `GazeFixationFilter`, 60 Hz, blink freeze, Win32 `SetWindowDisplayAffinity` dla OBS). |
| `app/ui/smart_blur_overlay.py` | `SmartBlurOverlayWindow` (click-through pełnoekranowa zasłona prywatności, 0% CPU gdy ukryta, wyłączona w `--screenshot`). |
| `app/ui/calibration_wizard.py` | `CalibrationWizard` + `GazeDotCanvas` (1:1 pełny ekran w Kroku 2, pauza przed 6s VOR, `QTimer` czyszczony w `_cleanup()`). |
| `app/ui/main_window.py` | `BeamEyeTrackerApp` (0 martwych kontrolek UI, live `retranslate_ui()` PL/EN, zasobnik z podmenu profili gier, rebinding skrótów, suwaki VOR `0..350%`, `Shift+F12`). |
| `scripts/build_exe.py` | Przenośny skrypt pakowania do `.exe` przez `PyInstaller` (`--check-only`, `--onedir`, `--onefile`). |
| `tests/test_*.py` | 12 plików testowych (`filters`, `curves_mechanics`, `calibration`, `head_pose_math`, `haar_tracker`, `landmark_tracker`, `opentrack_udp`, `freetrack_shm`, `global_hotkeys`, `privacy_warp_i18n`, `profiles`, `settings`). |

### Przepływ klatki w potoku

```text
Webcam / --video / --sim
  └─ CameraWorker (QThread, QMutex, 720p MJPG)
       ├─ MediaPipeLandmarkTracker (lub HaarFaceTracker) -> raw_pose (6DoF + eye_gaze + blend_gaze + mesh)
       ├─ apply_camera_mount_compensation(raw_pose, camera_position, camera_tilt_deg)
       ├─ [opcjonalnie Extended View]: apply_gaze_calibration(raw_pose) -> 1-Euro (z blink hold) -> gaze_screen_xy
       ├─ recenter_offsets (z raw_pose) -> apply_pose_curves (krzywa param./własna + Extended View + AxisConfig + limity 90°/60°/45°) -> PoseFilterBank -> filtered_pose
       └─ emit frame_ready(QImage | empty_in_tray, raw_pose, filtered_pose)
            ├─ OpenTrackBroadcaster (UDP 48 B <6d, hold/center)
            ├─ FreeTrackBroadcaster (FT_SharedMem 92 B, rad/mm, hold/center)
            ├─ GazeOverlayWindow (raw_pose -> smooth yaw/pitch -> apply_gaze_calibration(VOR) -> GazeFixationFilter -> 60 Hz anim + OBS affinity)
            ├─ MouseGazeWarper + SmartBlurController -> SmartBlurOverlayWindow
            ├─ CalibrationWizard (wyłącznie raw_pose, pomija is_blinking)
            └─ VideoPreviewWidget + HeadOrientationGizmo + ResponseCurveEditorWidget (żywy punkt)
```

---

## 3. Krytyczne niezmienniki i „pułapki”, których NIE WOLNO zepsuć

1. **`mediapipe==1.3.0` na Python 3.13 (`HAS_SOLUTIONS=False`)**: używać wyłącznie `mediapipe.tasks.python.vision.FaceLandmarker` i ładować model przez `BaseOptions(model_asset_buffer=Path(p).read_bytes())`, nigdy `model_asset_path` (ścieżki ze spacjami na Windows).
2. **Ujednolicona konwencja osi**:
   - **6DoF głowy**: `+x` prawo (cm), `+y` góra (cm), `+z` od kamery (cm), `+yaw` w prawo (deg), `+pitch` w górę (deg), `+roll` prawe ucho w dół (deg). `R = Rz(+roll) @ Ry(-yaw) @ Rx(-pitch)`.
   - **Wzrok / ekran (Y-down)**: `+gaze_x` prawo, `+gaze_y` dół; `(sx, sy) ∈ [0.0, 1.0]`. W `compute_gaze_assist_angles()`: `sx > 0.5 → +yaw`, `sy > 0.5 → -pitch`.
3. **Oś Y oczu i opadanie powieki**: w `_compute_single_eye_ratio()` pionowe `ry` liczone od sztywnego środka kącików oczu i dzielone przez `0.25 * eye_w` (NIE `0.5 * eye_h`). Fuzja blendshapes `eyeLook*` `60/40` (X) i `35/65` (Y) + blink hold.
4. **Model kalibracji `eye_vor_linear`**: regresja wyłącznie na 4 cechach oka `[1, ex, ey, bx, by]` (5× kara krzyżowa) + fizyczny VOR (`+gain_x * Δyaw / fov_x`, `-gain_y * Δpitch / fov_y`). `fit_vor_head_gains()` używa 1-iteracyjnego MAD na 1D rezyduach (`3.5 * sigma_mad`, NIE na surowych 6-krotkach!), `min_angle_std_deg = 1.5°`, domyślny limit `max_gain = 2.5`. W `GazeOverlayWindow` wygładzać `yaw`/`pitch` przed VOR.
5. **`GazeFixationFilter`**: 3-klatkowa mediana + cold-start (`_frame_count < 3`) + 2-stanowa blokada `LOCKED`/`UNLOCKED` ze spójnością kierunkową (`dot > 0.5`), `pursuit=4`, `saccade=2`, `lock_radius=0.060` @ `0.5`, `beta=1.8` + animacja 60 Hz.
6. **Współbieżność i kamery**: zero `cv2.VideoCapture` w wątku GUI; wszystko w `CameraWorker` pod `QMutex`, `CAP_DSHOW` + fallback `CAP_MSMF`, `1280×720` MJPG + `CAP_PROP_BUFFERSIZE=1`, bez sztucznego `sleep` na fizycznej kamerze.
7. **Kalibracja 1:1 i i18n**: Krok 2 ukrywa nagłówki/marginesy (`GazeDotCanvas` = 100% monitora), brak tekstu u dołu ekranu, pauza przed 6s VOR, instancyjny `QTimer` czyszczony w `_cleanup()`. W `i18n.py` parametr `key` funkcji `tr(key, /, lang=..., **kwargs)` MUSI być positional-only (aby nie kolidował z placeholderem `{key}`).
8. **Globalne skróty, `--screenshot` i decyzje produktowe**: lokalne `QShortcut` tylko gdy globalna rejestracja nie powiodła się; w `--screenshot` wyłączone są globalne skróty, tray, OBS Win32 affinity, `MouseGazeWarper` i `SmartBlurOverlayWindow`. **BEZ autostartu Windows** (zero `chk_boot`/`winreg`).

---

## 4. Konfiguracja, ścieżki i komendy weryfikacyjne

- **Ustawienia użytkownika**: `%APPDATA%\BeamEyeTrackerClone\settings.json` (zapis atomowy, nadpisywalny flagą `--settings`).
- **Parametry silnika**: `app/mechanics.json` (19 stałych).
- **Model binarny**: `app/models/face_landmarker.task` (gitignored).
- **Weryfikacja**:
  ```bash
  python -m unittest discover -s tests -v
  python scripts/build_exe.py --check-only
  python app/main.py --sim --screenshot smoke.png
  ```

---

## 5. Przyszłe pomysły (Etap 5 — opcjonalne rozszerzenia)

1. **Auto-Profile Switcher**: opcjonalne wykrywanie aktywnego okna/procesu `.exe` gry na Windows (`GetForegroundWindow` + nazwa procesu) i automatyczne przełączanie przypisanego profilu gry.
2. **Eksport/Import profili gier**: zapis i udostępnianie pojedynczych profili (z własnymi krzywymi `curve_points`) jako osobnych plików `.json`.
3. **Asymetryczne krzywe odpowiedzi (lewo ≠ prawo / góra ≠ dół)** dla nietypowego ustawienia fotela lub wielu monitorów.
4. **Automatyczne testy CI (GitHub Actions)** uruchamiające `unittest` i `scripts/build_exe.py --check-only` przy każdym pushu.

# Beam Eye Tracker Clone — AI & Developer Technical Handoff

Skondensowane kompendium architektury, niezmienników matematycznych i wniosków z realnych testów na kamerze. Przeczytanie tego pliku wystarcza, aby bezpiecznie rozwijać projekt bez łamania działających mechanizmów.

---

## 1. Aktualny stan i historia etapów

- **Status**: Etapy **1 → 2 → 2.5–2.10 → 3** ukończone i zweryfikowane.
- **Testy**: **68/68** testów jednostkowych PASS w 10 plikach (`python -m unittest discover -s tests -v`, kompatybilne z `pytest`) + headless GUI smoke test (`python app/main.py --sim --screenshot smoke.png`).
- **Wydajność referencyjna (CPU XNNPACK)**: MediaPipe FaceLandmarker 478-pkt działa w `~2.1 ms/klatkę` (640×480) i `~4.4 ms/klatkę` (1280×720).
- **Kamienie milowe**:
  - **Etap 1**: Rozbicie monolitu na pakiety (`config/`, `core/`, `tracking/`, `outputs/`, `ui/`), naprawa wyścigów kamery (`QMutex`), `mechanics.json` (19 stałych), limity krzywych `90°/60°/45°`, recenter na `raw_pose`, prawdziwa regresja + RMSE, persystencja JSON.
  - **Etap 2**: `MediaPipeLandmarkTracker` (Tasks API), `solve_head_pose_pnp`, śledzenie tęczówek + blink hold, kalibracja 5/9-pkt, podłączenie pozycji/pochylenia kamery i wyboru monitora.
  - **Etapy 2.5–2.10** (dostrajanie na realnej kamerze): oś Y oczu względem sztywnych kącików (`0.25 * eye_w`), fuzja blendshapes `eyeLook*`, 468-pkt macierz 3D (`decompose_facial_matrix`), 720p MJPG, 2-stanowy `GazeFixationFilter` + animacja 60 Hz, kalibracja 1:1 pełny ekran bez napisów u dołu, fizyczny model **VOR** (`eye_vor_linear`) z 6-sekundową auto-kalibracją `fit_vor_head_gains` i wygładzaniem `yaw`/`pitch` w nakładce.
  - **Etap 3**: `FreeTrackBroadcaster` (`FT_SharedMem`), globalne skróty Win32 (`RegisterHotKey`/`WM_HOTKEY`) z rebindingiem, zasobnik systemowy (`QSystemTrayIcon` z wyłączaniem podglądu `QImage`), profile `eco`/`balanced`/`gaming` + `Low Latency`, usunięcie autostartu Windows.
  - **Referencyjny commit Etapu 3**: `c3c6689` (+ niniejsza aktualizacja dokumentacji).

---

## 2. Mapa modułów i przepływ danych

| Ścieżka | Odpowiedzialność |
|---|---|
| `app/main.py` | Cienki entrypoint CLI (`--screenshot`, `--video`, `--sim`, `--tracker`, `--settings`). |
| `app/mechanics.json`, `app/MECHANICS.md` | 19 zdekompilowanych stałych i wzorów referencyjnych. |
| `app/config/mechanics_loader.py` | Typowany loader `MechanicsConfig` z fallbackiem przy braku pliku. |
| `app/config/settings_store.py` | Atomowy zapis/odczyt `AppSettings` (JSON, walidacja, `DEFAULT_HOTKEYS`, profile wydajności; **brak pola autostartu**). |
| `app/core/models.py` | `Pose6DoF`, `TrackingFrame`, `CalibrationProfile` (z `effective_head_comp_gain_x/y()`, clamp VOR `[0.0, 3.5]`). |
| `app/core/head_pose_math.py` | `decompose_facial_matrix()` (OpenGL 4×4 → 6DoF), `solve_head_pose_pnp()`, `apply_camera_mount_compensation()`, `compute_iris_gaze_features()`. |
| `app/core/calibration_math.py` | `get_calibration_targets(5\|9)`, `trim_saccade_samples()`, `reject_outliers_mad()`, `fit_gaze_calibration()` (`eye_vor_linear` + starsze modele), `fit_vor_head_gains()`, `apply_gaze_calibration()`, `compute_recenter_offsets()`. |
| `app/core/filters.py` | `OneEuroFilter` (adaptacyjne tłumienie steady-state + guard `dt <= 0`), `PoseFilterBank` (8 osi), 2-stanowy `GazeFixationFilter` (`create_gaze_screen_filter()`). |
| `app/core/curves.py` | `apply_curve()`, `apply_pose_curves()` (deadzone `2.0°`, wykładnik `1.4`, limity `90°/60°/45°`). |
| `app/tracking/base.py`, `model_manager.py` | Abstrakcja `BaseTracker` i zarządzanie `face_landmarker.task` (wyszukiwanie + opcjonalne atomowe pobieranie). |
| `app/tracking/landmark_tracker.py` | `MediaPipeLandmarkTracker` (Tasks API `FaceLandmarker`, 468-pkt macierz primary + `solvePnP` fallback, EMA cech oka + blink hold, lekkie `mesh_contours`). |
| `app/tracking/haar_tracker.py` | `HaarFaceTracker` (fallback CPU, jednokrotny `CLAHE`, histereza, bez mutacji klatki). |
| `app/tracking/camera_worker.py` | `CameraWorker(QThread)` — wyłączny właściciel `cv2.VideoCapture` (`QMutex`, kolejka komend), `create_tracker()`, profile `eco`/`balanced`/`gaming`, `low_latency_mode`, `set_preview_enabled()`. |
| `app/outputs/opentrack_udp.py` | `OpenTrackBroadcaster` (48 B `<6d` UDP, `lost_face_mode` `hold`/`center`). |
| `app/outputs/freetrack_shm.py` | `FreeTrackBroadcaster` (`FT_SharedMem`, 92 B `FTData` `<I2i6f6f8f` w buforze 128 B, radiany/mm, `DataID`). |
| `app/system/global_hotkeys.py` | `parse_hotkey_string()` + `GlobalHotkeyManager` (`RegisterHotKey`/`WM_HOTKEY`, tryb `enabled=False` dla headless/testów). |
| `app/ui/widgets.py` | `VideoPreviewWidget` (renderuje `mesh_contours`/tęczówki/wektor wzroku lub fallback Haar), `HeadOrientationGizmo` (3D sześcian). |
| `app/ui/gaze_overlay.py` | `GazeOverlayWindow` (click-through, wybór monitora, filtry `_yaw_filter`/`_pitch_filter`, `GazeFixationFilter`, interpolacja 60 Hz, blink freeze). |
| `app/ui/calibration_wizard.py` | `CalibrationWizard` + `GazeDotCanvas` (1:1 pełny ekran w Kroku 2, pauza przed 6s krokiem VOR, `QTimer` czyszczony w `_cleanup()`). |
| `app/ui/main_window.py` | `BeamEyeTrackerApp` (ciemny motyw Qt6 PL, zasobnik `QSystemTrayIcon`, rebinding skrótów, suwaki VOR `0..350%`, `Shift+F12`). |
| `tests/test_*.py` | 10 plików testowych: `filters`, `curves_mechanics`, `calibration`, `head_pose_math`, `haar_tracker`, `landmark_tracker`, `opentrack_udp`, `freetrack_shm`, `global_hotkeys`, `settings`. |

### Przepływ klatki w potoku

```text
Webcam / --video / --sim
  └─ CameraWorker (QThread, QMutex, 720p MJPG)
       ├─ MediaPipeLandmarkTracker (lub HaarFaceTracker) -> raw_pose (6DoF + eye_gaze + blend_gaze + mesh)
       ├─ apply_camera_mount_compensation(raw_pose, camera_position, camera_tilt_deg)
       ├─ recenter_offsets (z raw_pose, zero dryfu) -> apply_pose_curves (90°/60°/45°) -> PoseFilterBank -> filtered_pose
       └─ emit frame_ready(QImage | empty_in_tray, raw_pose, filtered_pose)
            ├─ OpenTrackBroadcaster (UDP 48 B <6d, hold/center)
            ├─ FreeTrackBroadcaster (FT_SharedMem 92 B, rad/mm, hold/center)
            ├─ GazeOverlayWindow (raw_pose -> smooth yaw/pitch -> apply_gaze_calibration(VOR) -> GazeFixationFilter -> 60 Hz anim)
            ├─ CalibrationWizard (wyłącznie raw_pose, pomija is_blinking)
            └─ VideoPreviewWidget + HeadOrientationGizmo (pomijane gdy okno schowane w trayu)
```

---

## 3. Krytyczne niezmienniki i „pułapki”, których NIE WOLNO zepsuć

1. **`mediapipe==1.3.0` na Python 3.13 (`HAS_SOLUTIONS=False`)**:
   - `mp.solutions` nie istnieje. Używać wyłącznie `mediapipe.tasks.python.vision.FaceLandmarker`.
   - Model **MUSI** być ładowany przez `BaseOptions(model_asset_buffer=Path(p).read_bytes())`, nigdy `model_asset_path` (natywny loader C++ MediaPipe zawodzi na ścieżkach ze spacjami na Windows).
2. **Ujednolicona konwencja osi**:
   - **6DoF głowy**: `+x` prawo (cm), `+y` góra (cm), `+z` od kamery (cm), `+yaw` obrót w prawo (deg), `+pitch` patrzenie w górę (deg), `+roll` pochylenie prawego ucha w dół (deg). Macierz OpenCV: `R = Rz(+roll) @ Ry(-yaw) @ Rx(-pitch)` (brak skoku `±180°` przy twarzy frontalnej).
   - **Wzrok / ekran (Y-down)**: `+gaze_x` prawo, `+gaze_y` dół; znormalizowany ekran `(sx, sy) ∈ [0.0, 1.0]` (`0` lewo/góra, `1` prawo/dół).
3. **Oś Y oczu i opadanie górnej powieki**:
   - W `_compute_single_eye_ratio()` pionowe `ry` **MUSI** być liczone względem sztywnego środka kącików oczu `(ch_x, ch_y)` i dzielone przez stabilne `0.25 * eye_w` (NIE przez `0.5 * eye_h`, bo opadająca powieka kasuje sygnał patrzenia w dół!). `ear = eye_h / eye_w` służy wyłącznie do detekcji mrugania (`EAR < 0.18` lub `eyeBlink* > 0.45`).
   - Blendshapes `eyeLook*` łączone są wagami `60/40` (X) i `35/65` (Y); przy `is_blinking=True` aktywny jest **blink hold** w trackerze i nakładce oraz pomijanie klatek w kalibracji.
4. **Model kalibracji `eye_vor_linear` — zakaz wolnych wag głowy i niecentrowanych parabol**:
   - Przy nieruchomej głowie podczas kalibracji wolne wagi na `yaw`/`pitch` lub niecentrowane `ey^2` powodowały wyrzucanie kropki na krawędź ekranu.
   - Regresja (z-score + niezależny LOOCV X/Y) dopasowywana jest **wyłącznie** na 4 cechach oka `[1, ex, ey, bx, by]` (podłogi `std`: `0.25`/`0.02`, 5× kara krzyżowa). Wkład głowy wynika ze sztywnej fizyki VOR: `sx += gain_x * (yaw - ref_yaw) / fov_x`, `sy -= gain_y * (pitch - ref_pitch) / fov_y`.
   - `fit_vor_head_gains()` **NIE MOŻE** robić MAD na surowych 6-krotkach (wyrzuca sekwencyjne kiwanie góra–dół / lewo–prawo!); stosuje 1-iteracyjny MAD na 1D rezyduach (`3.5 * sigma_mad`), próg `min_angle_std_deg = 1.5°` i bezpieczny domyślny limit `max_gain = 2.5`.
   - `GazeOverlayWindow` musi wygładzać `yaw`/`pitch` osobnymi filtrami 1-Euro przed `apply_gaze_calibration()`.
5. **`GazeFixationFilter` (płynność bez szarpania)**:
   - 3-klatkowa mediana + rozgrzewka cold-start (`_frame_count < 3`) + 2-stanowa blokada `LOCKED`/`UNLOCKED` ze spójnością kierunkową (`dot > 0.5`), `pursuit_confirm_frames = 4`, `saccade_confirm_frames = 2`, `lock_radius = 0.060` @ `smoothing=0.5`, `beta = 1.8` (NIE `12.0`!) + animacja 60 Hz w `GazeOverlayWindow`.
6. **Współbieżność i dostęp do kamer**:
   - Zero `cv2.VideoCapture` na wątku GUI. Cały dostęp w `CameraWorker` pod `QMutex`, na Windows `CAP_DSHOW` + fallback `CAP_MSMF`, `1280×720` MJPG + `CAP_PROP_BUFFERSIZE=1`, bez sztucznego `time.sleep` gdy fizyczna kamera blokuje w `cap.read()`.
7. **Kalibracja 1:1 i UX**:
   - W Kroku 2 `CalibrationWizard` ukrywa nagłówki i zeruje marginesy (`GazeDotCanvas` = 100% monitora), nie rysuje tekstu na dole ekranu (`h - 70`) i pokazuje osobną kartę pauzy przed 6s krokiem VOR. Zawsze używać instancyjnego `QTimer` zatrzymywanego w `_cleanup()`.
8. **Globalne skróty bez podwójnego wyzwalania**:
   - Lokalne `QShortcut` tworzyć wyłącznie dla akcji, których `GlobalHotkeyManager` nie zarejestrował globalnie; w `--screenshot` przekazywać `enabled=False`.
9. **Ustalone decyzje produktowe użytkownika**:
   - Stack: **Python** (nie Rust), priorytet **Gaming 6DoF**, otwarte lokalne modele (bez Steam), **BEZ autostartu z Windows** (brak `chk_boot` i brak zapisu do `winreg`).

---

## 4. Konfiguracja, ścieżki i testy

- **Plik ustawień użytkownika**: `%APPDATA%\BeamEyeTrackerClone\settings.json` (zapis atomowy przez plik tymczasowy + `os.replace`, nadpisywalny flagą `--settings`).
- **Parametry silnika**: `app/mechanics.json` (19 stałych ładowanych przez `load_mechanics()`).
- **Model binarny**: `app/models/face_landmarker.task` (wykluczony w `.gitignore`, automatycznie wyszukiwany / opcjonalnie pobierany przez `app/tracking/model_manager.py`).
- **Komendy weryfikacyjne**:
  ```bash
  python -m unittest discover -s tests -v
  python app/main.py --sim --screenshot smoke.png
  python app/main.py --tracker haar --sim --screenshot smoke_haar.png
  ```

---

## 5. Backlog — Etap 4 (następne zadania)

1. **Gaze-Assisted 6DoF (Extended View) — najwyższy priorytet gamingowy**:
   - Kontrolowane domieszanie wektora wzroku do `Yaw`/`Pitch` wysyłanych do OpenTrack UDP i FreeTrack 2.0 (z regulacją wagi oczy/głowa i strefą martwą).
   - Niezależne czułości, deadzone i przełączniki inwersji dla każdej z 6 osi (`X, Y, Z, Yaw, Pitch, Roll`) + gotowy preset dla *Euro Truck Simulator 2*.
2. **Rozszerzenia nakładki wzroku**:
   - Wybór koloru RGB (`QColorDialog` → `settings.overlay_color_rgb`).
   - Opcja ukrywania nakładki przed przechwytywaniem ekranu / OBS (`SetWindowDisplayAffinity` z `WDA_EXCLUDEFROMCAPTURE` na Windows).
3. **Produktywność i prywatność**:
   - `Mouse Gaze Warp` (`chk_warp` — skok kursora myszy w miejsce wzroku na skrót lub ruch touchpada).
   - `SmartBlur` (`chk_blur` — rozmycie/przyciemnienie ekranu gdy użytkownik odwraca wzrok).
4. **Dystrybucja i i18n**:
   - Działający przełącznik języka `PL/EN` (`cb_lang`).
   - Pakowanie do samodzielnego pliku `.exe` (`PyInstaller` / `Nuitka`) z dołączonym lub automatycznie pobieranym `face_landmarker.task`.

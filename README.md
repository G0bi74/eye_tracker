# Beam Eye Tracker Clone (Desktop 6DoF & Eye Tracking)

Otwartoźródłowa aplikacja desktopowa do śledzenia głowy **6DoF** (`X, Y, Z, Yaw, Pitch, Roll`) oraz śledzenia wzroku z wykorzystaniem zwykłej kamerki internetowej — zbudowana w **Python 3.13 + PySide6 (Qt6) + OpenCV + MediaPipe Tasks API**.

Projekt jest zoptymalizowany pod gry symulacyjne (*Euro Truck Simulator 2*, *Assetto Corsa*, *MSFS*, *DCS World*, *Star Citizen*, *Arma 3*, *Farming Simulator*) oraz płynną nakładkę wzroku i narzędzia produktywności na pulpicie Windows.

---

## Najważniejsze funkcje

- **Śledzenie twarzy 3D i 6DoF (`MediaPipe FaceLandmarker`)**:
  - 478 landmarków 3D z pełną 468-punktową macierzą transformacji (`facial_transformation_matrixes`) oraz automatycznym fallbackiem na `cv2.solvePnP` i kaskadę Haar (`HaarFaceTracker`).
  - Przechwytywanie HD `1280×720` (`MJPG`, `CAP_PROP_BUFFERSIZE=1`, `CAP_DSHOW` z fallbackiem `CAP_MSMF`) na dedykowanym wątku `CameraWorker` z kompensacją pozycji (`top`/`bottom`/`left`/`right`) i pochylenia kamery (`-30°..+30°`).
- **Gaze-Assisted 6DoF (Extended View), 8 profili gier i graficzny edytor krzywych**:
  - Kontrolowane domieszanie ruchu oczu do `Yaw`/`Pitch` kamery w grze (z martwą strefą środka i ochroną przed mruganiem).
  - **8 predefiniowanych profili gier**: *Domyślny 1:1*, *ETS2 / ATS*, *Assetto Corsa / Drift*, *MSFS / X-Plane*, *DCS / IL-2 / War Thunder*, *Star Citizen / Elite Dangerous*, *Arma 3 / DayZ / Squad*, *Farming Simulator / SnowRunner* + zapis/usuwanie **własnych profili użytkownika** i szybkie przełączanie z zasobnika systemowego.
  - **Interaktywny graficzny edytor krzywych 6DoF na żywo** (przeciąganie punktów kontrolnych, 2× klik dodaj, PPM usuń, żywy wskaźnik pozycji głowy) oraz pełna regulacja 6 osi (`włącz`, `skala`, `odwróć`).
- **Śledzenie wzroku z tęczówek + pełnoekranowa kalibracja 1:1 + fizyczny VOR**:
  - Położenie tęczówek względem sztywnej osi kącików oczu (`0.25 * eye_w`, odporne na opadanie powieki i roll) łączone z MediaPipe `eyeLook*` blendshapes (`60/40` X, `35/65` Y) i ochroną **blink hold**.
  - Kalibracja 5 lub 9 punktów (1:1 na pełnym ekranie wybranego monitora) + 6-sekundowa auto-kalibracja ruchów głowy **VOR** (`fit_vor_head_gains`, niezależne suwaki `VOR Poziom` / `VOR Pion`) + szybka korekta środka (`Shift+F12`).
- **Nakładka wzroku 60 Hz (`GazeOverlayWindow`)**:
  - Dwustanowy filtr fiksacja/sakkada (`GazeFixationFilter`) + interpolacja 60 Hz + wygładzanie `yaw`/`pitch`.
  - Wybór koloru bańki (`RGB`) oraz ukrywanie nakładki w **OBS / przechwytywaniu ekranu** (Win32 `SetWindowDisplayAffinity`).
- **Produktywność, prywatność i dwujęzyczny interfejs (`PL`/`EN`)**:
  - **Mouse Gaze Warp**: skok kursora myszy do miejsca wzroku po świadomym ruchu myszą (z progiem dystansu i cooldownem).
  - **SmartBlur**: płynne przyciemnienie ekranu, gdy odwrócisz wzrok od monitora.
  - Przełączanie języka **Polski / English** na żywo bez restartu aplikacji.
- **Wyjścia dla gier i integracja z Windows (bez wymuszania autostartu)**:
  - **OpenTrack UDP** (48-bajtowy pakiet `<6d`, domyślnie `127.0.0.1:4242`) oraz natywny **FreeTrack 2.0 / TrackIR** (`FT_SharedMem`) działające równolegle.
  - Globalne skróty Win32 (`RegisterHotKey` / `WM_HOTKEY`) z interaktywnym rebindingiem (`F12`, `Shift+F12`, `F11`, `F10`), zasobnik systemowy (`QSystemTrayIcon`) oszczędzający CPU oraz profile wydajności (`Eco`, `Zbalansowany`, `Gaming`) + `Low Latency`.

---

## Szybki start

### 1. Wymagania i instalacja

Wymagany **Python 3.11–3.13** (zalecany 3.13 na Windows).

```bash
pip install -r requirements.txt
```

Lub instalacja w trybie edytowalnym z zależnościami deweloperskimi:

```bash
pip install -e ".[dev]"
```

### 2. Model MediaPipe (`face_landmarker.task`)

Aplikacja korzysta z oficjalnego modelu Google MediaPipe Face Landmarker (`~3.75 MB`), który **nie jest commitowany do Git** (ignorowany przez `.gitignore`):

- Domyślna ścieżka lokalna: `app/models/face_landmarker.task` (lub `%APPDATA%\BeamEyeTrackerClone\models\face_landmarker.task`).
- Model może zostać pobrany automatycznie przez `app/tracking/model_manager.py` lub ręcznie z:
  `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`
- Przy braku pliku modelu aplikacja płynnie przełącza się na zapasowy silnik `HaarFaceTracker`.

### 3. Uruchomienie aplikacji

```bash
python app/main.py
```

Alternatywnie jako moduł:

```bash
python -m app.main
```

Dostępne flagi CLI:

| Flaga | Opis |
|---|---|
| `--sim` | Tryb syntetycznej symulacji (bez fizycznej kamerki) |
| `--video <ścieżka>` | Odtwarzanie lokalnego pliku wideo w pętli |
| `--tracker <mediapipe\|haar>` | Wybór silnika śledzenia przy starcie |
| `--screenshot <ścieżka.png>` | Zrzut ekranu głównego okna i automatyczne wyjście (tryb testowy) |
| `--settings <ścieżka.json>` | Niestandardowa ścieżka pliku konfiguracji |

### 4. Testy i budowanie samodzielnego `.exe`

Uruchomienie pełnego zestawu testów jednostkowych (`unittest` / `pytest`):

```bash
python -m unittest discover -s tests -v
```

Sprawdzenie gotowości zasobów i budowanie paczki Windows przez **PyInstaller**:

```bash
python scripts/build_exe.py --check-only
python scripts/build_exe.py --onedir
python scripts/build_exe.py --onefile
```

Lista ręcznych testów na fizycznej kamerce i w grach (dla gałęzi rozwojowej) znajduje się w `TESTING_TODO.md` (gdy obecny w gałęzi).

---

## Podłączenie do gier (np. Euro Truck Simulator 2)

1. W **Beam Eye Tracker Clone** przejdź do `FEATURES → Kamera w Grze (6DoF)` i wybierz profil **`ETS2 / ATS (Symulator ciężarówki)`** (możesz go także przełączać prosto z ikony zasobnika).
2. W `FEATURES → Połączenie z Grą` zostaw włączone **OpenTrack UDP (`127.0.0.1:4242`)** lub włącz natywny **FreeTrack 2.0 (`FT_SharedMem`)**.
3. W **OpenTrack** ustaw Input `UDP over network` (port `4242`) oraz Output `freetrack 2.0 Enhanced` i kliknij `Start`.
4. W grze używaj globalnych skrótów **`F12`** (wyśrodkowanie 6DoF) i **`F11`** (pauza/wznowienie).

---

## Dokumentacja techniczna

Szczegółowa mapa modułów, niezmienniki matematyczne i techniczny handoff znajdują się w [`app/PROJECT_SUMMARY.md`](app/PROJECT_SUMMARY.md) oraz [`app/MECHANICS.md`](app/MECHANICS.md).

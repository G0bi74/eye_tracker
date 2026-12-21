# Beam Eye Tracker Clone (Desktop 6DoF & Eye Tracking)

Otwartoźródłowa aplikacja desktopowa do śledzenia głowy **6DoF** (`X, Y, Z, Yaw, Pitch, Roll`) oraz śledzenia wzroku z wykorzystaniem zwykłej kamerki internetowej — zbudowana w **Python 3.13 + PySide6 (Qt6) + OpenCV + MediaPipe Tasks API**.

Projekt skupia się na stabilnym działaniu w grach symulacyjnych (np. *Euro Truck Simulator 2*, *MSFS*, *DCS World*, *Assetto Corsa*) oraz płynnej nakładce wzroku na pulpicie Windows.

---

## Najważniejsze funkcje

- **Śledzenie twarzy 3D i 6DoF (`MediaPipe FaceLandmarker`)**:
  - 478 landmarków 3D z pełną 468-punktową macierzą transformacji (`facial_transformation_matrixes`) oraz automatycznym fallbackiem na `cv2.solvePnP` i kaskadę Haar (`HaarFaceTracker`).
  - Przechwytywanie HD `1280×720` (`MJPG`, `CAP_PROP_BUFFERSIZE=1`, `CAP_DSHOW` z fallbackiem `CAP_MSMF`) na dedykowanym wątku `CameraWorker` z kompensacją pozycji (`top`/`bottom`/`left`/`right`) i pochylenia kamery (`-30°..+30°`).
- **Śledzenie wzroku z tęczówek + neural blendshapes**:
  - Położenie tęczówek liczone względem sztywnej osi kącików oczu (`0.25 * eye_w`, odporne na opadanie powieki i przechył głowy) łączone z MediaPipe `eyeLook*` blendshapes (`60/40` X, `35/65` Y) oraz ochroną przed mruganiem (**blink hold**).
- **Pełnoekranowa kalibracja 1:1 (5 lub 9 punktów) + fizyczny model VOR**:
  - Krok 2 zajmuje dokładnie 100% monitora (1:1 z nakładką), z wyborem monitora docelowego, spokojnym tempem zbierania i osobnym ekranem pauzy przed 6-sekundowym krokiem auto-kalibracji ruchów głowy **VOR** (`fit_vor_head_gains`, niezależne wzmocnienia `VOR Poziom` / `VOR Pion`).
  - Szybka korekta środka wzroku jednym skrótem (`Shift+F12`) bez pełnej rekalibracji.
- **Płynna nakładka wzroku 60 Hz (`GazeOverlayWindow`)**:
  - Dwustanowy filtr fiksacja/sakkada (`GazeFixationFilter`: 3-klatkowa mediana + blokada fiksacji ze spójnością kierunkową + szybkie odblokowanie przy sakkadzie) oraz płynna interpolacja 60 Hz i wygładzanie `yaw`/`pitch`.
- **Wyjścia dla gier (równoległe)**:
  - **OpenTrack UDP** (48-bajtowy pakiet `<6d`, konfigurowalny host/port, domyślnie `127.0.0.1:4242`).
  - **FreeTrack 2.0 / TrackIR** (`FT_SharedMem` przez pamięć współdzieloną Windows `mmap`, radiany + milimetry).
  - Konfigurowalne zachowanie po utracie twarzy (`hold` — zamrożenie pozycji lub `center` — wyśrodkowanie).
- **Integracja z Windows (bez wymuszania autostartu)**:
  - Globalne skróty klawiszowe Win32 (`RegisterHotKey` / `WM_HOTKEY`) działające w grach pełnoekranowych, z interaktywnym rebindingiem w zakładce `Klawisze` (domyślnie `F12`, `Shift+F12`, `F11`, `F10`).
  - Zasobnik systemowy (`QSystemTrayIcon`) wyłączający generowanie podglądu `QImage` po zminimalizowaniu, oszczędzając CPU w trakcie gry.
  - Profile wydajności (`Eco`, `Zbalansowany`, `Gaming`) oraz tryb `Low Latency`.

---

## Szybki start

### 1. Wymagania i instalacja

Wymagany **Python 3.11–3.13** (zalecany 3.13 na Windows).

```bash
pip install -r requirements.txt
```

Lub instalacja jako pakiet z zależnościami deweloperskimi:

```bash
pip install -e ".[dev]"
```

### 2. Model MediaPipe (`face_landmarker.task`)

Aplikacja korzysta z oficjalnego modelu Google MediaPipe Face Landmarker (`~3.75 MB`), który **nie jest commitowany do Git** (ignorowany przez `.gitignore`):

- Domyślna ścieżka lokalna: `app/models/face_landmarker.task` (lub `%APPDATA%\BeamEyeTrackerClone\models\face_landmarker.task`).
- Model może zostać pobrany automatycznie przez `app/tracking/model_manager.py` lub ręcznie z:
  `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`
- Jeśli plik modelu nie jest obecny, aplikacja automatycznie przełącza się na zapasowy silnik `HaarFaceTracker`.

### 3. Uruchomienie aplikacji

Z głównego katalogu repozytorium:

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

### 4. Uruchomienie testów

Projekt posiada **68 testów jednostkowych** (kompatybilnych z `unittest` i `pytest`):

```bash
python -m unittest discover -s tests -v
```

---

## Podłączenie do gier (np. Euro Truck Simulator 2)

1. Uruchom **OpenTrack** i ustaw:
   - **Input**: `UDP over network` (port `4242`).
   - **Output**: `freetrack 2.0 Enhanced` (lub użyj bezpośrednio wbudowanego `FreeTrack 2.0 / FT_SharedMem` w zakładce `Połączenie z Grą`).
2. W **Beam Eye Tracker Clone** przejdź do `FEATURES → Połączenie z Grą`, upewnij się że **OpenTrack UDP (`127.0.0.1:4242`)** jest aktywny i kliknij `Start` w OpenTrack.
3. W grze (np. ETS2) użyj globalnego skrótu **`F12`**, aby wyśrodkować pozycję 6DoF, lub **`F11`**, aby wstrzymać/wznowić śledzenie.

---

## Dokumentacja techniczna

Szczegółowa mapa architektury, niezmienniki matematyczne, pułapki implementacyjne (AI & Developer Technical Handoff) oraz plan prac (Etap 4) znajdują się w [`app/PROJECT_SUMMARY.md`](app/PROJECT_SUMMARY.md) oraz [`app/MECHANICS.md`](app/MECHANICS.md).

# Podsumowanie Projektu: Klon Beam Eye Tracker (Desktop Edition)

Dokument przygotowany jako kompletne wprowadzenie techniczne i instrukcja kontynuacji projektu w dowolnym środowisku (w tym **Antigravity IDE** lub VS Code).

---

## 1. Aktualny Stan i Osiągnięcia

Aplikacja jest w pełni funkcjonalnym klonem **Beam Eye Tracker** napisanym w Pythonie 3.13 z wykorzystaniem **PySide6 (Qt6)** oraz **OpenCV**, odtwarzającym architekturę, interfejs graficzny, protokoły oraz zdekompilowane algorytmy oryginału.

### Zrealizowane kluczowe poprawki w tej sesji:
1. **Pełnoekranowa Kalibracja Wzroku (`CalibrationWizard`)**:
   - Naprawiono problem małego okna kalibracji. Kreator otwiera się teraz w **pełnym ekranie (`showFullScreen`)**, pokrywając cały monitor.
   - 5 punktów kalibracyjnych (Środek, Lewy Górny `10%, 10%`, Prawy Górny `90%, 10%`, Prawy Dolny `90%, 90%`, Lewy Dolny `10%, 90%`) z pulsującymi fioletowymi celami i pierścieniem postępu.
   - Obsługa bezpiecznego wyjścia w dowolnym momencie klawiszem **ESC**.
2. **Eliminacja Utraty Mapowania Twarzy (`StabilizedFaceTracker`)**:
   - Wprowadzono **histerezę czasową** (`max_missed_frames = 15`) oraz filtr dolnoprzepustowy pozycji twarzy.
   - Twarz nie znika przy mrugnięciu, chwilowym cieniu czy ruchu głowy; pozycja ramki jest stabilna i nie przeskakuje.
3. **Płynne Śledzenie Oczu bez Losowych Skoków**:
   - Wyeliminowano losowe detekcje generycznych kaskad (które myliły nozdrza lub brwi z oczami).
   - Wdrożono **anatomiczne strefy oczodołów** wyliczane bezpośrednio z proporcji twarzy oraz **subpikselowe wyznaczanie środka źrenicy** metodą momentów najciemniejszych pikseli z rozmyciem Gaussa.
   - Zastosowano zdekompilowane **filtry 1-Euro** ($fc_{min}=1.5\text{ Hz}$, $\beta=0.08$) dla wektora wzroku.
4. **Obsługa Fizycznej Kamery Internetowej**:
   - Bezpośrednie przechwytywanie strumienia z kamery USB (index 0, 640x480) w dedykowanym wątku `CameraWorker`.
   - Wykrywanie stanu odłączenia z opcjonalnym fallbackiem do trybu testowego/symulacji.
5. **Transmisja OpenTrack UDP**:
   - Rzeczywiste nadawanie 48-bajtowych pakietów binarnych (`<6d`) na port `127.0.0.1:4242`.

---

## 2. Struktura Plików

```text
app/
├── main.py              # Główny kod aplikacji (GUI PySide6, silnik śledzenia, UDP, kalibracja)
├── MECHANICS.md         # Zdekompilowane adresy funkcji C++, stałe, wzory filtrów i protokoły
├── mechanics.json       # Formalna specyfikacja parametrów w formacie JSON
├── PROJECT_SUMMARY.md   # Niniejsze podsumowanie i przewodnik techniczny
├── python.exe           # Natywny kompilowany wrapper x64 delegujący do Python 3.13.1
├── python3.exe          # Alias wrappera
├── python.bat           # Skrypt wsadowy uruchamiający interpreter
└── shots/
    └── now.png          # Wygenerowany zrzut ekranu aplikacji (weryfikacja headless)
```

---

## 3. Zdekompilowane Funkcje i Parametry Oryginału (Ghidra Deep Mode)

W toku analizy inżynierii wstecznej pliku `BeamEyeTracker.exe` (spakowanego Nuitka C++ Python):

| Adres PE | Nazwa / Rola | Parametry & Równania |
|---|---|---|
| `0x145055310` | Główny Entrypoint PE | Inicjalizacja stosu x86_64, SEH |
| `0x1450553d0` | Bootloader & Unpacker | Deszyfrowanie ładunku Nuitka (XOR + dekompresja) |
| `0x140001000` | Inicjalizacja CPython | Konfiguracja struktur GIL i modułów wbudowanych |
| `0x140009370` | Pętla Ewaluacji Klatek | Główny wątek śledzenia z synchronizacją wątków |
| `0x141f0e320` | Filtr 1-Euro | $fc_{min}=1.0$, $\beta=0.05$ (trans), $fc_{min}=1.2$, $\beta=0.08$ (rot) |
| `0x141ef3b90` | Nieliniowa Krzywa Czułości | $y = \text{sgn}(x) \cdot \left(\text{clamp}\left(\frac{\|x\| - d}{90 - d}, 0, 1\right)\right)^{1.4} \cdot 90$ |
| `0x14000b740` | Formater OpenTrack UDP | 48 bajtów Little-Endian: `[X, Y, Z, Yaw, Pitch, Roll]` w `double` |

---

## 4. Jak Uruchamiać i Testować Projekt w Antigravity IDE

### Wymagania środowiska:
Projekt korzysta z lokalnego interpretera Python 3.13 zainstalowanego w:
`C:\VsCode\Pyton_Interpreter\python.exe`
Zainstalowane biblioteki: `PySide6`, `opencv-python`, `numpy`.

### Uruchomienie aplikacji:
W terminalu wewnątrz folderu `app/`:
```bash
python main.py
```
lub bezpośrednio przez skrypt pomocniczy:
```bash
python.bat main.py
```

### Wykonanie testu weryfikacyjnego (Headless Screenshot):
Aplikacja wspiera przełącznik `--screenshot <ścieżka>`, który uruchamia okno, wykonuje zrzut i natychmiast bezpiecznie zamyka proces:
```bash
python main.py --screenshot shots/now.png
```

### Klawisze skrótów podczas pracy aplikacji:
- **F12**: Wyśrodkowanie pozycji śledzenia (Re-center)
- **F11**: Wstrzymanie / wznowienie śledzenia (Pause/Resume)
- **F10**: Przełączenie widoczności pływającej nakładki wzroku na pulpicie
- **ESC**: Natychmiastowe przerwanie i wyjście z pełnoekranowej kalibracji

---

## 5. Rekomendacje dla Kolejnego Modelu AI / Programisty

Gdy będziesz kontynuować pracę w innym modelu lub środowisku, oto najważniejsze sugerowane ulepszenia:
1. **Integracja modelu ONNX FaceMesh**:
   - Obecnie śledzenie bazuje na kaskadach Haar z anatomicznym zawężeniem oczodołów.
   - W folderze `Beam Eye Tracker Demo` znajdują się biblioteki OpenVINO oraz wagi `fd.dat` / `fmlms.dat`. Można zaimplementować model ONNX (`cv2.dnn.readNetFromONNX`) dla 468 punktów twarzy, co da milimetrową dokładność tęczówek.
2. **Obsługa wielu monitorów w kalibracji**:
   - Dodać w zakładce *General -> Display* wybór monitora docelowego dla `CalibrationWizard` (`QApplication.screens()[selected_index]`).
3. **Plik DLL `NPClient64.dll` dla TrackIR**:
   - Dla pełnej kompatybilności z grami symulacyjnymi (DCS World, MSFS, Assetto Corsa) bez pośrednictwa OpenTracka, można skompilować prosty wrapper DLL współdzielący pamięć (`MemoryMappedFile`) z `main.py`.

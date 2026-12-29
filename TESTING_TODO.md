# Lista zmian do przetestowania na żywo (branch `NotTested`)

Ten branch zawiera funkcje z **Etapu 4**, które przeszły wszystkie testy jednostkowe (`unittest`) i testy dymne GUI (`--sim --screenshot`), ale **nie były jeszcze testowane na fizycznej kamerce / w grze**.

Gałąź `main` pozostała na w pełni przetestowanym stanie po Etapie 3 (`b7e76d5`).

---

## Etap 4A — Gaming Extended View, 6 osi, presety ETS2/Lot, RGB i OBS Hide (`c526ffe`)

### 1. Preset ETS2 i Gaze-Assisted 6DoF (Extended View)
- [ ] Uruchom aplikację (`python app/main.py`) oraz **OpenTrack** (`UDP 4242` → `freetrack 2.0 Enhanced`) i wejdź do kabiny w **Euro Truck Simulator 2**.
- [ ] W zakładce **`FEATURES → Kamera w Grze (6DoF)`** kliknij **`Preset: ETS2 / Jazda`** i sprawdź, czy kontrolki ustawiają się automatycznie (`Roll` wyłączony, `Yaw 1.35×`, `Pitch 0.85×`, Extended View `45%`, `Hold`).
- [ ] Podczas jazdy na wprost (wzrok na środku drogi): kamera **nie powinna drgać** (sprawdź martwą strefę środka `14%`).
- [ ] Zerknięcie oczami na lewe/prawe lusterko lub nawigację (bez dużego ruchu głową): kamera w kabinie powinna płynnie odchylać się w stronę wzroku.
- [ ] Sprawdź mruganie podczas gry — nie powinno powodować szarpnięcia kamery.
- [ ] Przetestuj wyłączanie osi (`Włącz`), skalę (`0.00–3.00×`) oraz **`Odwróć (Invert)`** dla wybranych osi (`Yaw`, `Pitch`, `Roll`, `X`, `Y`, `Z`) i sprawdź, że zapisują się po restarcie aplikacji.

### 2. Kolor RGB nakładki i ukrywanie w OBS
- [ ] W **`FEATURES → Nakładka Wzroku`** kliknij wybór koloru RGB — sprawdź, że kolor bańki zmienia się na żywo i utrzymuje po restarcie.
- [ ] Włącz **`Ukryj nakładkę w OBS / przechwytywaniu ekranu (Windows)`**, otwórz OBS (lub udostępnianie ekranu Discord / Win+Shift+S) i potwierdź, że widzisz bańkę na swoim monitorze, ale **nie widać jej na przechwyconym obrazie**.
- [ ] Odznacz checkbox i potwierdź, że bańka wraca na przechwytywany obraz.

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

---

## Etap 4B — Mouse Gaze Warp, SmartBlur, język PL/EN i budowanie `.exe`

### 3. Mouse Gaze Warp (`FEATURES → Produktywność i Prywatność`)
- [ ] Zaznacz **`Mouse Gaze Warp`** (upewnij się, że masz zapisaną kalibrację wzroku).
- [ ] Nie dotykaj myszy — potwierdź, że kursor **sam nie ucieka** podczas rozglądania się po ekranie.
- [ ] Spojrzyj w przeciwny róg ekranu (> 180 px od kursora) i lekko porusz myszką — kursor powinien przeskoczyć w miejsce wzroku.
- [ ] Przy drobnych ruchach blisko kursora (< `Min. dystans skoku`) kursor powinien poruszać się normalnie bez przeszkadzania w klikaniu.
- [ ] Sprawdź działanie suwaków **`Min. dystans skoku`** (`40–600 px`) i **`Cooldown`** (`0.1–3.0 s`) oraz natychmiastowe wyłączenie po odznaczeniu checkboxa lub pauzie (`F11`).

### 4. SmartBlur — Ochrona prywatności (`FEATURES → Produktywność i Prywatność`)
- [ ] Zaznacz **`SmartBlur — Ochrona prywatności`** i patrz w ekran — ekran powinien pozostać w pełni przejrzysty.
- [ ] Odwróć głowę w bok (> `32°`) lub odejdź od biurka na > `1.2 s` — po opóźnieniu ekran powinien płynnie przyciemnić się z napisem `SmartBlur — Ochrona prywatności`.
- [ ] Spójrz z powrotem w monitor — zasłona powinna natychmiast i płynnie zniknąć.
- [ ] Potwierdź, że zasłona przepuszcza kliknięcia, natychmiast znika przy odznaczeniu checkboxa, pauzie (`F11`) lub zamknięciu aplikacji, a suwaki (`Opóźnienie`, `Przyciemnienie`, `Kąt odwrócenia`) działają na żywo.

### 5. Przełącznik języka PL / EN (`GENERAL → Ogólne`)
- [ ] Zmień język w **`GENERAL → Ogólne`** z `Polski (PL)` na `English (EN)` i z powrotem — sprawdź, że zakładki, przyciski, nagłówki grup, menu zasobnika i baner SmartBlur przełączają się na żywo bez restartu oraz że wybór zapisuje się po ponownym uruchomieniu.

### 6. Budowanie samodzielnego `.exe` (opcjonalnie)
- [ ] Jeśli chcesz przetestować paczkę `.exe`: zainstaluj `pip install pyinstaller` i uruchom `python scripts/build_exe.py --onedir` (lub `--onefile`), a następnie sprawdź uruchomienie z `dist/BeamEyeTrackerClone/`.

---

## Etap 4C — System 8 profili gier, własne profile i przełączanie z zasobnika

### 7. Predefiniowane profile gier (`FEATURES → Kamera w Grze (6DoF)`)
- [ ] Przeklikaj listę **8 predefiniowanych profili** (`Domyślny 1:1`, `ETS2 / ATS`, `Assetto Corsa / Drift`, `MSFS / X-Plane`, `DCS / IL-2 / War Thunder`, `Star Citizen / Elite`, `Arma 3 / DayZ`, `Farming Sim / SnowRunner`) i sprawdź, że opis pod listą aktualizuje się od razu (również po zmianie języka na `EN`).
- [ ] Wybierz **`Assetto Corsa / Drift`** → kliknij **`Zastosuj profil`** i sprawdź w grze wyścigowej/driftingowej (lub w OpenTrack): `Roll` wyłączony, niski lag (`Tryb Niskich Opóźnień` włączony, `smoothing 25%`), szybki `Yaw 1.45×`, minimalny `Pitch 0.45×` i `X/Y/Z 0.25×`.
- [ ] Przetestuj dowolny drugi profil (np. **`DCS / IL-2 / War Thunder`** pod szybkie „check six” lub **`Arma 3 / DayZ`** z wyłączonym `X/Y/Z` i `Roll`) i potwierdź, że zmiana profilu **nie nadpisuje** Twojej kalibracji wzroku, kamery ani portu UDP.

### 8. Własne profile użytkownika i podmenu w zasobniku systemowym
- [ ] Zmodyfikuj kilka suwaków 6DoF, kliknij **`Zapisz jako własny...`**, wpisz nazwę (np. `Mój Drift AC`) i sprawdź, że pojawia się na liście jako `[Własny] Mój Drift AC` oraz utrzymuje się po restarcie aplikacji.
- [ ] Zminimalizuj aplikację do zasobnika systemowego, kliknij PPM ikonę w trayu → **`Profil gry`** i przełącz profil bez otwierania głównego okna — potwierdź, że ustawienia i zaznaczenie w menu aktualizują się na żywo.
- [ ] Wybierz swój profil własny i przetestuj **`Usuń własny`** (przycisk powinien być nieaktywny dla profili wbudowanych).

---

## Etap 4D — Graficzny edytor krzywych odpowiedzi 6DoF i aktualizacja dokumentacji

### 9. Interaktywny edytor krzywych (`FEATURES → Kamera w Grze (6DoF)`)
- [ ] Przełącz wybór osi w **`Edytor Krzywych Odpowiedzi (6DoF)`** (`Yaw`, `Pitch`, `Roll`, `X`, `Y`, `Z`) i sprawdź, że podczas poruszania głową na wykresie płynnie przesuwa się **żywy punkt** `(Wejście → Wyjście)`.
- [ ] Złap **LPM** dowolny punkt na krzywej `Yaw` i przeciągnij go (np. płaska martwa strefa `0–3°`, potem stromy wzrost do `90°` przy `25°` obrotu głowy) — badge powinien przełączyć się na **`Własna (N pkt)`**, a ruch w OpenTrack powinien natychmiast stosować nową krzywą.
- [ ] **Podwójny klik LPM** na wykresie dodaje nowy punkt kontrolny (do 8 pkt), a **PPM na punkcie** go usuwa.
- [ ] Zapisz ustawienia jako własny profil gry, przełącz na inny profil i wróć — sprawdź, że niestandardowe punkty krzywej odtwarzają się poprawnie po przełączeniu i po restarcie aplikacji.
- [ ] Kliknij **`Resetuj krzywą`** — krzywa powinna wrócić do trybu **`Parametryczna`**.




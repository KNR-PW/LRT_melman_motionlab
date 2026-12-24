# LRT_melman_motionlab

Generowanie ruchu humanoida Melman z nagrania jednej osoby i odtwarzanie go w MuJoCo.

## Instalacja

Sklonuj oba repozytoria obok siebie.

```bash
git clone https://github.com/KNR-PW/LRT_melman_motionlab.git
git clone https://github.com/KNR-PW/LRT_ros2_humanoid_virtual_twin.git
```

Zainstaluj zależności przez [uv](https://docs.astral.sh/uv/).

```bash
cd LRT_melman_motionlab
uv sync
```

## Użycie

Wygeneruj model robota (xacro → URDF → MJCF). Wynik trafi do `assets/melman/`.

```bash
uv run python src/melman/robot/build_mj_model.py
```

Otwórz podgląd w MuJoCo.

```bash
uv run python src/melman/sim/view.py
```

Testowane z `LRT_ros2_humanoid_virtual_twin` na commicie `9402cd0`.

## Od MP4 do trajektorii

Uruchamiaj polecenia z katalogu projektu. Do retargetingu potrzebujesz
`assets/melman/melman_raw.xml`. Wybierz jeden z dwóch sposobów uzyskania pozy.

### Mam już plik ExMR

Podaj oryginalny film i odpowiadający mu [wynik ExMR](https://github.com/twehrbein/ExMR/blob/main/docs/OUTPUTS.md).
Możesz użyć pliku pobranego z demonstracji online. Ten wariant działa bez lokalnej
instalacji ExMR i bez GPU. Potrzebne tablice to `joints_global`, `joint_names`,
`foot_contact` oraz `fps`. Osobny eksport jest zbędny.

```powershell
uv run melman data/examples/boxing.mp4 --exmr-path "$HOME/Downloads/boxing_results.npz" --visualize
```

### Chcę uruchomić ExMR lokalnie

Zainstaluj [ExMR](https://github.com/twehrbein/ExMR) w osobnym środowisku
według [instrukcji autorów](https://github.com/twehrbein/ExMR/blob/main/docs/INSTALL.md).
Autorzy testowali instalację pod Linuksem z GPU NVIDIA. Pobranie wag wymaga
m.in. dostępu do SAM 3D Body i rejestracji SMPL-X. Samo `uv sync` instaluje
wyłącznie zależności Melmana.

```bash
git clone --recursive https://github.com/twehrbein/ExMR.git external/ExMR
# Po instalacji ExMR i pobraniu wag ustaw ścieżkę do jego interpretera.
export EXMR_ROOT="$PWD/external/ExMR"
export EXMR_PYTHON="/sciezka/do/envs/exmr/bin/python"
uv run melman data/examples/boxing.mp4 --visualize
```

Uruchamiaj oba środowiska w tym samym systemie. Zamiast zmiennych możesz
podać `--exmr-root` i `--exmr-python`. Domyślnie program szuka `tools/demo.py`
w `external/ExMR` i interpretera w tamtejszym `.venv`. Opcję `--static-camera`
włącz przy nieruchomej kamerze. Opcja `--snap-to-ground` koryguje wysokość
w krótkich oknach czasu, co może zniekształcić dłuższe skoki. Obie dotyczą
tylko inferencji. Z katalogu tymczasowego ExMR zachowujemy jedynie `results.npz`.

### Wyniki i kolejne uruchomienia

1. Ekstrakcja lub import zapisuje `data/poses/boxing/results.npz` i `source.json`.
   Przy kolejnym uruchomieniu program weryfikuje sumy SHA-256 filmu i wyniku.
   Do ponownego użycia wystarczy ścieżka do filmu. Aby zastąpić wynik, dodaj
   `--force` z nowym `--exmr-path` albo użyj `--force` samodzielnie do nowej inferencji.
2. Solver wyznacza konfigurację robota dla każdej klatki i zapisuje
   `data/trajectories/pipeline/initial/boxing.npz`.
3. Optymalizacja całej trajektorii z kosztami dynamiki i korektą kontaktów
   zapisuje `data/trajectories/pipeline/boxing.npz`. Osiągnięcie limitu iteracji
   pozwala zapisać ostatni zaakceptowany wynik bez potwierdzenia zbieżności.
4. `--visualize` wyświetla film, ruch robota i analizę stabilności. Esc kończy odtwarzanie.

Jeśli liczba klatek lub FPS się różnią, program przerwie pracę. Tylko gdy
krótszy NPZ odpowiada początkowi filmu od klatki 0, można podać `--allow-partial`
przy każdym użyciu. Ta opcja nie dopasowuje przesunięcia w czasie ani FPS.

Do porównań wybieraj nowy `--output-dir`. Flaga `--overwrite-trajectory`
pozwala zastąpić wyniki retargetingu w tym samym katalogu. Zobacz `uv run melman --help`
po parametry iteracji. Poniższe polecenia wykorzystują już zapisaną pozę lub trajektorię.

```powershell
uv run python -m melman.pose.extract_pose data/examples/boxing.mp4 --visualize
uv run python -m melman.retargeting.retarget_sequence data/poses/boxing/results.npz --show-tpose
uv run melman data/examples/boxing.mp4 --output-dir data/trajectories/run2 --visualize
uv run python -m melman.visualization.trajectory_viewer data/examples/boxing.mp4 --trajectory data/trajectories/pipeline/boxing.npz
```

Sam podgląd szkieletu przez `melman.pose.extract_pose` obsługuje również import
z `--exmr-path` oraz inferencję. Nie wymaga MJCF. Podgląd trajektorii ustawia
pozę w każdej klatce. W symulacji z podłożem regulator PD wyznacza momenty
napędów, a MuJoCo oblicza ruch robota ze swobodną bazą.

## Samokolizje w trajektorii referencyjnej

Retargeting i globalna optymalizacja używają geometrii kolizyjnych Melmana.
Parametr `--collision-margin` określa docelowy odstęp w metrach, domyślnie
0,004 m. Koszt dla każdej pary brył jest równy
`collision_scale * max(0, collision_margin - distance) ** 2`.
Ujemna odległość oznacza penetrację. Lokalny solver ze stałym krokiem
używa wagi 100, a globalny L-BFGS-B domyślnie 30000. Przy bezpośrednim
tworzeniu `RetargetingCost` należy podać dodatnie `collision_scale`.

Przeliczenie istniejącej trajektorii z użyciem zapisanych danych ExMR
można wykonać z katalogu głównego projektu.

```powershell
$motion = "boxing2"
uv run python -m melman.retargeting.optimize_trajectory "data/trajectories/dynamic/best/$motion.npz" --exmr-path "data/poses/$motion/results.npz" --output-dir data/trajectories/collision_preview --dynamic --dynamic-scale 8 --load-scale 2 --flight-scale 0.1 --pelvis-acceleration-scale 0.02 --max-iterations 30
```

Wyniki lokalnego solvera oraz pliki kolejnych rund to dane pośrednie.
Przy aktywnym koszcie optymalizator przed zapisem końcowym sprawdza każdą
prawidłową klatkę i interpolację PCHIP co 1 ms na osobnym modelu bez podłoża.
Próba z wykrytą penetracją kończy się błędem. W takim przypadku można zwiększyć
liczbę iteracji lub zmienić punkt startowy. Wybór rundy dopasowania kontaktów
preferuje trajektorie bez samokolizji. Opcja `--collision-scale 0` wyłącza
koszt i kontrolę eksportu dla danego etapu.

Zapisany raport zawiera m.in. `collision_frames`, `collision_samples`,
`collision_samples_checked` i `max_self_penetration_mm`. Margines 4 mm
jest miękkim celem. Próbkowanie nie gwarantuje ciągłej separacji. Osobno
sprawdź ruch z regulatorem PD, przejście z pozycji stojącej i warianty,
w których wybrane stawy pozostają nieruchome.

## Kalibracja i symulacja ruchu

Po wygenerowaniu modelu możesz uruchomić próbę stania. Do śledzenia ruchu
podaj trajektorię robota z retargetingu. Wybierz `elbows`, `arms` lub `full`.
Symulacja korzysta z [modelu moment–prędkość](docs/actuator_model.md).
Plik `melman.urdf` z limitami prędkości musi leżeć obok `melman_raw.xml`.

```powershell
uv run python -m melman.sim.standing --duration 10 --visualize
uv run python -m melman.sim.motion_tracking data/trajectories/collision/boxing.npz --joints arms --output-dir data/tracking/preview --visualize
```

Żeby powtórzyć [kalibrację modelu w MuJoCo](docs/simulation_calibration.md),
przygotuj pliki `standing.npz`, `boxing.npz`, `boxing2.npz`, `dance.npz`
i `jumping_jacks.npz` w jednym katalogu. Polecenie wymaga zarówno
`assets/melman/melman_raw.xml`, jak i `assets/melman/melman.urdf`.

```powershell
uv run python -m melman.sim.calibrate_simulation --trajectory-dir data/trajectories/dynamic/best --workers 4 --output-dir data/calibration/actuator_model
```

Kalibracja uwzględnia teraz ograniczenie momentu zależne od prędkości.
Użyj `--output-dir` do porównania kolejnych
uruchomień bez zastępowania poprzednich raportów. Skrypt nie zmienia domyślnych
parametrów w kodzie.

## Automatyczny dobór tempa ruchu

Domyślnie symulacja zachowuje tempo nagrania. Opcja `--auto-retime` oblicza
jeden współczynnik tempa dla całej trajektorii. Dla każdego aktywnego stawu
program wyznacza maksymalną wartość bezwzględną pochodnej PCHIP na końcach
przedziałów i w ich wnętrzu. Następnie wybiera najszybsze tempo do 1×,
przy którym żaden z tych stawów nie przekroczy zadanej części prędkości z URDF.
Opcja `--velocity-scale` ustala tę część, domyślnie 0,8. Alternatywnie
`--playback-rate` ustawia bezpośrednio tempo w zakresie (0, 1].

```powershell
$motion = "data/trajectories/collision/jumping_jacks.npz"
uv run python -m melman.sim.motion_tracking $motion --joints arms --auto-retime --velocity-scale 0.8 --output-dir data/tracking/preview/auto --visualize
uv run python -m melman.sim.motion_tracking $motion --joints arms --playback-rate 0.5 --output-dir data/tracking/preview/manual --visualize
```

W Pythonie `run_motion_tracking(..., playback_rate=None, velocity_scale=0.8)`
włącza dobór automatyczny. Stabilizacja, przejście do pierwszej pozycji i krok
fizyki pozostają bez zmian. Tempo wpływa na czas próbkowania i na prędkość
zadaną regulatorowi PD. W logach NPZ `duration` i `motion_time` odnoszą się do
oryginalnego nagrania. `playback_duration` to czas po skalowaniu przed doliczeniem
rozruchu i hamowania. `peak_reference_velocities` zawiera maksymalne prędkości
oryginalnej trajektorii w rad/s, przed maskowaniem i zmianą tempa.

Ograniczenie dotyczy prędkości zadanej w fazie śledzenia. Prędkość rzeczywista,
równowaga, kolizje i zgodność czasu lotu z dynamiką wymagają osobnej weryfikacji.
Zmiana tempa nie modyfikuje źródłowej trajektorii NPZ.

## Start z referencji w MuJoCo

Domyślny tryb `standing` zachowuje stabilizację i przejście do pierwszej pozycji.
Tryb `reference` wymaga `--joints full` i danych `base_position` oraz `base_quat`
w pliku NPZ. Symulacja zaczyna się od razu z prędkością ruchu, bez ramp.
Wybierz czas w sekundach oryginalnego nagrania lub numer klatki liczony od zera.
Bez obu opcji start następuje w chwili 0. Ostatnia klatka nadaje się do resetu
w Pythonie, ale do śledzenia potrzebny jest jeszcze fragment po wybranej klatce.

```powershell
$dir = "data/trajectories/collision"
uv run python -m melman.sim.motion_tracking "$dir/boxing2.npz" --joints full --initialization reference --start-time 9.072 --auto-retime --velocity-scale 0.9 --visualize --output-dir data/tracking/preview
uv run python -m melman.sim.motion_tracking "$dir/jumping_jacks.npz" --joints full --initialization reference --start-frame 120 --auto-retime --velocity-scale 0.9 --visualize --output-dir data/tracking/preview
```

`ReferenceMotion.sample_base(t)` zwraca pozycję w świecie, kwaternion w kolejności
wxyz, prędkość liniową w świecie i lokalną prędkość kątową. Metoda
`Simulation.reset_from_motion(motion, time=t, playback_rate=rate)` ustawia
pozycje i skaluje wszystkie prędkości przez `rate`. Zegar symulacji wraca do zera.
Metoda zwraca podniesienie bazy w metrach, potrzebne do usunięcia penetracji
podeszwy. Przy starcie w locie wysokość zostaje zachowana. Inne penetracje
głębsze niż 1e-8 m powodują błąd inicjalizacji.

W logach `start_time` i `final_motion_time` są czasami źródłowymi.
`completion_percent` odnosi się do odcinka od `start_time` do końca.
`survival_time` mierzy czas symulacji do końca próby lub upadku,
`tracking_time` pomija przygotowanie, a `height_correction` zapisuje podniesienie
podczas resetu z referencji. Dla startu ze stania to pole wynosi 0.
Zobacz [walidację 1583 klatek i porównanie 55 prób](docs/motion_initialization.md).

## Testy

Testy wymagają wygenerowanego modelu MJCF.

```powershell
uv run --with pytest python -m pytest -q
```

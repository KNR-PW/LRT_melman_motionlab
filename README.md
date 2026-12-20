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
pozę w każdej klatce. [Plan sceny z fizycznym podłożem](docs/mujoco_ground.md)
opisuje osobny etap sprawdzania kontaktów w symulacji.

## Testy

Testy wymagają wygenerowanego modelu MJCF.

```powershell
uv run --with pytest python -m pytest -q
```

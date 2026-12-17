# LRT_melman_motionlab

Generowanie i odtwarzanie ruchów humanoida Melman w symulatorze MuJoCo.

## Instalacja

Sklonuj oba repozytoria obok siebie:

```bash
git clone https://github.com/KNR-PW/LRT_melman_motionlab.git
git clone https://github.com/KNR-PW/LRT_ros2_humanoid_virtual_twin.git
```

Zainstaluj zależności ([uv](https://docs.astral.sh/uv/)):

```bash
cd LRT_melman_motionlab
uv sync
```

## Użycie

Wygeneruj model robota (xacro → URDF → MJCF, wynik w `assets/melman/`):

```bash
uv run python src/melman/robot/build_mj_model.py
```

Podgląd w MuJoCo:

```bash
uv run python src/melman/sim/view.py
```

Testowane z `LRT_ros2_humanoid_virtual_twin` na commicie `9402cd0`.

## Retargeting z MP4

Uruchamiaj polecenia z katalogu projektu. Wymagane są model MediaPipe
`models/pose_landmarker_heavy.task` i wygenerowany `assets/melman/melman_raw.xml`.

```powershell
$video = "data/examples/jumping_jacks.mp4"
uv run python -m melman.pose.extract_pose $video
uv run python -m melman.retargeting.retarget_sequence $video --show-tpose
uv run python -m melman.retargeting.retarget_sequence $video
uv run python -m melman.visualization.trajectory_viewer $video
```

Opcjonalny podgląd `--show-tpose` porównuje referencje w metrach względem
środka miednicy i kończy pracę bez zapisu trajektorii. Melman rozkłada ręce
tylko na potrzeby normalizacji grafu. Solver nadal startuje z `qpos0`.

Ekstrakcja zapisuje dane w `data/poses`, a retargeting w `data/trajectories`.
Oba pliki NPZ mają nazwę filmu bez rozszerzenia. Po zmianie referencji wystarczy
ponownie obliczyć trajektorię. Odtwarzanie filmu obok Melmana przerywa Esc.

Testy wymagają wygenerowanego modelu MJCF.

```powershell
uv run --with pytest python -m pytest -q
```

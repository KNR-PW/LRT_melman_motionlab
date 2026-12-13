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
uv run python src/melman/robot/build_model.py
```

Podgląd w MuJoCo:

```bash
uv run python src/melman/sim/view.py
```

Testowane z `LRT_ros2_humanoid_virtual_twin` na commicie `9402cd0`.

"""Run ExMR's video demo using its own Python environment."""

import os
import subprocess
from pathlib import Path


class ExMREstimator:
    def __init__(self, exmr_path: Path, python_path: Path):
        self.exmr_path = exmr_path.expanduser().resolve()
        # Resolving a Linux venv symlink would select the system interpreter.
        self.python_path = python_path.expanduser().absolute()


    def estimate(self, video_path: Path, output_dir: Path, static_camera: bool = False, snap_to_ground: bool = False) -> Path:
        video = video_path.resolve(strict=True)
        output = output_dir.resolve()
        demo = self.exmr_path / "tools" / "demo.py"
        if not video.is_file():
            raise FileNotFoundError(video)
        if not demo.is_file():
            raise FileNotFoundError(f"Missing {demo}. Set EXMR_ROOT or supply --exmr-path with existing results.npz.")
        if not self.python_path.is_file():
            raise FileNotFoundError(f"Missing {self.python_path}. Set EXMR_PYTHON to the ExMR interpreter.")
        output.mkdir(parents=True, exist_ok=True)
        result = output / "results.npz"
        if result.exists():
            raise FileExistsError(f"Use a fresh output directory to avoid stale results: {result}")

        command = [str(self.python_path), str(demo), "--video", str(video), "--output_dir", str(output), "--no_render"]
        if static_camera:
            command.append("-s")
        if snap_to_ground:
            command.append("--snap_to_ground")

        env = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
            env.pop(key, None)
        env["PYTHONPATH"] = str(self.exmr_path)
        env["PATH"] = str(self.python_path.parent) + os.pathsep + env.get("PATH", "")
        subprocess.run(command, cwd=self.exmr_path, check=True, env=env)
        if not result.is_file():
            raise FileNotFoundError(f"ExMR completed without producing {result}")
        return result

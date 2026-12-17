from pathlib import Path

import mujoco


def load_floating_model(model_path: Path) -> mujoco.MjModel:
    """Compile the playback variant of the fixed-base Melman MJCF."""
    spec = mujoco.MjSpec.from_file(str(model_path))
    spec.body("base_link").add_freejoint(name="root")
    return spec.compile()

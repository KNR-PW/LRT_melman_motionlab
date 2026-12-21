from pathlib import Path

import mujoco


def load_floating_spec(model_path: Path) -> mujoco.MjSpec:
    """Load the fixed-base Melman MJCF and leave the floating scene editable."""
    spec = mujoco.MjSpec.from_file(str(model_path))
    base = spec.body("base_link")
    if base is None:
        raise ValueError("Expected a Melman model with a base_link body")
    if any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in spec.joints):
        raise ValueError("Expected a fixed-base model without a free joint")
    base.add_freejoint(name="root")
    return spec


def load_floating_model(model_path: Path) -> mujoco.MjModel:
    """Compile the playback variant of the fixed-base Melman MJCF."""
    return load_floating_spec(model_path).compile()

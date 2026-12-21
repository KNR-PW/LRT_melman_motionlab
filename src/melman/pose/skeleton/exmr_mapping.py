from pathlib import Path

import numpy as np

from melman.pose.skeleton.skeleton import Skeleton


def map_exmr_to_skeleton(joints: np.ndarray, indices: dict[str, int]) -> Skeleton:
    """Map one ExMR frame to Skeleton, preserving its coordinate system."""
    if joints.shape != (76, 3):
        raise ValueError(f"Expected shape (76, 3), got {joints.shape}")

    chest = (joints[indices["left_shoulder"]] + joints[indices["right_shoulder"]]) / 2
    pelvis = (joints[indices["left_hip"]] + joints[indices["right_hip"]]) / 2
    l_toe = (joints[indices["left_big_toe"]] + joints[indices["left_small_toe"]]) / 2
    r_toe = (joints[indices["right_big_toe"]] + joints[indices["right_small_toe"]]) / 2

    return Skeleton(
        CHEST=chest,
        PELVIS=pelvis,

        L_SHOULDER=joints[indices["left_shoulder"]],
        L_ELBOW=joints[indices["left_elbow"]],
        L_WRIST=joints[indices["left_wrist"]],

        R_SHOULDER=joints[indices["right_shoulder"]],
        R_ELBOW=joints[indices["right_elbow"]],
        R_WRIST=joints[indices["right_wrist"]],

        L_HIP=joints[indices["left_hip"]],
        L_KNEE=joints[indices["left_knee"]],
        L_ANKLE=joints[indices["left_ankle"]],
        L_HEEL=joints[indices["left_heel"]],
        L_TOE=l_toe,

        R_HIP=joints[indices["right_hip"]],
        R_KNEE=joints[indices["right_knee"]],
        R_ANKLE=joints[indices["right_ankle"]],
        R_HEEL=joints[indices["right_heel"]],
        R_TOE=r_toe,
    )


def load_exmr_sequence(path: Path) -> tuple[np.ndarray, list[Skeleton], np.ndarray]:
    """Return timestamps in ms, global Z-up skeletons and left/right foot contacts."""
    with np.load(path, allow_pickle=False) as data:
        missing = {"joints_global", "joint_names", "foot_contact", "fps"} - set(data.files)
        if missing:
            raise ValueError(f"Missing ExMR arrays: {', '.join(sorted(missing))}")
        joints = data["joints_global"]
        joint_names = data["joint_names"]
        foot_contact = data["foot_contact"]
        fps = float(data["fps"].item())

    if joints.ndim != 3 or joints.shape[1:] != (76, 3):
        raise ValueError(f"Expected joints shape (N, 76, 3), got {joints.shape}")

    n = len(joints)
    if n == 0:
        raise ValueError("Empty ExMR sequence")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Expected finite, positive FPS")
    if joints.dtype.kind not in "iuf" or not np.isfinite(joints).all():
        raise ValueError("Non-finite ExMR joint coordinates")
    if joint_names.dtype.kind == "S":
        joint_names = np.char.decode(joint_names, "utf-8")
    if joint_names.dtype.kind != "U" or joint_names.shape != (76,) or len(set(joint_names)) != 76:
        raise ValueError("Expected 76 unique ExMR joint names")
    if foot_contact.shape != (n, 2) or foot_contact.dtype != np.bool_:
        raise ValueError(f"Expected boolean foot_contact array of shape ({n}, 2)")

    indices = {name: i for i, name in enumerate(joint_names)}
    timestamps_ms = np.arange(n, dtype=np.float64) * 1000.0 / fps

    # ExMR (left, up, forward) -> Melman (forward, left, up).
    joints = joints[..., [2, 0, 1]]
    try:
        skeletons = [map_exmr_to_skeleton(pose, indices) for pose in joints]
    except KeyError as error:
        raise ValueError(f"Missing ExMR joint: {error.args[0]}") from error

    return timestamps_ms, skeletons, foot_contact

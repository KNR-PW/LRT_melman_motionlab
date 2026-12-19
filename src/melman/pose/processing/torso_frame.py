from dataclasses import fields

import numpy as np

from melman.pose.skeleton.skeleton import Skeleton


def torso_rotation(skeleton: Skeleton) -> np.ndarray | None:
    """Return world-space axes of a rigid torso, or None for a degenerate pose."""
    up = skeleton.CHEST.astype(np.float64) - skeleton.PELVIS
    shoulders = skeleton.L_SHOULDER - skeleton.R_SHOULDER
    hips = skeleton.L_HIP - skeleton.R_HIP
    lengths = np.linalg.norm([up, shoulders, hips], axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths < 1e-8):
        return None

    z = up / lengths[0]
    # Give hips and shoulders equal influence regardless of their width.
    left = shoulders / lengths[1] + hips / lengths[2]
    forward = np.cross(left, z)
    length = np.linalg.norm(forward)
    if length < 1e-6:
        return None

    x = forward / length
    y = np.cross(z, x)
    return np.column_stack((x, y, z))


def transform_to_torso_frame(skeleton: Skeleton, rotation: np.ndarray) -> Skeleton:
    """Express world points relative to the pelvis in the selected torso frame."""
    return Skeleton(**{
        point.name: (getattr(skeleton, point.name) - skeleton.PELVIS) @ rotation
        for point in fields(skeleton)
    })

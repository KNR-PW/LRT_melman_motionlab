import numpy as np

from melman.pose.skeleton.skeleton import RETARGETING_CONNECTIONS, Skeleton

WEIGHT_SUM = len(RETARGETING_CONNECTIONS)


def compute_proximity_weights(skeleton: Skeleton, c: float, connections: tuple[tuple[str, str]] = RETARGETING_CONNECTIONS) -> dict[tuple[str, str], float]:
    """Keep the total weight of the original graph across topologies, with c in inverse metres."""
    if not np.isfinite(c) or c < 0:
        raise ValueError("c must be finite and non-negative")

    if not connections:
        return {}

    result = {}

    for start, end in connections:
        p0 = getattr(skeleton, start)
        p1 = getattr(skeleton, end)

        distance = np.linalg.norm(p1 - p0)
        if not np.isfinite(distance):
            raise ValueError(f"Non-finite distance for edge {start} - {end}")
        result[(start, end)] = -c * distance

    z = np.array(list(result.values()))

    exp_z = np.exp(z - np.max(z))
    weights = WEIGHT_SUM * exp_z / np.sum(exp_z)

    return dict(zip(result.keys(), weights.tolist()))

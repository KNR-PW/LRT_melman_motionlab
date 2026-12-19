import numpy as np

from melman.pose.skeleton.skeleton import RETARGETING_CONNECTIONS, Skeleton

WEIGHT_SUM = len(RETARGETING_CONNECTIONS)


def graph_point_names(connections: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(name for edge in connections for name in edge))


def compute_proximity_weights(skeleton: Skeleton, c: float, connections: tuple[tuple[str, str], ...] = RETARGETING_CONNECTIONS) -> tuple[dict[tuple[str, str], float], np.ndarray]:
    """Pass a world skeleton (Z=0 floor) and get body and ground weights in graph order."""
    if not np.isfinite(c) or c < 0:
        raise ValueError("c must be finite and non-negative")

    if not connections:
        return {}, np.empty(0)

    result = {}

    for start, end in connections:
        p0 = getattr(skeleton, start)
        p1 = getattr(skeleton, end)

        distance = np.linalg.norm(p1 - p0)
        if not np.isfinite(distance):
            raise ValueError(f"Non-finite distance for edge {start} - {end}")
        result[(start, end)] = float(distance)

    distances = np.array(list(result.values()))
    heights = [abs(getattr(skeleton, name)[2]) for name in graph_point_names(connections)]
    distances = np.concatenate((distances, heights))

    # softmax 
    exp_z = np.exp(-c * (distances - distances.min()))
    weights = WEIGHT_SUM * exp_z / np.sum(exp_z)

    body_weights = dict(zip(result, weights[:len(result)].tolist()))
    return body_weights, weights[len(result):]

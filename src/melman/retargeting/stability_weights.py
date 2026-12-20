import numpy as np
from scipy.ndimage import gaussian_filter1d

DEFAULT_STABILITY_ACCELERATION = 0.8
DEFAULT_STABILITY_SIGMA = 0.1


def compute_stability_weights(pelvis_positions: np.ndarray, timestamps_ms: np.ndarray, foot_contact: np.ndarray, contact_weights: np.ndarray, acceleration_scale: float = DEFAULT_STABILITY_ACCELERATION, sigma: float = DEFAULT_STABILITY_SIGMA) -> np.ndarray:
    """Reduce static balance tracking in flight and during rapid ExMR pelvis motion.

    Acceleration scale is in m/s² and Gaussian sigma in seconds. ExMR is sampled
    at constant FPS. Missing positions split the sequence into separate runs.
    """
    time = np.asarray(timestamps_ms, dtype=float) / 1000.0
    if time.ndim != 1 or not time.size or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("Expected finite, increasing timestamps")
    n = len(time)
    positions = np.asarray(pelvis_positions, dtype=float)
    if positions.shape != (n, 3):
        raise ValueError("Expected pelvis positions of shape (N, 3)")
    if foot_contact.shape != (n, 2) or foot_contact.dtype != np.bool_:
        raise ValueError("Expected boolean foot_contact of shape (N, 2)")
    if contact_weights.shape != (n, 2) or not np.all((contact_weights >= 0) & (contact_weights <= 1)):
        raise ValueError("Expected contact_weights of shape (N, 2) in [0, 1]")
    if not np.isfinite(acceleration_scale) or acceleration_scale <= 0:
        raise ValueError("acceleration_scale must be finite and positive")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and non-negative")

    valid = np.isfinite(positions).all(axis=1)
    weights = np.max(contact_weights, axis=1).astype(float) ** 2
    weights[~valid | ~foot_contact.any(axis=1)] = 0.0
    boundaries = np.flatnonzero(np.diff(valid, prepend=False, append=False))
    for start, end in boundaries.reshape(-1, 2):
        if end - start < 3:
            continue
        t = time[start:end]
        xyz = positions[start:end]
        if sigma > 0:
            xyz = gaussian_filter1d(xyz, sigma / np.median(np.diff(t)), axis=0, mode="nearest")
        velocity = np.gradient(xyz, t, axis=0)
        acceleration = np.gradient(velocity, t, axis=0)
        weights[start:end] /= 1.0 + (np.linalg.norm(acceleration, axis=1) / acceleration_scale) ** 2
    return weights

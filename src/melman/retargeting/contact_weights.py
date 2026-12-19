import numpy as np
from scipy.ndimage import gaussian_filter1d


DEFAULT_CONTACT_SIGMA = 1.5


def compute_contact_weights(foot_contact: np.ndarray, sigma: float = DEFAULT_CONTACT_SIGMA) -> np.ndarray:
    if foot_contact.ndim != 2 or foot_contact.shape[1] != 2:
        raise ValueError("Expected foot_contact of shape (N, 2)")

    if foot_contact.dtype != np.bool_:
        raise ValueError("Expected boolean foot_contact")

    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Sigma must be finite and non-negative")

    weights = foot_contact.astype(float)

    if sigma == 0:
        return weights

    smoothed = gaussian_filter1d(weights, sigma=sigma, axis=0, mode="nearest")
    return np.clip(smoothed, 0.0, 1.0)

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PoseSequence:

    # Frame timestamps in milliseconds.
    timestamps_ms: np.ndarray

    # MediaPipe world landmarks with shape (N, 33, 3).
    landmarks: np.ndarray

    # Landmark visibility scores with shape (N, 33).
    visibility: np.ndarray

    # Landmark presence scores with shape (N, 33).
    presence: np.ndarray

    # Frames containing complete, finite XYZ coordinates.
    valid: np.ndarray


    def __post_init__(self) -> None:

        if self.timestamps_ms.ndim != 1:
            raise ValueError("timestamps_ms must be a one-dimensional array")

        n = len(self.timestamps_ms)

        if n == 0:
            raise ValueError("Pose sequence cannot be empty")

        if self.landmarks.shape != (n, 33, 3):
            raise ValueError(f"Expected landmarks shape ({n}, 33, 3)")

        if self.visibility.shape != (n, 33):
            raise ValueError(f"Expected visibility shape ({n}, 33)")

        if self.presence.shape != (n, 33):
            raise ValueError(f"Expected presence shape ({n}, 33)")

        if self.valid.shape != (n,) or self.valid.dtype != np.bool_:
            raise ValueError(f"Expected boolean valid array of shape ({n},)")

        if not np.isfinite(self.timestamps_ms).all():
            raise ValueError("Timestamps must be finite")

        if np.any(np.diff(self.timestamps_ms) <= 0):
            raise ValueError("Timestamps must be strictly increasing")


    def __len__(self) -> int:
        return len(self.timestamps_ms)


    def save(self, path: Path) -> None:

        path.parent.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            path,
            timestamps_ms=self.timestamps_ms,
            landmarks=self.landmarks,
            visibility=self.visibility,
            presence=self.presence,
            valid=self.valid,
        )


    @classmethod
    def load(cls, path: Path) -> "PoseSequence":

        with np.load(path, allow_pickle=False) as data:
            return cls(
                timestamps_ms=data["timestamps_ms"],
                landmarks=data["landmarks"],
                visibility=data["visibility"],
                presence=data["presence"],
                valid=data["valid"],
            )
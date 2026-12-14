from abc import ABC, abstractmethod

import numpy as np


class IPoseEstimator(ABC):

    @abstractmethod
    def estimate(self, frame: np.ndarray, timestamp_ms: int) -> np.ndarray:
        """Estimates 3D points for a given RGB video frame."""
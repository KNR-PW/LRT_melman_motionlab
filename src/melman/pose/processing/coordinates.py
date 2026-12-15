import numpy as np


def transform_mediapipe_coordinates(landmarks: np.ndarray) -> np.ndarray:

    rotation_mat = np.array([
        [0,  0, -1],
        [1,  0,  0],
        [0, -1,  0],
    ], dtype=np.float32)

    return landmarks @ rotation_mat.T

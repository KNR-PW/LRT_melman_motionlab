from dataclasses import dataclass, fields
from itertools import combinations

import numpy as np

""""
                        CHEST
           ┌──────────────┼──────────────┐
           │              │              │
      L_SHOULDER          │         R_SHOULDER
           │              │              │
       L_ELBOW            │          R_ELBOW
           │              │              │
       L_WRIST          PELVIS       R_WRIST
                    ┌─────┴─────┐
                    │           │
                  L_HIP       R_HIP
                    │           │
                  L_KNEE      R_KNEE
                    │           │
                 L_ANKLE     R_ANKLE
                  ╱   ╲       ╱   ╲
              L_HEEL L_TOE R_HEEL R_TOE
"""""

SKELETON_CONNECTIONS = (
    # Torso
    ("CHEST", "PELVIS"),

    # Left arm
    ("CHEST", "L_SHOULDER"),
    ("L_SHOULDER", "L_ELBOW"),
    ("L_ELBOW", "L_WRIST"),

    # Right arm
    ("CHEST", "R_SHOULDER"),
    ("R_SHOULDER", "R_ELBOW"),
    ("R_ELBOW", "R_WRIST"),

    # Left leg
    ("PELVIS", "L_HIP"),
    ("L_HIP", "L_KNEE"),
    ("L_KNEE", "L_ANKLE"),
    ("L_ANKLE", "L_HEEL"),
    ("L_ANKLE", "L_TOE"),
    ("L_HEEL", "L_TOE"),

    # Right leg
    ("PELVIS", "R_HIP"),
    ("R_HIP", "R_KNEE"),
    ("R_KNEE", "R_ANKLE"),
    ("R_ANKLE", "R_HEEL"),
    ("R_ANKLE", "R_TOE"),
    ("R_HEEL", "R_TOE"),
)

RETARGETING_CONNECTIONS = (
    *SKELETON_CONNECTIONS,

    # Torso
    ("L_SHOULDER", "R_SHOULDER"),
    ("L_HIP", "R_HIP"),
    ("L_SHOULDER", "R_HIP"),
    ("R_SHOULDER", "L_HIP"),

    # Arms
    ("L_SHOULDER", "L_WRIST"),
    ("R_SHOULDER", "R_WRIST"),
    ("L_WRIST", "R_WRIST"),
    ("CHEST", "L_WRIST"),
    ("CHEST", "R_WRIST"),

    # Legs
    ("L_HIP", "L_ANKLE"),
    ("R_HIP", "R_ANKLE"),
    ("L_KNEE", "R_KNEE"),
    ("L_ANKLE", "R_ANKLE"),

    # Arms - pelvis relations
    ("PELVIS", "L_WRIST"),
    ("PELVIS", "R_WRIST"),
)

@dataclass(frozen=True)
class Skeleton:
    CHEST: np.ndarray
    PELVIS: np.ndarray

    "Left arm"
    L_SHOULDER: np.ndarray
    L_ELBOW: np.ndarray
    L_WRIST: np.ndarray

    "Right arm"
    R_SHOULDER: np.ndarray
    R_ELBOW: np.ndarray
    R_WRIST: np.ndarray

    "Left leg"
    L_HIP: np.ndarray
    L_KNEE: np.ndarray
    L_ANKLE: np.ndarray
    L_HEEL: np.ndarray
    L_TOE: np.ndarray

    "Right leg"
    R_HIP: np.ndarray
    R_KNEE: np.ndarray
    R_ANKLE: np.ndarray
    R_HEEL: np.ndarray
    R_TOE: np.ndarray

    
    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)

            if not isinstance(value, np.ndarray) or value.dtype.kind not in "iuf":
                raise TypeError(f"{f.name} must be a NumPy array of real numbers")
            if value.shape != (3,):
                raise ValueError(f"{f.name} must have shape (3,), got {value.shape}")
            if not (np.isfinite(value).all() or np.isnan(value).all()):
                raise ValueError(f"{f.name} must contain three finite coordinates or three NaNs")


COMPLETE_CONNECTIONS = tuple(combinations((field.name for field in fields(Skeleton)), 2))

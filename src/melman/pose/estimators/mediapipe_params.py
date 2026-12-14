from dataclasses import dataclass


@dataclass(frozen=True)
class MediaPipeParams:
    "The minimum confidence score for pose detection to be considered successful."
    min_detection_confidence: float = 0.5

    "The minimum confidence score for pose presence in pose landmark detection"
    min_presence_confidence: float = 0.5

    "The minimum confidence score for pose tracking to be considered successful."
    min_tracking_confidence: float = 0.5

    def __post_init__(self) -> None:
        for name in ("min_detection_confidence", "min_presence_confidence", "min_tracking_confidence"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in range [0, 1]")
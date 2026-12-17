from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from melman.pose.estimators.base import IPoseEstimator
from melman.pose.estimators.mediapipe_params import MediaPipeParams


class MediaPipeEstimator(IPoseEstimator):


    def __init__(self, model_path: Path, params: MediaPipeParams):
        base_options = python.BaseOptions(model_asset_path=str(model_path))
        self.options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=params.min_detection_confidence,
            min_pose_presence_confidence=params.min_presence_confidence,
            min_tracking_confidence=params.min_tracking_confidence
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(self.options)


    def estimate(self, frame: np.ndarray, timestamp_ms: int) -> np.ndarray:
        """Return (33, 5) landmarks with XYZ, visibility and presence."""
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.pose_world_landmarks:
            return np.full((33, 5), np.nan, dtype=np.float32)

        landmarks = result.pose_world_landmarks[0]
        return np.array([[lm.x, lm.y, lm.z, lm.visibility, lm.presence] for lm in landmarks], dtype=np.float32)

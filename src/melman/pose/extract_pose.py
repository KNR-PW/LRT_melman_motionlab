import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from melman.pose.estimators.base import IPoseEstimator
from melman.pose.estimators.mediapipe_estimator import MediaPipeEstimator
from melman.pose.estimators.mediapipe_params import MediaPipeParams
from melman.pose.processing.coordinates import transform_mediapipe_coordinates
from melman.pose.skeleton.mediapipe_mapping import map_mediapipe_to_skeleton
from melman.visualization.skeleton_viewer import animate_skeleton


def iter_frames(video_path: Path):
    cap = cv.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Error: cloudn't open video file: {video_path}")

    try:
        fps = cap.get(cv.CAP_PROP_FPS)

        if not np.isfinite(fps) or fps <= 0:
            raise RuntimeError(f"Invalid video FPS: {fps}")
        
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            timestamp_ms = round(frame_idx * 1000 / fps)

            yield frame, timestamp_ms

            frame_idx += 1
    finally:
        cap.release()


def estimate_poses(estimator: IPoseEstimator, video_path: Path) -> tuple[np.ndarray, np.ndarray]:
    timestamps = []
    poses = []

    for frame, timestamp in iter_frames(video_path):
        frame_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        poses.append(estimator.estimate(frame_rgb, timestamp))
        timestamps.append(timestamp)
    if not poses:
        raise RuntimeError("No frames in video.")

    # poses[frame_idx, landmark_idx, coordinate_idx]
    return np.array(timestamps, dtype=np.int64), np.stack(poses)



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video_path", type=Path, help="Path to .mp4 file")
    args = parser.parse_args()

    if not args.video_path.is_file():
        raise SystemExit("Error: Path to video file doesn't exists")

    params = MediaPipeParams()

    estimator = MediaPipeEstimator(model_path=Path("models/pose_landmarker_heavy.task"), params=params)

    timestamps, poses = estimate_poses(estimator, args.video_path)

    poses = transform_mediapipe_coordinates(poses)

    skeletons = [map_mediapipe_to_skeleton(pose) for pose in poses]
    animate_skeleton(skeletons, timestamps)

if __name__ == "__main__":
    main()

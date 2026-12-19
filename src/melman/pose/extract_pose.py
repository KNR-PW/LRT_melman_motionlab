import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from melman.pose.estimators.base import IPoseEstimator
from melman.pose.estimators.mediapipe_estimator import MediaPipeEstimator
from melman.pose.estimators.mediapipe_params import MediaPipeParams
from melman.pose.pose_sequence import PoseSequence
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


def extract_pose_sequence(estimator: MediaPipeEstimator, video_path: Path) -> PoseSequence:
    timestamps = []
    measurements = []

    for frame, timestamp in iter_frames(video_path):

        frame_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

        measurement = estimator.estimate(frame_rgb, timestamp)

        timestamps.append(timestamp)
        measurements.append(measurement)

    if not measurements:
        raise RuntimeError("No frames in video")

    measurements = np.stack(measurements)

    landmarks = measurements[:, :, :3]
    visibility = measurements[:, :, 3]
    presence = measurements[:, :, 4]

    valid = np.isfinite(landmarks).all(axis=(1, 2))

    return PoseSequence(
        timestamps_ms=np.array(timestamps, dtype=np.int64),
        landmarks=landmarks,
        visibility=visibility,
        presence=presence,
        valid=valid,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract MediaPipe pose sequence from a video.")
    parser.add_argument("video_path", type=Path)
    parser.add_argument("--visualize", action="store_true", help="Display the extracted skeleton sequence.")

    args = parser.parse_args()

    if not args.video_path.is_file():
        raise FileNotFoundError(args.video_path)

    estimator = MediaPipeEstimator(model_path=Path("models/pose_landmarker_heavy.task"), params=MediaPipeParams())

    try:
        sequence = extract_pose_sequence(estimator, args.video_path)

    finally:
        estimator.landmarker.close()

    output_path = Path("data/poses") / f"{args.video_path.stem}.npz"

    sequence.save(output_path)

    print(f"Pose sequence saved to {output_path}")
    print(f"Total frames: {len(sequence)}")
    print(f"Valid frames: {sequence.valid.sum()}")
    print(f"Landmarks shape: {sequence.landmarks.shape}")

    if sequence.valid.any():
        print(f"Mean visibility: {np.nanmean(sequence.visibility):.4f}")
        print(f"Mean presence: {np.nanmean(sequence.presence):.4f}")

    if args.visualize:

        poses = transform_mediapipe_coordinates(sequence.landmarks)

        skeletons = [map_mediapipe_to_skeleton(pose) for pose in poses]

        animate_skeleton(skeletons, sequence.timestamps_ms)


if __name__ == "__main__":
    main()

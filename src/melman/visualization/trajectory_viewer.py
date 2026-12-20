import argparse
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from melman.sim.melman_renderer import MelmanRenderer


class TrajectoryViewer:

    def __init__(self, video_path: Path, trajectory_path: Path, renderer: MelmanRenderer):
        self.video_path = video_path
        self.trajectory_path = trajectory_path
        self.renderer = renderer

        self.load_trajectory()
        if self.base_position is not None:
            self.renderer.frame_trajectory(self.base_position, self.base_quat)

        self.cap = cv.VideoCapture(str(video_path))

        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        self.frame_idx = 0
        self.paused = False
        self.running = True

        self.window_name = "Melman Motion Lab"


    def load_trajectory(self) -> None:
        with np.load(self.trajectory_path) as trajectory:
            self.timestamps = trajectory["timestamps_ms"]
            self.q_ref = trajectory["q_ref"]
            self.cost = trajectory["cost"]
            self.valid = trajectory["valid"]
            self.joint_names = trajectory["joint_names"]
            self.base_position = trajectory.get("base_position")
            self.base_quat = trajectory.get("base_quat")

        self.num_frames = len(self.timestamps)

        if self.num_frames == 0:
            raise ValueError("Empty trajectory")

        if self.q_ref.shape != (self.num_frames, len(self.renderer.joint_names)):
            raise ValueError("Invalid trajectory shape")

        if not np.array_equal(self.joint_names, self.renderer.joint_names):
            raise ValueError("Trajectory joint order does not match the model")
        if (self.base_position is None) != (self.base_quat is None):
            raise ValueError("The trajectory must include both base position and orientation")
        if self.base_position is not None:
            if self.base_position.shape != (self.num_frames, 3):
                raise ValueError("Expected one 3D base position per frame")
            if self.base_quat.shape != (self.num_frames, 4):
                raise ValueError("Expected one wxyz quaternion per frame")


    def render_frame(self, frame_idx: int, video_frame: np.ndarray) -> np.ndarray:
        q = self.q_ref[frame_idx]
        position = None if self.base_position is None else self.base_position[frame_idx]
        quat = None if self.base_quat is None else self.base_quat[frame_idx]
        robot_frame = self.renderer.render(q, position, quat)
        robot_frame = cv.cvtColor(robot_frame, cv.COLOR_RGB2BGR)

        height, width = video_frame.shape[:2]

        target_height = self.renderer.height
        target_width = round(width * target_height / height)

        video_frame = cv.resize(video_frame, (target_width, target_height), interpolation=cv.INTER_AREA)
        combined_frame = np.hstack((video_frame, robot_frame))
        return combined_frame


    def handle_keyboard(self, key: int) -> None:
        if key == 27:
            self.running = False


    def play(self) -> None:
        start_time = time.perf_counter()

        while self.running and self.frame_idx < self.num_frames:

            ret, video_frame = self.cap.read()

            if not ret:
                break

            combined_frame = self.render_frame(self.frame_idx, video_frame)

            cv.imshow(self.window_name, combined_frame)

            self.frame_idx += 1

            if self.frame_idx < self.num_frames:
                target_time = (self.timestamps[self.frame_idx] - self.timestamps[0]) / 1000

                elapsed_time = time.perf_counter() - start_time

                delay_ms = max(1, round((target_time - elapsed_time) * 1000))
            else:
                delay_ms = 1

            key = cv.waitKey(delay_ms) & 0xFF

            self.handle_keyboard(key)


    def close(self) -> None:
        self.cap.release()
        self.renderer.close()
        cv.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Play the source video alongside Melman's trajectory.")
    parser.add_argument("video_path", type=Path, nargs="?", default=Path("data/examples/boxing.mp4"))
    parser.add_argument("--trajectory", type=Path, help="Optional trajectory NPZ to play with the video")
    args = parser.parse_args()
    video_path = args.video_path
    model_path = Path("assets/melman/melman_raw.xml")
    trajectory_path = args.trajectory or Path("data/trajectories") / f"{video_path.stem}.npz"
    if not trajectory_path.is_file():
        raise FileNotFoundError(f"Missing {trajectory_path}. Run retarget_sequence first.")

    renderer = MelmanRenderer(model_path=model_path, width=640, height=720)
    viewer = None

    try:
        viewer = TrajectoryViewer(video_path=video_path, trajectory_path=trajectory_path, renderer=renderer)
        viewer.play()

    finally:
        if viewer is not None:
            viewer.close()
        else:
            renderer.close()


if __name__ == "__main__":
    main()

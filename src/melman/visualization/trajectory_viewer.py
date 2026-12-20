import argparse
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from melman.sim.melman_renderer import MelmanRenderer
from melman.stability.analyze_trajectory import analyze_trajectory, load_trajectory
from melman.stability.static_stability import DEFAULT_TOLERANCE
from melman.visualization.stability_overlay import StabilityOverlay


class TrajectoryViewer:

    def __init__(self, video_path: Path, trajectory_path: Path, renderer: MelmanRenderer, tolerance: float = DEFAULT_TOLERANCE, start_frame: int = 0, paused: bool = False, window_length: int | None = None):
        self.video_path = video_path
        self.trajectory_path = trajectory_path
        self.renderer = renderer

        self.load_trajectory(tolerance, window_length)
        if not 0 <= start_frame < self.num_frames:
            raise ValueError(f"Expected start frame between 0 and {self.num_frames - 1}")

        self.cap = cv.VideoCapture(str(video_path))

        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        self.frame_idx = start_frame
        self.paused = paused
        self.running = True

        self.window_name = "Melman Motion Lab"


    def load_trajectory(self, tolerance: float, window_length: int | None = None) -> None:
        trajectory = load_trajectory(self.trajectory_path)
        self.timestamps = trajectory["timestamps_ms"]
        self.num_frames = len(self.timestamps)
        if ("base_position" in trajectory) != ("base_quat" in trajectory):
            raise ValueError("The trajectory must include both base position and orientation")
        if "base_position" not in trajectory:
            neutral = self.renderer.model.qpos0
            trajectory["base_position"] = np.tile(neutral[:3], (self.num_frames, 1))
            trajectory["base_quat"] = np.tile(neutral[3:7], (self.num_frames, 1))
        self.q_ref = trajectory["q_ref"]
        self.base_position = trajectory["base_position"]
        self.base_quat = trajectory["base_quat"]
        if window_length is None:
            window_length = int(trajectory.get("window_length", 5))
        results = analyze_trajectory(self.renderer.model, trajectory, tolerance=tolerance, dynamic=True, window_length=window_length)
        self.overlay = StabilityOverlay(results)
        self.valid = results["status"] != "INVALID"
        if self.valid.any():
            self.renderer.frame_trajectory(self.base_position[self.valid], self.base_quat[self.valid])


    def render_frame(self, frame_idx: int, video_frame: np.ndarray) -> np.ndarray:
        if self.valid[frame_idx]:
            rgb = self.renderer.render(self.q_ref[frame_idx], self.base_position[frame_idx], self.base_quat[frame_idx])
            robot_frame = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
        else:
            robot_frame = np.zeros((self.renderer.height, self.renderer.width, 3), dtype=np.uint8)
        panel = self.overlay.draw(robot_frame, self.renderer.renderer.scene.camera, frame_idx)

        height, width = video_frame.shape[:2]

        target_height = self.renderer.height
        target_width = round(width * target_height / height)

        video_frame = cv.resize(video_frame, (target_width, target_height), interpolation=cv.INTER_AREA)
        return np.hstack((video_frame, robot_frame, panel))


    def handle_keyboard(self, key: int) -> None:
        if key == 27:
            self.running = False
        elif key == ord(" "):
            self.paused = not self.paused
        elif key in (ord("a"), ord("d")):
            self.paused = True
            step = 1 if key == ord("d") else -1
            self.frame_idx = min(self.num_frames - 1, max(0, self.frame_idx + step))


    def play(self) -> None:
        cv.namedWindow(self.window_name, cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)
        displayed = -1
        deadline = time.perf_counter()
        while self.running and self.frame_idx < self.num_frames:
            i = self.frame_idx
            if displayed != i:
                if i != displayed + 1 and not self.cap.set(cv.CAP_PROP_POS_FRAMES, i):
                    raise RuntimeError(f"Could not seek to frame {i}")
                ret, video_frame = self.cap.read()
                if not ret:
                    break
                combined = self.render_frame(i, video_frame)
                if displayed == -1:
                    h, w = combined.shape[:2]
                    factor = min(1.0, 1440 / w, 720 / h)
                    cv.resizeWindow(self.window_name, round(w * factor), round(h * factor))
                    deadline = time.perf_counter()
                cv.imshow(self.window_name, combined)
                displayed = i

            if not self.paused and i + 1 < self.num_frames:
                deadline += (self.timestamps[i + 1] - self.timestamps[i]) / 1000
            delay = 30 if self.paused else max(1, round((deadline - time.perf_counter()) * 1000))
            key = cv.waitKey(delay) & 0xFF
            if cv.getWindowProperty(self.window_name, cv.WND_PROP_VISIBLE) < 1:
                break
            was_paused = self.paused
            self.handle_keyboard(key)
            if was_paused or self.paused:
                deadline = time.perf_counter()
            else:
                self.frame_idx += 1


    def close(self) -> None:
        self.cap.release()
        self.renderer.close()
        cv.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Play the source video alongside Melman's trajectory.")
    parser.add_argument("video_path", type=Path, nargs="?", default=Path("data/examples/boxing.mp4"))
    parser.add_argument("--trajectory", type=Path, help="Optional trajectory NPZ to play with the video")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE, help="Floor tolerance in metres")
    parser.add_argument("--window-length", type=int, help="Override the saved ZMP derivative window (odd, at least 3)")
    parser.add_argument("--start-frame", type=int, default=0, help="First frame to show (zero-based)")
    parser.add_argument("--paused", action="store_true", help="Start paused for frame inspection")
    args = parser.parse_args()
    video_path = args.video_path
    model_path = Path("assets/melman/melman_raw.xml")
    trajectory_path = args.trajectory or Path("data/trajectories") / f"{video_path.stem}.npz"
    if not trajectory_path.is_file():
        raise FileNotFoundError(f"Missing {trajectory_path}. Run retarget_sequence first.")

    renderer = MelmanRenderer(model_path=model_path, width=640, height=720)
    viewer = None

    try:
        viewer = TrajectoryViewer(video_path, trajectory_path, renderer, args.tolerance, args.start_frame, args.paused, args.window_length)
        viewer.play()

    finally:
        if viewer is not None:
            viewer.close()
        else:
            renderer.close()


if __name__ == "__main__":
    main()

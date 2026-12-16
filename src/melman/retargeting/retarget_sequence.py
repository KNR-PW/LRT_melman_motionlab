import argparse
from pathlib import Path

import numpy as np

from melman.pose.estimators.mediapipe_estimator import MediaPipeEstimator
from melman.pose.estimators.mediapipe_params import MediaPipeParams
from melman.pose.extract_pose import estimate_poses
from melman.pose.processing.coordinates import transform_mediapipe_coordinates
from melman.pose.skeleton.mediapipe_mapping import map_mediapipe_to_skeleton
from melman.pose.skeleton.melman_mapping import map_robotq_to_skeleton
from melman.pose.skeleton.skeleton import SKELETON_CONNECTIONS, Skeleton
from melman.retargeting.retargeting_cost import RetargetingCost
from melman.retargeting.retargeting_solver import RetargetingSolver, RetargetingSolverParams
from melman.robot.melman_kinematics import MelmanKinematics

class RetargetSequence:

    def __init__(self, solver: RetargetingSolver):
        self.solver = solver
    

    @staticmethod
    def is_valid(skeleton: Skeleton) -> bool:
        for start, end in SKELETON_CONNECTIONS:
            segment = getattr(skeleton, end) - getattr(skeleton, start)
            length = np.linalg.norm(segment)

            if not np.isfinite(length) or length < 1e-8:
                return False

        return True
    

    def solve(self, timestamps_ms: np.ndarray, poses: np.ndarray) -> dict[str, np.ndarray]:
        kin = self.solver.cost.kin
        model = kin.model

        q = model.qpos0.copy()
        n = len(timestamps_ms)

        if poses.shape != (n, 33, 3) or n == 0:
            raise ValueError("Expected one MediaPipe pose per timestamp")

        q_ref = np.empty((n, model.nq))
        valid = np.zeros(n, dtype=bool)
        cost = np.full(n, np.nan)

        poses = transform_mediapipe_coordinates(poses)

        for i, pose in enumerate(poses):
            q_ref[i] = q

            human_skeleton = map_mediapipe_to_skeleton(pose)

            if not self.is_valid(human_skeleton):
                continue

            candidate = self.solver.solve(q, human_skeleton)

            if not np.isfinite(candidate).all():
                continue

            robot_skeleton = map_robotq_to_skeleton(candidate, kin)

            error = self.solver.cost.compute(robot_skeleton, human_skeleton)

            if np.isfinite(error):
                q = candidate
                q_ref[i] = q
                cost[i] = error
                valid[i] = True

        joint_names = [model.joint(int(j)).name for j in np.argsort(model.jnt_qposadr)]

        return {
            "timestamps_ms": timestamps_ms,
            "joint_names": np.array(joint_names),
            "q_ref": q_ref,
            "valid": valid,
            "cost": cost,
        }
    
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a reference joint trajectory from a video.")
    parser.add_argument("video_path", type=Path)
    args = parser.parse_args()

    if not args.video_path.is_file():
        raise FileNotFoundError(args.video_path)

    estimator = MediaPipeEstimator(model_path=Path("models/pose_landmarker_heavy.task"), params=MediaPipeParams(),)

    try:
        timestamps, poses = estimate_poses(estimator, args.video_path)
    finally:
        estimator.landmarker.close()

    kinematics = MelmanKinematics(Path("assets/melman/melman_raw.xml"))

    cost = RetargetingCost(kinematics)

    params = RetargetingSolverParams(iterations=100, rate=0.05)

    solver = RetargetingSolver(params, cost)

    sequence = RetargetSequence(solver)
    trajectory = sequence.solve(timestamps, poses)

    output_path = Path("data/trajectories") / f"{args.video_path.stem}.npz"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(output_path, **trajectory)

    print(f"Trajectory saved to {output_path}")
    print(f"Total frames: {len(timestamps)}")
    print(f"Valid frames: {trajectory['valid'].sum()}")
    print(f"Trajectory shape: {trajectory['q_ref'].shape}")

    if trajectory["valid"].any():
        print(f"Mean cost: {np.nanmean(trajectory['cost']):.6f}")


if __name__ == "__main__":
    main()
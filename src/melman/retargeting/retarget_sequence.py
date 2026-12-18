import argparse
from pathlib import Path

import mujoco
import numpy as np

from melman.pose.pose_sequence import PoseSequence
from melman.pose.processing.coordinates import transform_mediapipe_coordinates
from melman.pose.processing.torso_frame import torso_rotation
from melman.pose.skeleton.mediapipe_mapping import map_mediapipe_to_skeleton
from melman.pose.skeleton.melman_mapping import map_robotq_to_skeleton, melman_tpose
from melman.pose.skeleton.reference_pose import estimate_human_tpose
from melman.pose.skeleton.skeleton import (
    COMPLETE_CONNECTIONS,
    RETARGETING_CONNECTIONS,
    Skeleton,
)
from melman.retargeting.proximity_weights import compute_proximity_weights
from melman.retargeting.retargeting_cost import RetargetingCost
from melman.retargeting.retargeting_solver import (
    RetargetingSolver,
    RetargetingSolverParams,
)
from melman.robot.melman_kinematics import MelmanKinematics


class RetargetSequence:

    def __init__(self, solver: RetargetingSolver, max_base_speed: float = 2 * np.pi, proximity_c: float = 0.0):
        """Limit changes of the estimated torso orientation in radians per second."""
        if not np.isfinite(max_base_speed) or max_base_speed <= 0:
            raise ValueError("max_base_speed must be finite and positive")
        if not np.isfinite(proximity_c) or proximity_c < 0:
            raise ValueError("proximity_c must be finite and non-negative")
        self.proximity_c = proximity_c
        self.solver = solver
        self.max_base_speed = max_base_speed
    

    @staticmethod
    def is_valid(skeleton: Skeleton, connections: tuple[tuple[str, str]] = RETARGETING_CONNECTIONS) -> bool:
        for start, end in connections:
            segment = getattr(skeleton, end) - getattr(skeleton, start)
            if not np.isfinite(segment).all():
                return False

        return True
    

    def solve(self, timestamps_ms: np.ndarray, poses: np.ndarray) -> dict[str, np.ndarray]:
        kin = self.solver.cost.kin
        model = kin.model
        connections = self.solver.cost.connections

        q = model.qpos0.copy()
        n = len(timestamps_ms)

        if poses.shape != (n, 33, 3) or n == 0:
            raise ValueError("Expected one MediaPipe pose per timestamp")
        if not np.isfinite(timestamps_ms).all() or np.any(np.diff(timestamps_ms) <= 0):
            raise ValueError("Expected finite, increasing timestamps")

        q_ref = np.empty((n, model.nq))
        pivot = map_robotq_to_skeleton(q, kin).PELVIS
        base_position = np.zeros((n, 3))
        base_quat = np.zeros((n, 4))
        base_quat[:, 0] = 1.0
        valid = np.zeros(n, dtype=bool)
        cost = np.full(n, np.nan)

        poses = transform_mediapipe_coordinates(poses)

        for i, pose in enumerate(poses):
            q_ref[i] = q
            if i:
                base_position[i] = base_position[i - 1]
                base_quat[i] = base_quat[i - 1]

            if not np.isfinite(pose).all():
                continue
            pose = pose.astype(np.float64)
            human_skeleton = map_mediapipe_to_skeleton(pose)

            if not self.is_valid(human_skeleton, connections):
                continue

            rotation = torso_rotation(human_skeleton)
            if rotation is None:
                continue

            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, rotation.ravel())
            if i:
                dt = (timestamps_ms[i] - timestamps_ms[i - 1]) / 1000
                delta = np.empty(3)
                mujoco.mju_subQuat(delta, quat, base_quat[i - 1])
                angle = np.linalg.norm(delta)
                if angle > self.max_base_speed * dt:
                    quat = base_quat[i - 1].copy()
                    mujoco.mju_quatIntegrate(quat, delta, self.max_base_speed * dt / angle)
                    mujoco.mju_quat2Mat(rotation.ravel(), quat)
                if np.dot(quat, base_quat[i - 1]) < 0:
                    quat *= -1

            local_pose = (pose - human_skeleton.PELVIS) @ rotation
            target = map_mediapipe_to_skeleton(local_pose)
            weights = compute_proximity_weights(target, self.proximity_c, connections)
            candidate = self.solver.solve(q, target, weights)

            if not np.isfinite(candidate).all():
                continue

            robot_skeleton = map_robotq_to_skeleton(candidate, kin)

            error = self.solver.cost.compute(robot_skeleton, target, weights)

            if np.isfinite(error):
                q = candidate
                q_ref[i] = q
                base_position[i] = pivot - rotation @ pivot
                base_quat[i] = quat
                cost[i] = error
                valid[i] = True

        joint_names = [model.joint(int(j)).name for j in np.argsort(model.jnt_qposadr)]

        return {
            "timestamps_ms": timestamps_ms,
            "joint_names": np.array(joint_names),
            "q_ref": q_ref,
            "base_position": base_position,
            "base_quat": base_quat,
            "valid": valid,
            "cost": cost,
        }
    
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a reference joint trajectory from a video.")
    parser.add_argument("video_path", type=Path)
    parser.add_argument("--proximity-c", type=float, default=0.0, help="Proximity weighting coefficient in inverse metres (0 for uniform weights)")
    parser.add_argument("--show-tpose", action="store_true", help="Compare reference poses and exit.")
    args = parser.parse_args()
    connections = COMPLETE_CONNECTIONS

    if not args.video_path.is_file():
        raise FileNotFoundError(args.video_path)

    pose_path = Path("data/poses") / f"{args.video_path.stem}.npz"

    if not pose_path.is_file():
        raise FileNotFoundError(f"Pose sequence not found: {pose_path}. Run extract_pose first.")

    pose_sequence = PoseSequence.load(pose_path)

    timestamps = pose_sequence.timestamps_ms
    poses = pose_sequence.landmarks

    transformed_poses = transform_mediapipe_coordinates(poses.copy())
    human_skeletons = []

    for pose in transformed_poses:
        if not np.isfinite(pose).all():
            continue

        skeleton = map_mediapipe_to_skeleton(pose.astype(np.float64))

        if not RetargetSequence.is_valid(skeleton, connections):
            continue

        human_skeletons.append(skeleton)

    human_tpose = estimate_human_tpose(human_skeletons)

    kinematics = MelmanKinematics(Path("assets/melman/melman_raw.xml"))

    robot_tpose = melman_tpose(kinematics)
    if args.show_tpose:
        from melman.visualization.skeleton_viewer import compare_tposes
        compare_tposes(human_tpose, robot_tpose)
        return

    cost = RetargetingCost(kinematics, robot_tpose, human_tpose, connections)
    print(f"Graph edges: {len(connections)}")
    print(f"Proximity coefficient: {args.proximity_c}")

    params = RetargetingSolverParams(iterations=300, rate=0.01)

    solver = RetargetingSolver(params, cost)

    sequence = RetargetSequence(solver, proximity_c=args.proximity_c)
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

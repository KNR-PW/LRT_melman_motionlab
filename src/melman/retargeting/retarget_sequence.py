import argparse
from pathlib import Path

import mujoco
import numpy as np

from melman.pose.processing.torso_frame import torso_rotation, transform_to_torso_frame
from melman.pose.skeleton.exmr_mapping import load_exmr_sequence
from melman.pose.skeleton.melman_mapping import (
    get_foot_contact_points,
    map_robotq_to_skeleton,
    melman_tpose,
)
from melman.pose.skeleton.reference_pose import estimate_human_tpose
from melman.pose.skeleton.skeleton import (
    COMPLETE_CONNECTIONS,
    RETARGETING_CONNECTIONS,
    Skeleton,
)
from melman.retargeting.contact_weights import (
    DEFAULT_CONTACT_SIGMA,
    compute_contact_weights,
)
from melman.retargeting.collision_cost import LOCAL_COLLISION_SCALE, DEFAULT_COLLISION_MARGIN
from melman.retargeting.proximity_weights import (
    compute_proximity_weights,
    graph_point_names,
)
from melman.retargeting.retargeting_cost import (
    DEFAULT_ACCELERATION_SCALE,
    DEFAULT_CONTACT_SCALE,
    DEFAULT_JOINT_SCALE,
    DEFAULT_PENETRATION_SCALE,
    DEFAULT_ROOT_XY_SCALE,
    DEFAULT_SLIDING_SCALE,
    DEFAULT_STABILITY_MARGIN,
    DEFAULT_STABILITY_SCALE,
    DEFAULT_VELOCITY_SCALE,
    RetargetingCost,
)
from melman.retargeting.retargeting_solver import (
    RetargetingSolver,
    RetargetingSolverParams,
)
from melman.retargeting.stability_weights import (
    DEFAULT_STABILITY_ACCELERATION,
    compute_stability_weights,
)
from melman.robot.melman_kinematics import MelmanKinematics

LOCK_THRESHOLD = 0.8
UNLOCK_THRESHOLD = 0.2
COST_SCALES = ("ground_scale", "contact_scale", "velocity_scale", "acceleration_scale", "joint_scale", "penetration_scale", "sliding_scale", "root_xy_scale", "stability_scale", "collision_scale", "collision_margin")


class RetargetSequence:

    def __init__(self, solver: RetargetingSolver, max_base_speed: float = 2 * np.pi, proximity_c: float = 0.0, contact_sigma: float = DEFAULT_CONTACT_SIGMA, stability_acceleration: float = DEFAULT_STABILITY_ACCELERATION):
        """Limit changes of the estimated torso orientation in radians per second."""
        if not np.isfinite(max_base_speed) or max_base_speed <= 0:
            raise ValueError("max_base_speed must be finite and positive")
        if not np.isfinite(proximity_c) or proximity_c < 0:
            raise ValueError("proximity_c must be finite and non-negative")
        if not np.isfinite(contact_sigma) or contact_sigma < 0:
            raise ValueError("contact_sigma must be finite and non-negative")
        if not np.isfinite(stability_acceleration) or stability_acceleration <= 0:
            raise ValueError("stability_acceleration must be finite and positive")
        self.stability_acceleration = stability_acceleration
        self.contact_sigma = contact_sigma
        self.proximity_c = proximity_c
        self.solver = solver
        self.max_base_speed = max_base_speed
    

    @staticmethod
    def is_valid(skeleton: Skeleton, connections: tuple[tuple[str, str], ...] = RETARGETING_CONNECTIONS) -> bool:
        for start, end in connections:
            segment = getattr(skeleton, end) - getattr(skeleton, start)
            if not np.isfinite(segment).all():
                return False

        return True
    

    def solve(self, timestamps_ms: np.ndarray, skeletons: list[Skeleton], foot_contact: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Track world pelvis XY from ExMR and stance anchors when contact data is supplied."""
        kin = self.solver.cost.kin
        model = kin.model
        connections = self.solver.cost.connections

        q = model.qpos0.copy()
        last_valid_ms = None
        q_prev_prev = None
        dt_prev = None
        n = len(timestamps_ms)

        if len(skeletons) != n or n == 0:
            raise ValueError("Expected one skeleton per timestamp")
        has_contacts = foot_contact is not None
        track_xy = self.solver.cost.sliding_scale > 0 and has_contacts
        if foot_contact is None:
            foot_contact = np.zeros((n, 2), dtype=bool)
        if foot_contact.shape != (n, 2) or foot_contact.dtype != np.bool_:
            raise ValueError(f"Expected boolean foot_contact of shape ({n}, 2)")
        contact_weights = compute_contact_weights(foot_contact, self.contact_sigma)
        if not np.isfinite(timestamps_ms).all() or np.any(np.diff(timestamps_ms) <= 0):
            raise ValueError("Expected finite, increasing timestamps")

        pelvis = np.array([s.PELVIS for s in skeletons], dtype=float)
        stability_weights = compute_stability_weights(pelvis, timestamps_ms, foot_contact, contact_weights, self.stability_acceleration)
        stability_support_masks = np.zeros((n, 2, 4), dtype=bool)

        q_ref = np.empty((n, model.nq))
        base_position = np.zeros((n, 3))
        base_quat = np.zeros((n, 4))
        base_quat[:, 0] = 1.0
        valid = np.zeros(n, dtype=bool)
        cost = np.full(n, np.nan)

        anchors = np.zeros((2, 2))
        foot_anchors = np.zeros((n, 2, 2))
        sliding_weights = np.zeros((n, 2))
        root_xy_targets = np.zeros((n, 2))
        locked = np.zeros(2, dtype=bool)
        root_xy = np.zeros(2)
        previous_pelvis_xy = None
        scale = self.solver.cost.robot_reference_height / self.solver.cost.human_reference_height

        for i, human_skeleton in enumerate(skeletons):
            contact = contact_weights[i]
            # Release even across a missing pose. Only accepted frames can start a lock.
            locked &= contact > UNLOCK_THRESHOLD
            q_ref[i] = q
            if i:
                base_position[i] = base_position[i - 1]
                base_quat[i] = base_quat[i - 1]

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

            target = transform_to_torso_frame(human_skeleton, rotation)
            weights, ground_weights = compute_proximity_weights(human_skeleton, self.proximity_c, connections)
            sliding = {}
            if track_xy:
                target_xy = root_xy.copy()
                if previous_pelvis_xy is not None:
                    target_xy += scale * (human_skeleton.PELVIS[:2] - previous_pelvis_xy)
                # Save the inputs to this solve, before acquiring any new locks.
                foot_anchors[i] = anchors
                sliding_weights[i] = contact * locked
                root_xy_targets[i] = target_xy
                sliding = dict(foot_anchors=foot_anchors[i], sliding_weights=sliding_weights[i], root_xy_target=root_xy_targets[i])

            q_prev = q if last_valid_ms is not None else None
            elapsed = (timestamps_ms[i] - last_valid_ms) / 1000.0 if last_valid_ms is not None else None
            frame = dict(world_skeleton=human_skeleton, rotation=rotation, ground_weights=ground_weights, contact_weights=contact, q_prev=q_prev, dt=elapsed, q_prev_prev=q_prev_prev, dt_prev=dt_prev, stability_weight=stability_weights[i], **sliding)
            candidate, root_height, candidate_xy, support_mask = self.solver.solve(q, target, weights, **frame)

            if not np.isfinite(candidate).all() or not np.isfinite(root_height) or not np.isfinite(candidate_xy).all():
                continue

            robot_skeleton = map_robotq_to_skeleton(candidate, kin)

            error = self.solver.cost.compute(robot_skeleton, target, weights, root_height=root_height, q=candidate, support_mask=support_mask, **frame)

            if np.isfinite(error):
                if support_mask is not None:
                    stability_support_masks[i] = support_mask
                root_xy = candidate_xy
                if track_xy:
                    new_contact = ~locked & (contact >= LOCK_THRESHOLD)
                    if new_contact.any():
                        foot_xy = self.solver.cost._foot_xy(get_foot_contact_points(kin), robot_skeleton.PELVIS, rotation)
                        anchors[new_contact] = foot_xy[new_contact] + root_xy
                        locked |= new_contact
                    previous_pelvis_xy = human_skeleton.PELVIS[:2].copy()

                q_prev_prev = q_prev
                dt_prev = elapsed
                last_valid_ms = timestamps_ms[i]
                q = candidate
                q_ref[i] = q
                base_position[i] = np.array([*root_xy, root_height]) - rotation @ robot_skeleton.PELVIS
                base_quat[i] = quat
                cost[i] = error
                valid[i] = True

        joint_names = [model.joint(int(j)).name for j in np.argsort(model.jnt_qposadr)]

        trajectory = {
            "timestamps_ms": timestamps_ms,
            "joint_names": np.array(joint_names),
            "q_ref": q_ref,
            "base_position": base_position,
            "base_quat": base_quat,
            "valid": valid,
            "cost": cost,
            "stability_weights": stability_weights,
            "stability_support_masks": stability_support_masks,
            "connections": np.asarray(connections),
            "proximity_c": np.asarray(self.proximity_c),
            "contact_sigma": np.asarray(self.contact_sigma),
            "q_rest": self.solver.cost.q_rest.copy(),
            **{name: np.asarray(getattr(self.solver.cost, name)) for name in COST_SCALES},
            "stability_margin_target": np.asarray(self.solver.cost.stability_margin),
            "stability_acceleration": np.asarray(self.stability_acceleration),
        }
        if track_xy:
            trajectory["foot_anchors"] = foot_anchors
            trajectory["sliding_weights"] = sliding_weights
            trajectory["root_xy_targets"] = root_xy_targets
        if has_contacts:
            trajectory["foot_contact"] = foot_contact.copy()
            trajectory["contact_weights"] = contact_weights
        return trajectory
    
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a reference joint trajectory from global ExMR poses.")
    parser.add_argument("input_path", type=Path, help="ExMR results.npz file")
    parser.add_argument("--iterations", type=int, default=300, help="Gradient steps per frame")
    parser.add_argument("--proximity-c", type=float, default=0.0, help="Proximity weighting coefficient in inverse metres (0 for uniform weights)")
    parser.add_argument("--contact-scale", type=float, default=DEFAULT_CONTACT_SCALE, help="Full-sole contact penalty (0 disables it)")
    parser.add_argument("--velocity-scale", type=float, default=DEFAULT_VELOCITY_SCALE, help="Joint velocity penalty (0 disables it)")
    parser.add_argument("--acceleration-scale", type=float, default=DEFAULT_ACCELERATION_SCALE, help="Joint acceleration penalty (0 disables it)")
    parser.add_argument("--joint-scale", type=float, default=DEFAULT_JOINT_SCALE, help="Penalty for deviations from the rest pose (0 disables it)")
    parser.add_argument("--penetration-scale", type=float, default=DEFAULT_PENETRATION_SCALE, help="Ground penetration penalty (0 disables it)")
    parser.add_argument("--collision-scale", type=float, default=LOCAL_COLLISION_SCALE, help="Local self-collision penalty in 1/m²")
    parser.add_argument("--collision-margin", type=float, default=DEFAULT_COLLISION_MARGIN, help="Desired self-clearance in metres")
    parser.add_argument("--sliding-scale", type=float, default=DEFAULT_SLIDING_SCALE, help="Support foot XY penalty (0 fixes pelvis XY at the origin)")
    parser.add_argument("--root-xy-scale", type=float, default=DEFAULT_ROOT_XY_SCALE, help="Weight for tracking ExMR pelvis displacement")
    parser.add_argument("--stability-scale", type=float, default=DEFAULT_STABILITY_SCALE, help="Static balance penalty (0 disables it)")
    parser.add_argument("--stability-margin", type=float, default=DEFAULT_STABILITY_MARGIN, help="Requested support margin in metres")
    parser.add_argument("--stability-acceleration", type=float, default=DEFAULT_STABILITY_ACCELERATION, help="Pelvis acceleration in m/s^2 that halves the motion weight")
    parser.add_argument("--contact-sigma", type=float, default=DEFAULT_CONTACT_SIGMA, help="Gaussian contact smoothing in frames (0 disables smoothing)")
    parser.add_argument("--output-dir", type=Path, default=Path("data/trajectories/exmr"), help="Directory for generated trajectories")
    parser.add_argument("--show-tpose", action="store_true", help="Compare reference poses and exit.")
    args = parser.parse_args()
    connections = COMPLETE_CONNECTIONS

    path = args.input_path
    if not path.is_file():
        raise FileNotFoundError(path)

    if path.suffix.lower() != ".npz":
        parser.error("Expected an ExMR results.npz file with global poses")

    try:
        timestamps, skeletons, foot_contact = load_exmr_sequence(path)
    except KeyError as exc:
        parser.error(f"Expected ExMR results.npz with global poses: {exc}")
    name = path.parent.name if path.stem == "results" else path.stem.removesuffix("_results")
    output_path = args.output_dir / f"{name or path.stem}.npz"

    valid_skeletons = [s for s in skeletons if RetargetSequence.is_valid(s, connections)]
    human_tpose = estimate_human_tpose(valid_skeletons)

    kinematics = MelmanKinematics(Path("assets/melman/melman_raw.xml"))

    robot_tpose = melman_tpose(kinematics)
    if args.show_tpose:
        from melman.visualization.skeleton_viewer import compare_tposes
        compare_tposes(human_tpose, robot_tpose)
        return

    cost = RetargetingCost(kinematics, robot_tpose, human_tpose, connections, contact_scale=args.contact_scale, velocity_scale=args.velocity_scale, acceleration_scale=args.acceleration_scale, joint_scale=args.joint_scale, penetration_scale=args.penetration_scale, sliding_scale=args.sliding_scale, root_xy_scale=args.root_xy_scale, stability_scale=args.stability_scale, stability_margin=args.stability_margin, collision_scale=args.collision_scale, collision_margin=args.collision_margin)
    print(f"Body edges: {len(connections)}, ground edges: {len(graph_point_names(connections))}")
    print(f"Proximity coefficient: {args.proximity_c}")
    print(f"Contact scale: {args.contact_scale}")
    print(f"Velocity scale: {args.velocity_scale}")
    print(f"Acceleration scale: {args.acceleration_scale}")
    print(f"Joint scale: {args.joint_scale}")
    print(f"Penetration scale: {args.penetration_scale}")

    print(f"Sliding scale: {args.sliding_scale}")
    print(f"Root XY scale: {args.root_xy_scale}")
    print(f"Stability scale: {args.stability_scale}, margin: {args.stability_margin} m, acceleration: {args.stability_acceleration} m/s^2")
    print(f"Contact sigma: {args.contact_sigma} frames")
    params = RetargetingSolverParams(iterations=args.iterations, rate=0.01)

    solver = RetargetingSolver(params, cost)

    sequence = RetargetSequence(solver, proximity_c=args.proximity_c, contact_sigma=args.contact_sigma, stability_acceleration=args.stability_acceleration)
    trajectory = sequence.solve(timestamps, skeletons, foot_contact)

    if output_path.resolve() == path.resolve():
        raise ValueError("Trajectory output would overwrite the input file")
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

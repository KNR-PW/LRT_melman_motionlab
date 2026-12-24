"""Refine an existing Melman trajectory against the original ExMR sequence."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from melman.pose.processing.torso_frame import transform_to_torso_frame
from melman.pose.skeleton.exmr_mapping import load_exmr_sequence
from melman.pose.skeleton.melman_mapping import get_foot_contact_points, map_robotq_to_skeleton, melman_tpose
from melman.pose.skeleton.reference_pose import estimate_human_tpose
from melman.pose.skeleton.skeleton import COMPLETE_CONNECTIONS, Skeleton
from melman.retargeting.contact_weights import DEFAULT_CONTACT_SIGMA, compute_contact_weights
from melman.retargeting.dynamic_stability_cost import DynamicParams
from melman.retargeting.collision_cost import DEFAULT_COLLISION_SCALE, check_collisions
from melman.retargeting.contact_refinement import RefinementParams, refine_contacts
from melman.retargeting.proximity_weights import compute_proximity_weights
from melman.retargeting.retarget_sequence import COST_SCALES, LOCK_THRESHOLD, UNLOCK_THRESHOLD, RetargetSequence
from melman.retargeting.retargeting_cost import DEFAULT_PRESERVATION_SCALE, DEFAULT_PRESERVATION_TOLERANCE, DEFAULT_STABILITY_MARGIN, RetargetingCost
from melman.retargeting.stability_weights import DEFAULT_STABILITY_ACCELERATION, compute_stability_weights
from melman.retargeting.trajectory_cost import TrajectoryCost
from melman.retargeting.trajectory_optimizer import TrajectoryOptimizer
from melman.robot.melman_kinematics import MelmanKinematics
from melman.stability.static_stability import DEFAULT_TOLERANCE, compute_support_mask, compute_support_polygon


def _restore_targets(data: dict, skeletons: list[Skeleton], rotations: np.ndarray, cost: RetargetingCost) -> None:
    """Replay the initial FK and lock hysteresis once for older NPZ archives."""
    n = len(skeletons)
    sliding_keys = ("foot_anchors", "sliding_weights", "root_xy_targets")
    restore_xy = cost.sliding_scale > 0 and not all(key in data for key in sliding_keys)
    # A disabled first pass saves all-false masks, even for standing poses.
    reactivate = cost.stability_scale > 0 and float(data.get("stability_scale", cost.stability_scale)) == 0
    restore_masks = "stability_support_masks" not in data or (reactivate and not data["stability_support_masks"].any())
    if not restore_xy and not restore_masks:
        return

    if restore_xy:
        data["foot_anchors"] = np.zeros((n, 2, 2))
        data["sliding_weights"] = np.zeros((n, 2))
        data["root_xy_targets"] = np.zeros((n, 2))
    if restore_masks:
        data["stability_support_masks"] = np.zeros((n, 2, 4), dtype=bool)

    locked = np.zeros(2, dtype=bool)
    anchors = np.zeros((2, 2))
    previous_xy = np.zeros(2)
    previous_human = None
    scale = cost.robot_reference_height / cost.human_reference_height
    for i, skeleton in enumerate(skeletons):
        contact = data["contact_weights"][i]
        locked &= contact > UNLOCK_THRESHOLD
        if not data["valid"][i]:
            continue

        robot = map_robotq_to_skeleton(data["q_ref"][i], cost.kin)
        base = data["base_position"][i]
        corners = get_foot_contact_points(cost.kin) @ rotations[i].T + base
        if restore_masks and data["stability_weights"][i] > 0 and corners[:, :, 2].min() >= -DEFAULT_TOLERANCE:
            mask = compute_support_mask(corners)
            if compute_support_polygon(corners[mask, :2]) is not None:
                data["stability_support_masks"][i] = mask

        if restore_xy:
            data["foot_anchors"][i] = anchors
            data["sliding_weights"][i] = contact * locked
            target = previous_xy.copy()
            if previous_human is not None:
                target += scale * (skeleton.PELVIS[:2] - previous_human)
            data["root_xy_targets"][i] = target
            new = ~locked & (contact >= LOCK_THRESHOLD)
            anchors[new] = corners[new, :, :2].mean(axis=1)
            locked |= new
            previous_xy = (base + rotations[i] @ robot.PELVIS)[:2]
            previous_human = skeleton.PELVIS[:2]


def prepare_trajectory(trajectory: dict, skeletons: list[Skeleton], foot_contact: np.ndarray, cost: RetargetingCost, proximity_c: float = 0.0, dynamic_params: DynamicParams | None = None) -> tuple[dict, TrajectoryCost]:
    """Freeze targets for this optimization. None frames split the temporal terms."""
    data = dict(trajectory)
    n = len(skeletons)
    model = cost.kin.model
    if data["timestamps_ms"].shape != (n,):
        raise ValueError("Expected one timestamp per ExMR pose")
    names = [model.joint(int(j)).name for j in np.argsort(model.jnt_qposadr)]
    if not np.array_equal(data["joint_names"], names):
        raise ValueError("Trajectory joint order does not match the Melman model")
    if data["valid"].shape != (n,) or data["valid"].dtype != np.bool_ or not data["valid"].any():
        raise ValueError("Expected a boolean valid mask with at least one valid frame")
    valid = data["valid"]
    for key, width in (("q_ref", model.nq), ("base_position", 3), ("base_quat", 4)):
        if data[key].shape != (n, width) or not np.isfinite(data[key][valid]).all():
            raise ValueError(f"Expected finite {key} of shape ({n}, {width}) on valid frames")
    if foot_contact.shape != (n, 2) or foot_contact.dtype != np.bool_:
        raise ValueError("Expected boolean ExMR contacts of shape (N, 2)")
    if "foot_contact" in data and not np.array_equal(foot_contact, data["foot_contact"]):
        raise ValueError("Trajectory and ExMR contacts disagree")
    data["foot_contact"] = foot_contact
    if "contact_weights" not in data:
        data["contact_weights"] = compute_contact_weights(foot_contact, float(data.get("contact_sigma", DEFAULT_CONTACT_SIGMA)))
    if "stability_weights" not in data:
        pelvis = np.array([s.PELVIS for s in skeletons])
        acceleration = float(data.get("stability_acceleration", DEFAULT_STABILITY_ACCELERATION))
        data["stability_weights"] = compute_stability_weights(pelvis, data["timestamps_ms"], foot_contact, data["contact_weights"], acceleration)
    for key, shape in (("contact_weights", (n, 2)), ("stability_weights", (n,))):
        array = data[key]
        if array.shape != shape or not np.all((array >= 0) & (array <= 1)):
            raise ValueError(f"Expected {key} of shape {shape} in [0, 1]")

    rotations = np.zeros((n, 3, 3))
    for i in np.flatnonzero(valid):
        quat = data["base_quat"][i]
        norm = np.linalg.norm(quat)
        if norm < 1e-8:
            raise ValueError(f"Invalid base quaternion in frame {i}")
        mujoco.mju_quat2Mat(rotations[i].ravel(), quat / norm)

    _restore_targets(data, skeletons, rotations, cost)
    masks = data["stability_support_masks"]
    if masks.shape != (n, 2, 4) or masks.dtype != np.bool_:
        raise ValueError("Expected boolean stability_support_masks of shape (N, 2, 4)")
    if "support_weights" in data:
        support = data["support_weights"]
        if support.shape != masks.shape or not np.all((support >= 0) & (support <= 1)) or support[~masks].any():
            raise ValueError("Expected support_weights in [0, 1] only on selected corners")
    if cost.sliding_scale > 0:
        for key, shape in (("foot_anchors", (n, 2, 2)), ("sliding_weights", (n, 2)), ("root_xy_targets", (n, 2))):
            if data[key].shape != shape or not np.isfinite(data[key][valid]).all():
                raise ValueError(f"Expected finite {key} of shape {shape} on valid frames")
        sliding = data["sliding_weights"][valid]
        if np.any((sliding < 0) | (sliding > 1)):
            raise ValueError("Expected sliding weights in [0, 1]")

    frames = [None] * n
    for i in np.flatnonzero(valid):
        world = skeletons[i]
        weights, ground = compute_proximity_weights(world, proximity_c, cost.connections)
        frame = dict(
            human_skeleton=transform_to_torso_frame(world, rotations[i]),
            weights=weights,
            world_skeleton=world,
            rotation=rotations[i],
            ground_weights=ground,
            contact_weights=data["contact_weights"][i],
            stability_weight=data["stability_weights"][i],
            support_mask=masks[i] if masks[i].any() else None,
        )
        if "support_weights" in data:
            frame["support_weights"] = support[i]
        if cost.sliding_scale > 0:
            frame.update(foot_anchors=data["foot_anchors"][i], sliding_weights=data["sliding_weights"][i], root_xy_target=data["root_xy_targets"][i])
        frames[i] = frame
    return data, TrajectoryCost(cost, data["timestamps_ms"], frames, data, dynamic_params)


def save_reference(output: Path, trajectory: dict, cost: RetargetingCost) -> None:
    """Do not publish an intersecting reference just because the solver stopped."""
    if cost.collision is not None:
        report = check_collisions(cost.kin.mj_model_path, trajectory)
        print(f"Self-collisions: {report['collision_samples']} / {report['collision_samples_checked']} samples")
        if report["collision_samples"]:
            raise RuntimeError(f"Reference rejected: {report['worst_collision_pair']} at {report['worst_collision_time_ms']:.2f} ms, penetration {report['max_self_penetration_mm']:.3f} mm")
    else:
        report = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **{**trajectory, **report})


def save_refinement(output: Path, data: dict, objective: TrajectoryCost, params: RefinementParams, proximity: float) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    folder = output.parent / (output.stem + "_rounds")
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / "round_0.npz", **data)
    cost = objective.cost
    metadata = {key: np.asarray(getattr(cost, key)) for key in COST_SCALES}
    if objective.dynamic:
        metadata.update({key: np.asarray(value) for key, value in asdict(objective.dynamic.params).items()})
        metadata.update(preservation_scale=np.asarray(cost.preservation_scale), preservation_tolerance=np.asarray(cost.preservation_tolerance))
    metadata.update(connections=np.asarray(cost.connections), q_rest=cost.q_rest, proximity_c=np.asarray(proximity),
                    stability_margin_target=np.asarray(cost.stability_margin))

    def save_round(current, row):
        np.savez_compressed(folder / f"round_{row['round']}.npz", **{**current, **metadata})
        print(f"Round {row['round']}: {row['initial_cost']:.6f} -> {row['final_cost']:.6f}, changed frames: {row['changed_frames']}, lost support feet: {row['lost_foot_frames']}, converged: {row['converged']}", flush=True)

    best, history = refine_contacts(data, objective, params, save_round)
    if int(best["refinement_round"]) > 0:
        best.update(metadata)
    with (folder / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[-1].keys())
        writer.writeheader()
        writer.writerows(history)
    save_reference(output, best, cost)
    print(f"Selected round {int(best['refinement_round'])}, saved to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize the complete joint trajectory with L-BFGS-B.")
    parser.add_argument("trajectory_path", type=Path)
    parser.add_argument("--exmr-path", type=Path, required=True, help="Original global ExMR poses")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-iterations", type=int, help="Initial pass limit (100, or 50 with refinement)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refine-contacts", action="store_true", help="Follow the initial global solve with contact refinement")
    mode.add_argument("--refine-only", action="store_true", help="Start refinement from an already optimized NPZ")
    parser.add_argument("--refinement-rounds", type=int, default=3)
    parser.add_argument("--refinement-iterations", type=int, default=25)
    parser.add_argument("--contact-on-threshold", type=float, default=0.003)
    parser.add_argument("--contact-off-threshold", type=float, default=0.007)
    parser.add_argument("--support-sigma", type=float, default=0.005)
    parser.add_argument("--preservation-scale", type=float)
    parser.add_argument("--preservation-tolerance", type=float)
    parser.add_argument("--dynamic", action="store_true", help="Optimize pelvis XYZ and joint angles with whole-body dynamics")
    for key, default in asdict(DynamicParams()).items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(default), default=default, help=f"Dynamic optimization only (default {default})")
    parser.add_argument("--proximity-c", type=float, help="Override the saved proximity coefficient")
    for key in COST_SCALES:
        parser.add_argument("--" + key.replace("_", "-"), type=float, help=f"Override the saved {key}")
    # L-BFGS-B can handle a much stiffer penalty than local fixed-step descent.
    parser.set_defaults(collision_scale=DEFAULT_COLLISION_SCALE)
    args = parser.parse_args()
    refining = args.refine_contacts or args.refine_only
    folder = args.output_dir or Path("data/trajectories/refined" if refining else "data/trajectories/optimized")
    if args.dynamic and args.output_dir is None:
        folder = Path("data/trajectories/dynamic")
    output = folder / args.trajectory_path.name
    params = RefinementParams(args.refinement_rounds, args.refinement_iterations, args.contact_on_threshold, args.contact_off_threshold, args.support_sigma)
    if output.resolve() in (args.trajectory_path.resolve(), args.exmr_path.resolve()):
        parser.error("Choose an output directory separate from the input")

    with np.load(args.trajectory_path, allow_pickle=False) as archive:
        trajectory = dict(archive)
    times, skeletons, contacts = load_exmr_sequence(args.exmr_path)
    saved = trajectory["timestamps_ms"]
    if times.shape != saved.shape or not np.allclose(times, saved, atol=1e-3, rtol=0):
        parser.error("ExMR timestamps do not match the trajectory")

    connections = tuple(map(tuple, trajectory.get("connections", COMPLETE_CONNECTIONS)))
    human_tpose = estimate_human_tpose([s for s in skeletons if RetargetSequence.is_valid(s, connections)])
    kin = MelmanKinematics(Path("assets/melman/melman_raw.xml"))
    scales = {key: float(trajectory[key]) for key in COST_SCALES if key in trajectory}
    for key, default in (("preservation_scale", DEFAULT_PRESERVATION_SCALE), ("preservation_tolerance", DEFAULT_PRESERVATION_TOLERANCE)):
        value = getattr(args, key)
        scales[key] = float(trajectory.get(key, default)) if value is None else value
    for key in COST_SCALES:
        if getattr(args, key) is not None:
            scales[key] = getattr(args, key)
    if "connections" not in trajectory or any(key not in scales for key in COST_SCALES if key != "collision_margin"):
        print("Legacy NPZ: reconstructing missing targets and using defaults for missing settings.")
    margin = float(trajectory.get("stability_margin_target", DEFAULT_STABILITY_MARGIN))
    cost = RetargetingCost(kin, melman_tpose(kin), human_tpose, connections, q_rest=trajectory.get("q_rest"), stability_margin=margin, **scales)
    proximity = float(trajectory.get("proximity_c", 0.0)) if args.proximity_c is None else args.proximity_c
    dynamics = DynamicParams(**{key: getattr(args, key) for key in asdict(DynamicParams())}) if args.dynamic else None
    data, objective = prepare_trajectory(trajectory, skeletons, contacts, cost, proximity, dynamics)
    if args.refine_only:
        save_refinement(output, data, objective, params, proximity)
        return
    limit = args.max_iterations if args.max_iterations is not None else (50 if refining else 100)
    optimizer = TrajectoryOptimizer(objective, limit)
    print(f"Optimizing {objective.valid.sum()} frames, {objective.shape[1]} variables per pose", flush=True)
    Q, result = optimizer.optimize(objective.dynamic.initial if objective.dynamic else data["q_ref"])
    print(f"{result.message} ({result.nit} iterations, {result.nfev} evaluations)")
    if not result.success and result.status != 1:
        raise RuntimeError(f"L-BFGS-B failed: {result.message}")
    if not result.success:
        print("Iteration or evaluation limit reached. Saving the accepted iterate without claiming convergence.")

    optimized = objective.rebuild_trajectory(data, Q)
    final_cost = float(optimized["cost"][objective.valid].sum())
    if final_cost > result.initial_cost + 1e-9 * max(1.0, abs(result.initial_cost)):
        raise RuntimeError("The final objective increased. Output was not saved.")
    optimized.update({key: np.asarray(getattr(cost, key)) for key in COST_SCALES})
    if objective.dynamic:
        optimized.update({key: np.asarray(value) for key, value in asdict(dynamics).items()})
    if objective.dynamic or "support_weights" in optimized:
        optimized.update(preservation_scale=np.asarray(cost.preservation_scale), preservation_tolerance=np.asarray(cost.preservation_tolerance))
    optimized.update(
        connections=np.asarray(connections), q_rest=cost.q_rest, proximity_c=np.asarray(proximity),
        stability_margin_target=np.asarray(margin), optimization_converged=np.asarray(result.success),
        optimization_evaluations=np.asarray(result.nfev), optimization_message=np.asarray(result.message),
        optimization_iterations=np.asarray(result.nit), optimization_initial_cost=np.asarray(result.initial_cost),
        optimization_final_cost=np.asarray(final_cost),
    )
    if args.refine_contacts:
        save_refinement(output, optimized, objective, params, proximity)
        return
    save_reference(output, optimized, cost)
    print(f"Total cost {result.initial_cost:.6f} -> {final_cost:.6f}")
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()

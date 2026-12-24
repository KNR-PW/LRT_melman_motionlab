"""Track a saved reference motion with joint torque PD in MuJoCo."""

import argparse
import time
from pathlib import Path

import numpy as np

from melman.control.pd_controller import PDController
from melman.control.reference_motion import ReferenceMotion
from melman.sim.simulation import Simulation
from melman.sim.simulation_model import ARM_JOINTS, SimulationModel
from melman.sim.standing import MODEL_PATH, standing_controller


STABILIZATION_TIME = 1.0
TRANSITION_TIME = 2.0
RAMP_TIME = 0.5
MAX_TRUNK_TILT = np.deg2rad(60.0)
MIN_TRUNK_HEIGHT = 0.22

ELBOW_JOINTS = ("LFAy", "RFAy")
JOINT_GROUPS = {"elbows": ELBOW_JOINTS, "arms": ARM_JOINTS, "full": None}


def compute_transition(q_start: np.ndarray, q_end: np.ndarray, time: float, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate between stationary poses using quintic smoothstep."""
    if duration <= 0 or not np.isfinite(duration):
        raise ValueError("Transition duration must be positive and finite")
    u = np.clip(time / duration, 0.0, 1.0)
    s = 10 * u**3 - 15 * u**4 + 6 * u**5
    ds = (30 * u**2 - 60 * u**3 + 30 * u**4) / duration
    return q_start + s * (q_end - q_start), ds * (q_end - q_start)


def compute_motion_time(time: float, duration: float, ramp_time: float) -> tuple[float, float]:
    """Return reference time and its derivative, including acceleration and braking."""
    if duration <= 0 or ramp_time < 0 or not np.isfinite(duration) or not np.isfinite(ramp_time):
        raise ValueError("Expected positive duration and non-negative ramp time")
    ramp = min(ramp_time, duration)
    total_time = duration + ramp
    if time <= 0.0:
        return 0.0, 0.0
    if time >= total_time:
        return duration, 0.0
    if ramp <= time <= duration:
        return time - 0.5 * ramp, 1.0

    # Integrate the cubic playback speed, mirrored for braking.
    u = (time if time < ramp else total_time - time) / ramp
    offset = ramp * (u**3 - 0.5 * u**4)
    speed = 3 * u**2 - 2 * u**3
    return (offset if time < ramp else duration - offset), speed


def run_motion_tracking(simulation: Simulation, controller: PDController, motion: ReferenceMotion, active_joints: tuple[str, ...] | None = None, viewer=None, playback_rate: float | None = 1.0, velocity_scale: float = 0.8, initialization: str = "standing", start_time: float = 0.0) -> dict[str, np.ndarray]:
    """Track from standing or start directly at a full-body state in source seconds."""
    model = simulation.model
    data = simulation.data
    joint_names = simulation.scene.joint_names
    if motion.joint_names != joint_names:
        raise ValueError("Reference joint order does not match the simulation")
    if active_joints is None:
        active_joints = joint_names
    if not active_joints or not set(active_joints).issubset(joint_names):
        raise ValueError("Invalid active joints")
    active_mask = np.isin(joint_names, active_joints)
    if initialization not in ("standing", "reference"):
        raise ValueError("Invalid initialization mode")
    if not 0 <= start_time < motion.duration or (initialization == "standing" and start_time != 0):
        raise ValueError("Invalid reference start time")
    if initialization == "reference" and not active_mask.all():
        raise ValueError("Reference initialization requires full-body tracking")
    automatic = playback_rate is None
    if automatic:
        playback_rate = motion.compute_playback_rate(simulation.scene.velocity_limits, active_mask, velocity_scale)
    if not 0 < playback_rate <= 1:
        raise ValueError("playback_rate must be in (0, 1]")

    dt = model.opt.timestep
    playback_duration = (motion.duration - start_time) / playback_rate
    if initialization == "reference":
        height_correction = simulation.reset_from_motion(motion, start_time, playback_rate)
        tracking_start = 0.0
        ramp = 0.0
    else:
        q_standing = simulation.reset()
        dq_standing = np.zeros_like(q_standing)
        q_initial = np.where(active_mask, motion.sample(0.0)[0], q_standing)
        height_correction = 0.0
        tracking_start = round(STABILIZATION_TIME + TRANSITION_TIME, 12)
        ramp = min(RAMP_TIME, playback_duration)
    total_time = tracking_start + playback_duration + ramp
    # Avoid an extra step when an exact multiple rounds to e.g. 160.00000000000003.
    num_steps = max(1, int(np.ceil(round(total_time / dt, 9))))

    results = {
        "time": np.zeros(num_steps),
        "motion_time": np.zeros(num_steps),
        "q_ref": np.zeros((num_steps, model.nu)),
        "q_actual": np.zeros((num_steps, model.nu)),
        "dq_ref": np.zeros((num_steps, model.nu)),
        "dq_actual": np.zeros((num_steps, model.nu)),
        "requested_torques": np.zeros((num_steps, model.nu)),
        "torques": np.zeros((num_steps, model.nu)),
        "base_position": np.zeros((num_steps, 3)),
        "base_quat": np.zeros((num_steps, 4)),
        "base_linear_velocity": np.zeros((num_steps, 3)),
        "base_angular_velocity": np.zeros((num_steps, 3)),
        "foot_forces": np.zeros((num_steps, 2)),
        "trunk_tilt": np.zeros(num_steps),
        "trunk_height": np.zeros(num_steps),
        "self_penetration": np.zeros(num_steps),
    }

    trunk = data.body("Trunk")
    ground = model.geom("ground").id
    wall_start = time.perf_counter()
    fallen = interrupted = False

    for step in range(num_steps):
        # Use the step index to avoid accumulating clock drift at phase boundaries.
        t = step * dt
        motion_time = 0.0
        if initialization == "reference":
            # Start at the reference speed, including the very first PD target.
            motion_time = min(start_time + t * playback_rate, motion.duration)
            q_ref, dq_ref = motion.sample(motion_time)
            dq_ref = dq_ref * playback_rate
        elif t < STABILIZATION_TIME:
            q_ref, dq_ref = q_standing, dq_standing
        elif t < tracking_start:
            q_ref, dq_ref = compute_transition(q_standing, q_initial, t - STABILIZATION_TIME, TRANSITION_TIME)
        else:
            playback_time, speed = compute_motion_time(t - tracking_start, playback_duration, ramp)
            motion_time = min(playback_time * playback_rate, motion.duration)
            q_ref, dq_ref = motion.sample(motion_time)
            q_ref = np.where(active_mask, q_ref, q_standing)
            dq_ref = np.where(active_mask, dq_ref * speed * playback_rate, 0.0)

        torques = controller.compute(data, q_ref, dq_ref)
        results["time"][step] = t
        results["motion_time"][step] = motion_time
        results["q_ref"][step] = q_ref
        results["dq_ref"][step] = dq_ref
        results["q_actual"][step] = data.qpos[controller.qpos_indices]
        results["dq_actual"][step] = data.qvel[controller.qvel_indices]
        results["requested_torques"][step] = torques
        results["base_position"][step] = data.qpos[:3]
        results["base_quat"][step] = data.qpos[3:7]
        results["base_linear_velocity"][step] = data.qvel[:3]
        results["base_angular_velocity"][step] = data.qvel[3:6]

        simulation.step(torques)
        results["torques"][step] = data.actuator_force
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or abs(data.time - (step + 1) * dt) > dt / 2:
            raise RuntimeError(f"Invalid simulation state or clock reset at step {step}")

        results["foot_forces"][step] = simulation.get_foot_contact_forces()
        results["trunk_tilt"][step] = np.arccos(np.clip(trunk.xmat[8], -1, 1))
        results["trunk_height"][step] = trunk.xpos[2]
        for contact in data.contact:
            if ground not in contact.geom:
                results["self_penetration"][step] = max(results["self_penetration"][step], -contact.dist)

        if results["trunk_tilt"][step] > MAX_TRUNK_TILT or trunk.xpos[2] < MIN_TRUNK_HEIGHT:
            fallen = True
            break

        if viewer is not None and step % max(1, round(1 / (60 * dt))) == 0:
            if not viewer.is_running():
                interrupted = True
                break
            viewer.sync()
            time.sleep(max(0.0, wall_start + data.time - time.perf_counter()))

    results = {key: value[:step + 1] for key, value in results.items()}
    results["active_mask"] = active_mask
    results["joint_names"] = np.asarray(joint_names)
    results["fallen"] = np.asarray(fallen)
    results["interrupted"] = np.asarray(interrupted)
    results["duration"] = np.asarray(motion.duration)
    results["initialization"] = np.asarray(initialization)
    results["start_time"] = np.asarray(start_time)
    results["height_correction"] = np.asarray(height_correction)
    results["survival_time"] = np.asarray((step + 1) * dt)
    results["tracking_time"] = np.asarray(max(0.0, (step + 1) * dt - tracking_start))
    results["playback_duration"] = np.asarray(playback_duration)
    results["playback_rate"] = np.asarray(playback_rate)
    results["auto_retime"] = np.asarray(automatic)
    results["velocity_scale"] = np.asarray(velocity_scale if automatic else np.nan)
    results["peak_reference_velocities"] = motion.compute_peak_velocities()
    results["tracking_start"] = np.asarray(tracking_start)
    results["torque_limits"] = model.actuator_ctrlrange.copy()
    results["velocity_limits"] = simulation.scene.velocity_limits.copy()
    final_playback_time, _ = compute_motion_time((step + 1) * dt - tracking_start, playback_duration, ramp)
    final_motion_time = start_time + final_playback_time * playback_rate if fallen or interrupted else motion.duration
    results["final_motion_time"] = np.asarray(min(final_motion_time, motion.duration))
    return results


def compute_tracking_metrics(results: dict[str, np.ndarray]) -> dict[str, float]:
    """Measure active-joint errors and all-motor saturation during tracking only."""
    tracking = results["time"] >= results["tracking_start"]
    active = results["active_mask"]
    start = float(results.get("start_time", 0.0))
    metrics = {
        "completion_percent": 100.0 * ((float(results["final_motion_time"]) - start) / (float(results["duration"]) - start)),
        "max_trunk_tilt_deg": float(np.rad2deg(np.max(results["trunk_tilt"]))),
        "peak_torque_nm": float(np.max(np.abs(results["torques"]))),
        "max_self_penetration_mm": float(np.max(results["self_penetration"]) * 1000),
        "position_rmse_deg": np.nan,
        "velocity_rmse_rad_s": np.nan,
        "saturation_percent": np.nan,
        "torque_speed_limited_percent": np.nan,
        "torque_rmse_nm": np.nan,
        "velocity_limit_percent": np.nan,
    }
    if tracking.any():
        position_error = (results["q_ref"][tracking] - results["q_actual"][tracking])[:, active]
        velocity_error = (results["dq_ref"][tracking] - results["dq_actual"][tracking])[:, active]
        requested = results["requested_torques"][tracking]
        applied = results["torques"][tracking]
        limits = results["torque_limits"]
        saturated = (requested <= limits[:, 0] + 1e-8) | (requested >= limits[:, 1] - 1e-8)
        torque_error = requested - applied
        exceeded = np.abs(results["dq_actual"][tracking]) > results["velocity_limits"]
        metrics["position_rmse_deg"] = float(np.rad2deg(np.sqrt(np.mean(position_error**2))))
        metrics["velocity_rmse_rad_s"] = float(np.sqrt(np.mean(velocity_error**2)))
        metrics["saturation_percent"] = float(100.0 * np.mean(saturated))
        metrics["torque_speed_limited_percent"] = float(100.0 * np.mean(np.abs(torque_error) > 1e-8))
        metrics["torque_rmse_nm"] = float(np.sqrt(np.mean(torque_error**2)))
        metrics["velocity_limit_percent"] = float(100.0 * np.mean(exceeded.any(axis=1)))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory_path", type=Path)
    parser.add_argument("--joints", choices=JOINT_GROUPS, default="elbows")
    parser.add_argument("--initialization", choices=("standing", "reference"), default="standing")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--start-time", type=float, help="Start in source seconds before retiming")
    start.add_argument("--start-frame", type=int, help="Zero-based source frame to start tracking")
    retiming = parser.add_mutually_exclusive_group()
    retiming.add_argument("--playback-rate", type=float, default=1.0, help="Uniform playback rate in (0, 1] (default 1)")
    retiming.add_argument("--auto-retime", action="store_true", help="Limit peak reference speeds of active joints")
    parser.add_argument("--velocity-scale", type=float, help="Fraction of nominal speed for --auto-retime (default 0.8)")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("data/tracking"))
    args = parser.parse_args()
    if args.initialization == "reference" and args.joints != "full":
        parser.error("--initialization reference requires --joints full")
    if args.initialization == "standing" and (args.start_frame is not None or args.start_time is not None):
        parser.error("Use --initialization reference with --start-time or --start-frame")
    if not 0 < args.playback_rate <= 1:
        parser.error("--playback-rate must be in (0, 1]")
    if args.velocity_scale is not None and (not args.auto_retime or not 0 < args.velocity_scale <= 1):
        parser.error("--velocity-scale requires --auto-retime and a value in (0, 1]")
    rate = None if args.auto_retime else args.playback_rate
    scale = args.velocity_scale if args.velocity_scale is not None else 0.8
    scene = SimulationModel(MODEL_PATH)
    simulation = Simulation(scene)
    controller = standing_controller(scene)
    motion = ReferenceMotion(args.trajectory_path, scene.joint_names)
    active_joints = JOINT_GROUPS[args.joints]
    start_time = args.start_time if args.start_time is not None else 0.0
    suffix = ""
    if args.initialization == "reference":
        if motion.base_position is None:
            parser.error("Reference initialization requires base_position and base_quat")
        if args.start_frame is not None:
            if not 0 <= args.start_frame < len(motion.timestamps) - 1:
                parser.error("--start-frame must be a non-negative index before the final frame")
            start_time = float(motion.timestamps[args.start_frame])
        if not 0 <= start_time < motion.duration:
            parser.error(f"--start-time must be in [0, {motion.duration})")
        suffix = f"_reference_{start_time}s"
    output_path = args.output_dir / f"{args.trajectory_path.stem}_{args.joints}{suffix}.npz"
    if output_path.resolve() == args.trajectory_path.resolve():
        parser.error("Tracking output would overwrite the reference trajectory")
    options = dict(playback_rate=rate, velocity_scale=scale, initialization=args.initialization, start_time=start_time)

    if args.visualize:
        from mujoco.viewer import launch_passive

        with launch_passive(scene.model, simulation.data, show_left_ui=False, show_right_ui=False) as viewer:
            viewer.cam.lookat[:] = [0, 0, 0.27]
            if args.initialization == "reference":
                viewer.cam.lookat[:2] = motion.sample_base(start_time)[0][:2]
            viewer.cam.distance = 1.15
            viewer.cam.azimuth = 145
            viewer.cam.elevation = -12
            results = run_motion_tracking(simulation, controller, motion, active_joints, viewer, **options)
    else:
        results = run_motion_tracking(simulation, controller, motion, active_joints, **options)

    metrics = compute_tracking_metrics(results)
    print(f"Motion: {args.trajectory_path.stem}, joints: {args.joints}")
    print(f"Initialization: {args.initialization}, source time: {start_time:.6f} s, sole lift: {results['height_correction'] * 1000:.3f} mm")
    print(f"Simulation: {results['survival_time']:.3f} s, tracking: {results['tracking_time']:.3f} s")
    print(f"Playback rate: {results['playback_rate']:.4f}x, duration before ramps: {results['playback_duration']:.3f} s")
    print(f"Fallen: {bool(results['fallen'])}, interrupted: {bool(results['interrupted'])}")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **results, **metrics)
    print(f"Tracking results saved to {output_path}")


if __name__ == "__main__":
    main()

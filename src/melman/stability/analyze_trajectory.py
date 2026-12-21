"""Replay saved Melman poses for static and optional dynamic balance diagnostics."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from melman.pose.skeleton.exmr_mapping import load_exmr_sequence
from melman.robot.floating_base import load_floating_model
from melman.stability.dynamic_stability import (
    DEFAULT_WINDOW_LENGTH,
    analyze_dynamic_stability,
)
from melman.stability.static_stability import (
    DEFAULT_TOLERANCE,
    analyze_static_stability,
    compute_center_of_mass,
    compute_foot_contact_points,
    compute_support_mask,
    evaluate_support,
)

# Optional offline comparisons against ExMR. Playback always uses geometric support.
SUPPORT_MODES = ("geometric", "expected", "combined")


def _validate_trajectory(model: mujoco.MjModel, trajectory: dict, foot_contact: np.ndarray | None) -> None:
    timestamps = trajectory["timestamps_ms"]
    if timestamps.ndim != 1 or not timestamps.size or not np.isfinite(timestamps).all() or np.any(timestamps[1:] <= timestamps[:-1]):
        raise ValueError("Expected finite, strictly increasing timestamps_ms")
    n = len(timestamps)
    if model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE or not np.all(model.jnt_type[1:] == mujoco.mjtJoint.mjJNT_HINGE):
        raise ValueError("Expected a floating base followed by hinge joints")
    names = [model.joint(i).name for i in range(1, model.njnt)]
    if not np.array_equal(trajectory["joint_names"], names):
        raise ValueError("Trajectory joint order does not match the model")
    for key, shape in (("q_ref", (n, model.nq - 7)), ("base_position", (n, 3)), ("base_quat", (n, 4)), ("valid", (n,))):
        if trajectory[key].shape != shape:
            raise ValueError(f"Expected {key} of shape {shape}")
    if trajectory["valid"].dtype != np.bool_:
        raise ValueError("Expected boolean valid mask")
    if foot_contact is not None and (foot_contact.shape != (n, 2) or foot_contact.dtype != np.bool_):
        raise ValueError(f"Expected boolean foot_contact of shape ({n}, 2)")


def analyze_trajectory(model: mujoco.MjModel, trajectory: dict, foot_contact: np.ndarray | None = None, tolerance: float = DEFAULT_TOLERANCE, mode: str = "geometric", dynamic: bool = False, window_length: int = DEFAULT_WINDOW_LENGTH) -> dict[str, np.ndarray]:
    """Keep the original frame indices, including missing poses and unsupported frames."""
    if foot_contact is None:
        foot_contact = trajectory.get("foot_contact")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and non-negative")
    if mode not in SUPPORT_MODES:
        raise ValueError(f"Unknown support mode: {mode}")
    if mode != "geometric" and foot_contact is None:
        raise ValueError(f"{mode} mode requires foot_contact from the trajectory or --exmr-path")
    _validate_trajectory(model, trajectory, foot_contact)
    data = mujoco.MjData(model)
    timestamps = trajectory["timestamps_ms"]
    n = len(timestamps)
    results = {
        "timestamps_ms": timestamps.copy(),
        "mode": np.asarray(mode),
        "tolerance": np.asarray(tolerance),
        "com": np.full((n, 3), np.nan),
        "stability_margin": np.full(n, np.nan),
        "max_penetration": np.full(n, np.nan),
        "contact_points": np.full((n, 2, 4, 3), np.nan),
        "support_mask": np.zeros((n, 2, 4), dtype=bool),
        "support_area": np.full(n, np.nan),
        "support_polygon": np.full((n, 8, 2), np.nan),
        "polygon_size": np.zeros(n, dtype=int),
        "status": np.full(n, "INVALID", dtype="U24"),
    }
    if foot_contact is not None:
        results["foot_contact"] = foot_contact.copy()

    for i in np.flatnonzero(trajectory["valid"]):
        quat = trajectory["base_quat"][i]
        norm = np.linalg.norm(quat)
        if not np.isfinite(norm) or norm < 1e-8:
            continue
        data.qpos[:3] = trajectory["base_position"][i]
        data.qpos[3:7] = quat / norm
        data.qpos[7:] = trajectory["q_ref"][i]
        if not np.isfinite(data.qpos).all():
            continue
        mujoco.mj_forward(model, data)
        contact = foot_contact[i] if foot_contact is not None else None
        if mode == "geometric":
            frame = analyze_static_stability(model, data, contact, tolerance)
        else:
            corners = compute_foot_contact_points(data)
            mask = np.broadcast_to(contact[:, None], (2, 4))
            if mode == "combined":
                mask = mask & compute_support_mask(corners, tolerance)
            frame = evaluate_support(compute_center_of_mass(model, data), corners, mask, contact, tolerance)
        for key in ("com", "stability_margin", "max_penetration", "contact_points", "support_mask", "support_area", "status"):
            results[key][i] = frame[key]
        vertices = frame["support_polygon"]
        results["polygon_size"][i] = len(vertices)
        results["support_polygon"][i, :len(vertices)] = vertices

    results["support_count"] = results["support_mask"].sum(axis=(1, 2))
    results["assessable"] = np.isin(results["status"], ["INSIDE", "OUTSIDE"])
    if dynamic:
        results.update(analyze_dynamic_stability(model, trajectory, results, window_length))
    return results


def print_stability_summary(results: dict[str, np.ndarray]) -> None:
    status = results["status"]
    valid = status != "INVALID"
    assessable = results["assessable"]
    print(f"Frames: {len(status)}, valid poses: {valid.sum()}, assessable: {assessable.sum()}")
    for label, count in zip(*np.unique(status, return_counts=True)):
        print(f"  {label}: {count}")
    left, right = results["support_mask"].any(axis=2).T
    print(f"Support by selected points: left only {(left & ~right).sum()}, right only {(right & ~left).sum()}, both {(left & right).sum()}")
    if valid.any():
        print(f"Maximum penetration: {results['max_penetration'][valid].max() * 1000:.2f} mm")
    if not assessable.any():
        print("No reliable polygon margins")
        return
    margins = results["stability_margin"][assessable] * 1000
    worst = np.flatnonzero(assessable)[margins.argmin()]
    print(f"Margin (mm): mean {margins.mean():.2f}, median {np.median(margins):.2f}, min {margins.min():.2f}, max {margins.max():.2f}")
    print(f"Worst frame (zero-based): {worst} at {results['timestamps_ms'][worst]:.1f} ms")
    print(f"Mean support area: {results['support_area'][assessable].mean() * 10000:.2f} cm^2")


def print_dynamic_summary(results: dict[str, np.ndarray]) -> None:
    status = results["dynamic_status"]
    ok = results["dynamic_assessable"]
    print(f"Dynamic analysis, window {int(results['window_length'])}, mass {float(results['robot_mass']):.3f} kg, minimum Fz {float(results['min_force']):.2f} N")
    for label, count in zip(*np.unique(status, return_counts=True)):
        print(f"  {label}: {count}")
    if "foot_contact" in results:
        expected = ~results["foot_contact"].any(axis=1)
        mismatch = (expected != results["airborne"]) & (results["status"] != "INVALID")
        print(f"ExMR vs geometric flight disagreements: {mismatch.sum()}")
    force = results["required_ground_force"][:, 2]
    if np.isfinite(force).any():
        print(f"Required vertical force across all phases (N): min {np.nanmin(force):.2f}, mean {np.nanmean(force):.2f}, max {np.nanmax(force):.2f}")
        print(f"Peak CoM acceleration (m/s^2): {np.nanmax(np.linalg.norm(results['com_acceleration'], axis=1)):.2f}")
    flight = results["flight_assessable"]
    if flight.any():
        force_error = np.median(results["flight_force_error"][flight])
        moment_error = np.median(results["flight_moment_error"][flight])
        print(f"Free flight, {flight.sum()} interior samples, median residuals: {force_error:.2f} N, {moment_error:.3f} N m")
    if not ok.any():
        print("No reliable ZMP margins")
        return
    margins = 1000 * results["dynamic_margin"][ok]
    worst = np.flatnonzero(ok)[margins.argmin()]
    print(f"Same {ok.sum()} frames, CoM inside: {(results['stability_margin'][ok] >= 0).sum()}, ZMP inside: {(margins >= 0).sum()}")
    static_inside = results["stability_margin"][ok] >= 0
    print(f"CoM inside but ZMP outside: {np.sum(static_inside & (margins < 0))}, reverse: {np.sum(~static_inside & (margins >= 0))}")
    print(f"ZMP margin (mm): mean {margins.mean():.2f}, median {np.median(margins):.2f}, min {margins.min():.2f}")
    print(f"Worst ZMP frame (zero-based): {worst} at {results['timestamps_ms'][worst]:.1f} ms")


def load_trajectory(path: Path, exmr_path: Path | None = None) -> dict[str, np.ndarray]:
    """Use embedded contacts or align a legacy trajectory with its source ExMR sequence."""
    with np.load(path, allow_pickle=False) as archive:
        trajectory = dict(archive)
    if exmr_path is not None:
        times, _, contacts = load_exmr_sequence(exmr_path)
        saved = trajectory["timestamps_ms"]
        if times.shape != saved.shape or not np.allclose(times, saved, atol=1e-3, rtol=0):
            raise ValueError("ExMR timestamps do not match the trajectory")
        if "foot_contact" in trajectory and not np.array_equal(contacts, trajectory["foot_contact"]):
            raise ValueError("ExMR contacts disagree with the saved trajectory")
        trajectory["foot_contact"] = contacts
    return trajectory


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Melman's support on a horizontal floor.")
    parser.add_argument("trajectory_path", type=Path)
    parser.add_argument("--exmr-path", type=Path, help="Original ExMR NPZ for trajectories without contacts")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE, help="Floor proximity tolerance in metres")
    parser.add_argument("--mode", choices=SUPPORT_MODES, default="geometric")
    parser.add_argument("--dynamic", action="store_true", help="Include centroidal dynamics and ZMP")
    parser.add_argument("--window-length", type=int, default=DEFAULT_WINDOW_LENGTH, help="Odd derivative window (at least 3 samples)")
    parser.add_argument("--output-dir", type=Path, default=Path("data/stability"))
    args = parser.parse_args()
    path = args.trajectory_path
    try:
        trajectory = load_trajectory(path, args.exmr_path)
        model = load_floating_model(Path("assets/melman/melman_raw.xml"))
        results = analyze_trajectory(model, trajectory, tolerance=args.tolerance, mode=args.mode, dynamic=args.dynamic, window_length=args.window_length)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print_stability_summary(results)
    suffix = ""
    if args.dynamic:
        print_dynamic_summary(results)
        suffix = f"_dynamic_w{args.window_length}"
    output = args.output_dir / path.resolve().parent.name / f"{path.stem}_{args.mode}_{args.tolerance * 1000:g}mm{suffix}.npz"
    if output.resolve() in {p.resolve() for p in (path, args.exmr_path) if p is not None}:
        parser.error("Output would overwrite input data")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **results)
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()

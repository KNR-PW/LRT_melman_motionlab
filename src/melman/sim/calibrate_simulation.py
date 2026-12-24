"""Compare passive joint parameters under fixed PD gains on saved reference motions."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from melman.control.reference_motion import ReferenceMotion
from melman.sim.motion_tracking import JOINT_GROUPS, compute_tracking_metrics, run_motion_tracking
from melman.sim.simulation import Simulation
from melman.sim.simulation_model import JointDynamics, SimulationModel, SimulationModelParams
from melman.sim.standing import MODEL_PATH, standing_controller


SCREEN = (("standing", "full"), ("jumping_jacks", "arms"))
MOTIONS = ("standing", "boxing", "boxing2", "dance", "jumping_jacks")
VALIDATION = tuple((name, group) for name in MOTIONS for group in JOINT_GROUPS)
RAW = SimulationModelParams(timestep=0.001, legs=JointDynamics(), arms=JointDynamics())
BASELINES = {
    "raw_500": replace(RAW, timestep=0.002),
    "raw_1000": RAW,
    "raw_2000": replace(RAW, timestep=0.0005),
    "xacro": replace(RAW, legs=JointDynamics(damping=0.5, frictionloss=1.788),
                     arms=JointDynamics(damping=0.5, frictionloss=1.288)),
}
NOMINAL = replace(RAW, legs=JointDynamics(0.002, 0.05, 0.05), arms=JointDynamics(0.0005, 0.02, 0.02))


def configurations(samples: int, seed: int) -> dict[str, SimulationModelParams]:
    """One-factor sweeps against raw MJCF, then log-uniform Latin hypercube sampling."""
    configs = dict(BASELINES)
    raw = BASELINES["raw_1000"]
    friction = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
    for group in ("legs", "arms"):
        inertia = (0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01) if group == "legs" else (0.00005, 0.0001, 0.0005, 0.001, 0.002, 0.005)
        sweeps = {"armature": inertia, "damping": (*friction, 0.5), "frictionloss": friction}
        for field, values in sweeps.items():
            for value in values:
                configs[f"{field}_{group}_{value:g}"] = replace(raw, **{group: JointDynamics(**{field: value})})

    configs["combined_nominal"] = NOMINAL
    lower = np.array([0.0001, 0.005, 0.005, 0.00005, 0.005, 0.005])
    upper = np.array([0.01, 0.2, 0.2, 0.005, 0.1, 0.1])
    for index, point in enumerate(qmc.LatinHypercube(d=6, seed=seed).random(samples)):
        values = [float(f"{v:.3g}") for v in lower * (upper / lower) ** point]
        configs[f"combined_{index:03d}"] = replace(raw, legs=JointDynamics(*values[:3]), arms=JointDynamics(*values[3:]))
    return configs


def evaluate_configuration(label: str, params: SimulationModelParams, directory: Path, cases: tuple) -> list[dict]:
    scene = SimulationModel(MODEL_PATH, params)
    sim = Simulation(scene)
    controller = standing_controller(scene)
    vmax = scene.velocity_limits
    rows = []
    motions = {}
    for name, group in cases:
        if name not in motions:
            motions[name] = ReferenceMotion(directory / f"{name}.npz", scene.joint_names)
        results = run_motion_tracking(sim, controller, motions[name], JOINT_GROUPS[group])
        metrics = compute_tracking_metrics(results)
        tracking = results["time"] >= results["tracking_start"]
        status = "completed"
        if results["fallen"]:
            status = "tracking_fall" if tracking.any() else "transition_fall"

        # Include the approach to the initial pose in the peak and speed checks.
        actual = results["dq_actual"]
        accel = np.diff(actual, axis=0) / params.timestep
        # Compare velocity errors at equal physical lags even when the timestep varies.
        lag = max(1, round(0.002 / params.timestep))
        error = (actual - results["dq_ref"])[tracking]
        ripple = error[lag:] - error[:-lag]
        row = dict(config=label, motion=name, group=group, status=status, timestep=params.timestep)
        for part in ("legs", "arms"):
            for key, value in asdict(getattr(params, part)).items():
                row[f"{part}_{key}"] = value
        row.update(metrics)
        row.update(simulated_s=sim.data.time, peak_speed_rad_s=np.max(np.abs(actual)),
                   peak_accel_rad_s2=np.max(np.abs(accel)) if accel.size else np.nan,
                   speed_limit_percent=100 * np.mean((np.abs(actual) > vmax).any(axis=1)),
                   reference_limit_percent=100 * np.mean((np.abs(results["dq_ref"]) > vmax).any(axis=1)),
                   delta_error_2ms_rad_s=np.sqrt(np.mean(ripple**2)) if ripple.size else np.nan)
        rows.append(row)
    return rows


def screening_score(rows: list[dict]) -> float:
    """Dimensionless tracking cost. Weights are engineering choices, not physical measurements."""
    if len(rows) != len(SCREEN) or any(row["status"] != "completed" for row in rows):
        return float("inf")
    return float(np.mean([
        row["position_rmse_deg"] / 2 + row["velocity_rmse_rad_s"] / 0.5
        + row["delta_error_2ms_rad_s"] / 0.1 + row["saturation_percent"]
        + row["max_trunk_tilt_deg"] / 10 + row["peak_accel_rad_s2"] / 5000
        for row in rows
    ]))


def save_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory-dir", type=Path, default=Path("data/trajectories/dynamic/best"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/calibration"))
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.samples < 1 or args.workers < 1 or args.seed < 0:
        parser.error("Use positive sample and worker counts and a non-negative seed")
    configs = configurations(args.samples, args.seed)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    scores = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {label: pool.submit(evaluate_configuration, label, params, args.trajectory_dir, SCREEN)
                for label, params in configs.items()}
        for stage in ("baseline", "armature", "damping", "frictionloss", "combined"):
            rows = []
            for label, job in jobs.items():
                category = "baseline" if label in BASELINES else label.split("_", 1)[0]
                if category != stage:
                    continue
                batch = job.result()
                score = screening_score(batch)
                for row in batch:
                    row["score"] = score
                if stage == "combined" and np.isfinite(score):
                    scores[label] = score
                rows.extend(batch)
                if len(rows) % (10 * len(SCREEN)) == 0:
                    print(f"{stage}: {len(rows) // len(SCREEN)} configurations", flush=True)
            save_rows(output / f"{stage}.csv", rows)
            print(f"Finished {stage}: {len(rows)} trials", flush=True)

        if not scores:
            raise RuntimeError("No combined profile completed both screening trials")
        finalists = sorted(scores, key=scores.get)[:3]
        best = finalists[0]
        print(f"Selected {best}: {configs[best]}", flush=True)
        selection = dict(seed=args.seed, samples=args.samples, selected=best, params=asdict(configs[best]), scores=scores)
        (output / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

        jobs = [pool.submit(evaluate_configuration, label, configs[label], args.trajectory_dir, VALIDATION)
                for label in [*BASELINES, *finalists]]
        validation = []
        for job in jobs:
            batch = job.result()
            validation.extend(batch)
            print(f"{batch[0]['config']}: {sum(r['status'] == 'completed' for r in batch)}/{len(batch)} completed", flush=True)
        save_rows(output / "validation.csv", validation)
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()

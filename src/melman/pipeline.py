"""Generate Melman motion from a single video or an existing ExMR result."""

import argparse
import subprocess
import sys
from pathlib import Path
from zipfile import BadZipFile

from melman.pose.extract_pose import add_pose_arguments, extract_pose


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_pose_arguments(parser)
    parser.add_argument("--output-dir", type=Path, default=Path("data/trajectories/pipeline"))
    parser.add_argument("--iterations", type=int, default=300, help="Local gradient steps per frame")
    parser.add_argument("--max-iterations", type=int, default=50, help="Global L-BFGS-B iterations")
    parser.add_argument("--refinement-rounds", type=int, default=2)
    parser.add_argument("--refinement-iterations", type=int, default=14)
    parser.add_argument("--visualize", action="store_true", help="Play the source video and the final motion")
    parser.add_argument("--overwrite-trajectory", action="store_true", help="Allow a new run in the same output directory")
    args = parser.parse_args()
    if min(args.iterations, args.max_iterations, args.refinement_rounds, args.refinement_iterations) < 1:
        parser.error("Iteration and round counts must be positive")

    initial = args.output_dir / "initial" / (args.video_path.stem + ".npz")
    final = args.output_dir / initial.name
    if not args.overwrite_trajectory and (initial.exists() or final.exists()):
        parser.error("Trajectory already exists. Choose a new --output-dir or use --overwrite-trajectory.")
    if not Path("assets/melman/melman_raw.xml").is_file():
        parser.error("Run uv run python src/melman/robot/build_mj_model.py from the project root first.")
    try:
        poses = extract_pose(args)
        protected = {poses.resolve(), args.video_path.resolve()}
        if args.exmr_path:
            protected.add(args.exmr_path.resolve())
        if protected.intersection((initial.resolve(), final.resolve())):
            parser.error("Trajectory output would overwrite input data.")
        python = [sys.executable, "-m"]
        subprocess.run([*python, "melman.retargeting.retarget_sequence", str(poses), "--output-dir", str(initial.parent),
                        "--iterations", str(args.iterations), "--stability-scale", "3.5", "--sliding-scale", "25",
                        "--acceleration-scale", "0.00001", "--penetration-scale", "400"], check=True)
        subprocess.run([*python, "melman.retargeting.optimize_trajectory", str(initial), "--exmr-path", str(poses),
                        "--output-dir", str(args.output_dir), "--dynamic", "--refine-contacts",
                        "--max-iterations", str(args.max_iterations), "--refinement-rounds", str(args.refinement_rounds),
                        "--refinement-iterations", str(args.refinement_iterations), "--dynamic-scale", "8",
                        "--load-scale", "2", "--flight-scale", "0.1", "--pelvis-acceleration-scale", "0.02",
                        "--penetration-scale", "1000", "--preservation-scale", "600"], check=True)
        print(f"Final trajectory: {final}", flush=True)
        if args.visualize:
            subprocess.run([*python, "melman.visualization.trajectory_viewer", str(args.video_path), "--trajectory", str(final)], check=True)
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

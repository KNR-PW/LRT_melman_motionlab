"""Generate or import a native ExMR results.npz for one video."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import cv2 as cv
import numpy as np

from melman.pose.estimators.exmr_estimator import ExMREstimator
from melman.pose.skeleton.exmr_mapping import load_exmr_sequence


def add_pose_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("video_path", type=Path)
    parser.add_argument("--poses-dir", type=Path, default=Path("data/poses"))
    parser.add_argument("--exmr-path", type=Path, help="Import existing ExMR results.npz without GPU inference")
    parser.add_argument("--exmr-root", type=Path, default=Path(os.environ.get("EXMR_ROOT", "external/ExMR")))
    parser.add_argument("--exmr-python", type=Path, default=os.environ.get("EXMR_PYTHON"), help="Interpreter of the separate ExMR environment")
    parser.add_argument("--static-camera", action="store_true", help="Tell ExMR the camera does not move")
    parser.add_argument("--snap-to-ground", action="store_true", help="Correct vertical drift only for short flights on a flat floor")
    parser.add_argument("--allow-partial", action="store_true", help="Accept a shorter sequence starting at video frame zero")
    parser.add_argument("--force", action="store_true", help="Replace the stored pose only after validating the new result")


def fingerprint(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract_pose(args: argparse.Namespace) -> Path:
    video = args.video_path.resolve(strict=True)
    if not video.is_file():
        raise FileNotFoundError(video)
    if args.exmr_path and (args.static_camera or args.snap_to_ground):
        raise ValueError("Camera and ground flags only apply to new ExMR inference")

    cap = cv.VideoCapture(str(video))
    try:
        if not cap.isOpened() or not cap.grab():
            raise ValueError(f"Cannot read video {video}")
        fps = cap.get(cv.CAP_PROP_FPS)
        count = cap.get(cv.CAP_PROP_FRAME_COUNT)
    finally:
        cap.release()
    if not np.isfinite([fps, count]).all() or fps <= 0 or count < 1:
        raise ValueError("Video must have a positive FPS and frame count")

    folder = args.poses_dir.resolve() / video.stem
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / "results.npz"
    manifest = folder / "source.json"
    settings = dict(static_camera=args.static_camera, snap_to_ground=args.snap_to_ground)
    signature = fingerprint(video)
    reuse = result.exists() and not args.force

    with TemporaryDirectory(dir=folder) as temp:
        work = Path(temp)
        candidate = work / "results.npz"
        if reuse:
            if not manifest.is_file():
                raise ValueError(f"Unverified result. Import it with --exmr-path \"{result}\" --force")
            info = json.loads(manifest.read_text(encoding="utf-8"))
            if info.get("video_sha256") != signature or info.get("result_sha256") != fingerprint(result):
                raise ValueError("Video or stored pose changed. Use a new --poses-dir or --force.")
            if args.exmr_path and fingerprint(args.exmr_path) != info["result_sha256"]:
                raise ValueError("Different ExMR results already exist. Use --force to replace them.")
            if any(settings.values()) and info.get("settings") != settings:
                raise ValueError("Requested inference options differ from cache. Use --force to rerun ExMR.")
            candidate = result
        elif args.exmr_path:
            shutil.copyfile(args.exmr_path, candidate)
        else:
            python = args.exmr_python or args.exmr_root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            estimator = ExMREstimator(args.exmr_root, python)
            candidate = estimator.estimate(video, work, args.static_camera, args.snap_to_ground)

        timestamps, skeletons, _ = load_exmr_sequence(candidate)
        with np.load(candidate, allow_pickle=False) as archive:
            pose_fps = float(archive["fps"].item())
        if not np.isclose(fps, pose_fps, rtol=1e-4):
            raise ValueError(f"FPS mismatch: video {fps:g}, ExMR {pose_fps:g}")
        n = len(timestamps)
        if n != round(count):
            if n > round(count) or not args.allow_partial:
                raise ValueError(f"Frame count mismatch: video {count:g}, ExMR {n}. Only use --allow-partial for a shorter prefix.")
            print(f"Warning: assuming ExMR covers the first {n} of {count:g} frames.")
        if not reuse:
            info = dict(video_sha256=signature, result_sha256=fingerprint(candidate), frames=n, fps=pose_fps,
                        settings=None if args.exmr_path else settings, source="import" if args.exmr_path else "inference")
            (work / "source.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
            candidate.replace(result)
            (work / "source.json").replace(manifest)

    print(f"ExMR {'reused' if reuse else 'saved'}: {result} ({n} frames, {pose_fps:g} FPS)", flush=True)
    if getattr(args, "show_skeleton", False):
        from melman.visualization.skeleton_viewer import animate_skeleton
        animate_skeleton(skeletons, timestamps, ground_z=0.0)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_pose_arguments(parser)
    parser.add_argument("--visualize", dest="show_skeleton", action="store_true", help="Display the mapped skeleton above the floor")
    try:
        extract_pose(parser.parse_args())
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

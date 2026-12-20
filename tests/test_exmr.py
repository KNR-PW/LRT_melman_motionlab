import argparse
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np
import pytest

from melman import pipeline
from melman.pose.estimators.exmr_estimator import ExMREstimator
from melman.pose.extract_pose import add_pose_arguments, extract_pose
from melman.pose.skeleton.exmr_mapping import load_exmr_sequence


@pytest.fixture
def sequence(tmp_path):
    parts = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "big_toe", "small_toe")
    names = [f"{side}_{part}" for side in ("left", "right") for part in parts]
    names += [f"other_{i}" for i in range(76 - len(names))]
    xyz = np.arange(4*76*3, dtype=float).reshape(4, 76, 3) / 100
    path = tmp_path / "source results.npz"
    np.savez(path, fps=25., joint_names=names, joints_global=xyz, foot_contact=np.array([[1, 0], [1, 1], [0, 0], [0, 1]], bool))
    return path


@pytest.fixture
def video(tmp_path):
    video = tmp_path / "my video.mp4"
    video.write_bytes(b"fixture")
    with patch("melman.pose.extract_pose.cv.VideoCapture") as capture:
        cap = capture.return_value
        cap.get.side_effect = {cv.CAP_PROP_FPS: 25.0, cv.CAP_PROP_FRAME_COUNT: 4.0}.__getitem__
        yield video


def options(video, *args):
    parser = argparse.ArgumentParser()
    add_pose_arguments(parser)
    return parser.parse_args([str(video), "--poses-dir", str(video.parent / "poses"), *map(str, args)])


def test_native_mapping(sequence):
    times, poses, contacts = load_exmr_sequence(sequence)
    np.testing.assert_array_equal(times, [0, 40, 80, 120])
    np.testing.assert_array_equal(contacts[0], [True, False])
    np.testing.assert_allclose(poses[0].L_SHOULDER, [.02, 0, .01])
    np.testing.assert_allclose(poses[0].L_TOE, [.245, .225, .235])
    np.testing.assert_allclose(poses[0].PELVIS, [.245, .225, .235])


@pytest.mark.parametrize("key", ["joints_global", "foot_contact", "fps", "joint_names"])
def test_missing_arrays(sequence, key):
    with np.load(sequence) as archive:
        data = dict(archive)
    del data[key]
    np.savez(sequence, **data)
    with pytest.raises(ValueError, match=key):
        load_exmr_sequence(sequence)


@pytest.mark.parametrize("invalid", ["nan", "shape", "short", "missing_name", "duplicate_name", "dtype", "fps"])
def test_bad_arrays(sequence, invalid):
    with np.load(sequence) as archive:
        data = dict(archive)
    if invalid == "nan":
        data["joints_global"][0, 0, 0] = np.nan
    elif invalid == "shape":
        data["joints_global"] = data["joints_global"][:, :-1]
    elif invalid == "short":
        data["foot_contact"] = data["foot_contact"][:-1]
    elif invalid == "missing_name":
        data["joint_names"][0] = "unknown"
    elif invalid == "duplicate_name":
        data["joint_names"][0] = data["joint_names"][1]
    elif invalid == "dtype":
        data["foot_contact"] = data["foot_contact"].astype(int)
    else:
        data["fps"] = 0.
    np.savez(sequence, **data)
    with pytest.raises(ValueError):
        load_exmr_sequence(sequence)


def test_import_reuse_and_stale_result(sequence, video):
    target = extract_pose(options(video, "--exmr-path", sequence))
    assert target == video.parent / "poses" / video.stem / "results.npz"
    assert target.read_bytes() == sequence.read_bytes()
    with patch.object(ExMREstimator, "estimate", side_effect=AssertionError):
        assert extract_pose(options(video)) == target
        assert extract_pose(options(video, "--exmr-path", sequence)) == target
    with pytest.raises(ValueError, match="options"):
        extract_pose(options(video, "--static-camera"))
    video.write_bytes(b"another video")
    with pytest.raises(ValueError, match="changed"):
        extract_pose(options(video))


def test_failed_replacement_preserves_cache(sequence, video):
    target = extract_pose(options(video, "--exmr-path", sequence))
    before = target.read_bytes()
    np.savez(sequence, fps=25.)
    with pytest.raises(ValueError, match="Different"):
        extract_pose(options(video, "--exmr-path", sequence))
    with pytest.raises(ValueError, match="Missing"):
        extract_pose(options(video, "--exmr-path", sequence, "--force"))
    assert target.read_bytes() == before
    assert extract_pose(options(video)) == target


@pytest.mark.parametrize("n,fps", [(3, 25), (5, 25), (4, 30)])
def test_video_alignment(sequence, video, n, fps):
    with np.load(sequence) as archive:
        data = dict(archive)
    data["joints_global"] = np.zeros((n, 76, 3))
    data["foot_contact"] = np.ones((n, 2), bool)
    data["fps"] = fps
    np.savez(sequence, **data)
    with pytest.raises(ValueError, match="mismatch"):
        extract_pose(options(video, "--exmr-path", sequence))
    if n < 4:
        assert extract_pose(options(video, "--exmr-path", sequence, "--allow-partial")).is_file()
        with pytest.raises(ValueError, match="mismatch"):
            extract_pose(options(video))
    else:
        with pytest.raises(ValueError, match="mismatch"):
            extract_pose(options(video, "--exmr-path", sequence, "--allow-partial"))


def test_demo_process_with_separate_working_directory(sequence, video):
    root = video.parent / "mock ExMR"
    (root / "tools").mkdir(parents=True)
    (root / "tools/demo.py").write_text(
        "from pathlib import Path\nimport sys, shutil\n"
        "assert Path.cwd() == Path(__file__).parent.parent\n"
        "assert sys.argv[5:] == ['--no_render', '-s', '--snap_to_ground']\n"
        "assert Path(sys.argv[2]).name == 'my video.mp4'\n"
        "shutil.copyfile('../source results.npz', Path(sys.argv[4]) / 'results.npz')\n"
    )
    args = options(video, "--exmr-root", root, "--exmr-python", sys.executable, "--static-camera", "--snap-to-ground")
    result = extract_pose(args)
    assert result.read_bytes() == sequence.read_bytes()
    assert json.loads(result.with_name("source.json").read_text())["source"] == "inference"
    with patch.object(ExMREstimator, "estimate", side_effect=AssertionError):
        assert extract_pose(args) == result


def test_demo_errors(video):
    root = video.parent / "mock"
    out = video.parent / "output"
    estimator = ExMREstimator(root, Path(sys.executable))
    with pytest.raises(FileNotFoundError, match="EXMR_ROOT"):
        estimator.estimate(video, out)
    (root / "tools").mkdir(parents=True)
    demo = root / "tools/demo.py"
    demo.write_text("raise SystemExit(4)")
    with pytest.raises(subprocess.CalledProcessError):
        estimator.estimate(video, out)
    demo.write_text("")
    with pytest.raises(FileNotFoundError, match="without producing"):
        estimator.estimate(video, out)


def test_pipeline_uses_matching_paths_and_stops_on_failure(sequence, video, monkeypatch):
    folder = video.parent / "output"
    args = ["melman", str(video), "--poses-dir", str(video.parent / "poses"), "--exmr-path", str(sequence),
            "--output-dir", str(folder), "--visualize"]
    monkeypatch.setattr(sys, "argv", args)
    with patch("melman.pipeline.subprocess.run") as run, patch("melman.visualization.skeleton_viewer.animate_skeleton") as animate:
        pipeline.main()
        animate.assert_not_called()
        first, second, viewer = [call.args[0] for call in run.call_args_list]
        assert first[2] == "melman.retargeting.retarget_sequence"
        assert second[3] == str(folder / "initial" / "my video.npz")
        assert second[second.index("--exmr-path")+1] == first[3]
        assert "--dynamic" in second and "--refine-contacts" in second
        assert viewer[-1] == str(folder / "my video.npz")
        assert all(call.kwargs["check"] for call in run.call_args_list)
    with patch("melman.pipeline.subprocess.run", side_effect=subprocess.CalledProcessError(1, ["solver"])) as run:
        with pytest.raises(SystemExit):
            pipeline.main()
        assert run.call_count == 1
    folder.mkdir()
    (folder / "my video.npz").touch()
    with pytest.raises(SystemExit):
        pipeline.main()

import sys
from unittest.mock import patch

import numpy as np
import pytest

from melman.pose.skeleton.melman_mapping import melman_tpose
from melman.retargeting.retarget_sequence import RetargetSequence
from melman.retargeting.retargeting_solver import RetargetingSolver, RetargetingSolverParams
from melman.robot.floating_base import load_floating_model
from melman.stability.analyze_trajectory import analyze_trajectory, load_trajectory, main, print_stability_summary


@pytest.fixture
def replay(kinematics):
    model = load_floating_model(kinematics.mj_model_path)
    trajectory = {
        "timestamps_ms": np.arange(4) * 40,
        "joint_names": np.array([model.joint(i).name for i in range(1, model.njnt)]),
        "q_ref": np.zeros((4, model.nq - 7)),
        "base_position": np.array([[0, 0, -0.005935], [0, 0, 0.1], [0, 0, -0.03], [0, 0, 0]]),
        "base_quat": np.tile([2., 0, 0, 0], (4, 1)),
        "valid": np.array([True, True, True, False]),
        "foot_contact": np.array([[1, 1], [0, 0], [1, 1], [1, 1]], dtype=bool),
    }
    return model, trajectory


def test_replay_preserves_invalid_indices_and_excludes_penetration(replay, capsys):
    model, trajectory = replay
    result = analyze_trajectory(model, trajectory, mode="expected")
    np.testing.assert_array_equal(result["status"], ["INSIDE", "FLIGHT", "EXCESSIVE_PENETRATION", "INVALID"])
    np.testing.assert_array_equal(result["assessable"], [True, False, False, False])
    assert np.isnan(result["com"][3]).all()
    assert np.isnan(result["support_polygon"][0, 4:]).all()
    assert result["polygon_size"][0] == 4
    print_stability_summary(result)
    assert "assessable: 1" in capsys.readouterr().out


def test_no_assessable_frames(replay, capsys):
    model, trajectory = replay
    trajectory["base_quat"][0] = 0
    result = analyze_trajectory(model, trajectory)
    print_stability_summary(result)
    assert "No reliable polygon margins" in capsys.readouterr().out


@pytest.mark.parametrize("mode,count", [("geometric", 8), ("expected", 4), ("combined", 4)])
def test_offline_support_comparison(replay, mode, count):
    model, trajectory = replay
    trajectory["foot_contact"][0] = [True, False]
    result = analyze_trajectory(model, trajectory, mode=mode)
    assert result["support_count"][0] == count
    assert result["status"][0] == ("INSIDE" if mode == "geometric" else "OUTSIDE")


@pytest.mark.parametrize("key", ["joint_names", "timestamps_ms", "foot_contact", "valid", "base_position", "base_quat", "q_ref"])
def test_invalid_trajectory(replay, key):
    model, trajectory = replay
    if key in ("joint_names", "timestamps_ms"):
        trajectory[key] = trajectory[key][::-1]
    else:
        trajectory[key] = trajectory[key][:-1]
    with pytest.raises(ValueError):
        analyze_trajectory(model, trajectory)


@pytest.mark.parametrize("mode", ["expected", "combined"])
def test_legacy_contacts_and_timestamps(replay, tmp_path, mode):
    model, trajectory = replay
    contacts = trajectory.pop("foot_contact")
    path = tmp_path / "legacy.npz"
    np.savez(path, **trajectory)
    with pytest.raises(ValueError, match="foot_contact"):
        analyze_trajectory(model, trajectory, mode=mode)
    times = trajectory["timestamps_ms"]
    with patch("melman.stability.analyze_trajectory.load_exmr_sequence", return_value=(times, [], contacts)):
        loaded = load_trajectory(path, tmp_path / "exmr.npz")
        assert analyze_trajectory(model, loaded, mode=mode)["status"][0] == "INSIDE"
    with patch("melman.stability.analyze_trajectory.load_exmr_sequence", return_value=(times + 1, [], contacts)):
        with pytest.raises(ValueError, match="timestamps"):
            load_trajectory(path, tmp_path / "exmr.npz")


def test_contacts_round_trip_through_cli(kinematics, cost, tmp_path, monkeypatch):
    sequence = RetargetSequence(RetargetingSolver(RetargetingSolverParams(2, 0.002), cost))
    frames = [melman_tpose(kinematics)] * 2
    times = np.array([0, 40])
    assert "foot_contact" not in sequence.solve(times, frames)
    contacts = np.array([[True, True], [True, False]])
    trajectory = sequence.solve(times, frames, contacts)
    np.testing.assert_array_equal(trajectory["foot_contact"], contacts)
    assert trajectory["contact_weights"].shape == (2, 2)
    path = tmp_path / "test.npz"
    np.savez_compressed(path, **trajectory)
    monkeypatch.setattr(sys, "argv", ["analyze_trajectory", str(path), "--mode", "combined", "--output-dir", str(tmp_path)])
    main()
    with np.load(tmp_path / tmp_path.name / "test_combined_5mm.npz", allow_pickle=False) as result:
        assert result["com"].shape == (2, 3)
        assert result["support_polygon"].shape == (2, 8, 2)
        np.testing.assert_array_equal(result["foot_contact"], contacts)

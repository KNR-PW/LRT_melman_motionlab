import sys
from unittest.mock import Mock

import numpy as np
import pytest

from melman.sim import motion_tracking as mt


@pytest.mark.parametrize("time,expected", [(-1, 0), (0, 0), (1, 0.5), (2, 1), (3, 1)])
def test_transition(time, expected):
    a, b = np.array([1., 2.]), np.array([-1., 4.])
    q, dq = mt.compute_transition(a, b, time, 2)
    np.testing.assert_allclose(q, a + expected * (b - a))
    if time != 1:
        np.testing.assert_allclose(dq, 0)
    else:
        np.testing.assert_allclose(dq, [-1.875, 1.875])


def test_transition_derivative():
    a, b = np.array([0.3]), np.array([-1.])
    h = 1e-5
    for t in (0.25, 0.75, 1.75):
        _, dq = mt.compute_transition(a, b, t, 2)
        delta = mt.compute_transition(a, b, t + h, 2)[0] - mt.compute_transition(a, b, t - h, 2)[0]
        np.testing.assert_allclose(delta / (2 * h), dq, atol=1e-8)
    with pytest.raises(ValueError):
        mt.compute_transition(a, b, 0, 0)


@pytest.mark.parametrize("duration,ramp", [(5, 0.5), (0.2, 0.5), (1, 1), (1, 0)])
def test_playback_speed_is_time_derivative(duration, ramp):
    end = duration + min(ramp, duration)
    clock = lambda t: mt.compute_motion_time(t, duration, ramp)
    assert clock(0) == (0, 0)
    assert clock(end) == (duration, 0)
    assert clock(end + 1) == (duration, 0)
    grid = np.linspace(0, end, 101)
    times, speeds = np.array([clock(t) for t in grid]).T
    assert np.all(np.diff(times) > 0)
    assert np.all((0 <= speeds) & (speeds <= 1))
    np.testing.assert_allclose(times + times[::-1], duration)
    h = 1e-6
    for t in grid[1:-1]:
        assert (clock(t+h)[0] - clock(t-h)[0]) / (2*h) == pytest.approx(clock(t)[1], abs=1e-8)


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(mt, "STABILIZATION_TIME", 0.02)
    monkeypatch.setattr(mt, "TRANSITION_TIME", 0.1)
    scene = mt.SimulationModel(mt.MODEL_PATH)
    sim = mt.Simulation(scene)
    controller = mt.standing_controller(scene)
    q = sim.reset()
    path = tmp_path / "short.npz"
    np.savez(path, timestamps_ms=[0, 50, 100], joint_names=scene.joint_names,
             q_ref=[q + 0.01, q + 0.04, q], valid=[True] * 3)
    return sim, controller, mt.ReferenceMotion(path, scene.joint_names), path


@pytest.mark.parametrize("group,count", [("elbows", 2), ("arms", 6), ("full", 18)])
def test_phases_and_joint_mask(experiment, group, count):
    sim, controller, motion, _ = experiment
    initial = sim.reset()
    r = mt.run_motion_tracking(sim, controller, motion, mt.JOINT_GROUPS[group])
    assert not r["fallen"] and not r["interrupted"]
    mask = r["active_mask"]
    assert mask.sum() == count
    np.testing.assert_allclose(r["q_ref"][:, ~mask] - initial[~mask], 0)
    np.testing.assert_allclose(r["dq_ref"][:, ~mask], 0)
    np.testing.assert_allclose(r["q_ref"][0], initial)
    dt = sim.model.opt.timestep
    start = round(float(r["tracking_start"]) / dt)
    halfway = start + round(0.05 / dt)
    np.testing.assert_allclose(r["q_ref"][start, mask], motion.q_ref[0, mask])
    np.testing.assert_allclose(r["dq_ref"][start], 0, atol=1e-10)
    q, dq = motion.sample(r["motion_time"][halfway])
    np.testing.assert_allclose(r["q_ref"][halfway, mask], q[mask])
    np.testing.assert_allclose(r["dq_ref"][halfway, mask], 0.5 * dq[mask])
    assert len(r["time"]) == round(0.32 / dt)
    assert mt.compute_tracking_metrics(r)["completion_percent"] == pytest.approx(100)


@pytest.mark.parametrize("rate", [0.5, 0.75, 1.0])
def test_retiming_preserves_path_and_scales_derivative(experiment, monkeypatch, rate):
    sim, controller, motion, _ = experiment
    monkeypatch.setattr(mt, "RAMP_TIME", 0.04)
    r = mt.run_motion_tracking(sim, controller, motion, mt.ELBOW_JOINTS, playback_rate=rate)
    mask = r["active_mask"]
    assert not r["auto_retime"] and r["playback_rate"] == rate
    assert r["playback_duration"] == pytest.approx(motion.duration / rate)
    assert r["duration"] == r["final_motion_time"] == motion.duration
    assert r["tracking_start"] == pytest.approx(0.12)
    assert len(r["time"]) == int(np.ceil((0.16 + motion.duration / rate) * 1000 - 1e-9))
    for i in [140, 180, len(r["time"]) - 20]:
        t = r["time"][i] - r["tracking_start"]
        playback, speed = mt.compute_motion_time(t, motion.duration / rate, mt.RAMP_TIME)
        assert r["motion_time"][i] == pytest.approx(playback * rate)
        q, dq = motion.sample(playback * rate)
        np.testing.assert_allclose(r["q_ref"][i, mask], q[mask])
        np.testing.assert_allclose(r["dq_ref"][i, mask], dq[mask] * speed * rate)
    np.testing.assert_array_equal(r["dq_ref"][:, ~mask], 0)


def test_automatic_retiming_preserves_transition_and_matches_manual(experiment):
    sim, controller, motion, _ = experiment
    r = mt.run_motion_tracking(sim, controller, motion, mt.ELBOW_JOINTS, playback_rate=None, velocity_scale=0.1)
    assert r["auto_retime"] and r["velocity_scale"] == 0.1
    assert 0 < r["playback_rate"] < 1
    mask = r["active_mask"]
    peaks = r["peak_reference_velocities"] * r["playback_rate"]
    assert (peaks[mask] / sim.scene.velocity_limits[mask]).max() == pytest.approx(0.1)
    manual = mt.run_motion_tracking(sim, controller, motion, mt.ELBOW_JOINTS, playback_rate=float(r["playback_rate"]))
    original = mt.run_motion_tracking(sim, controller, motion, mt.ELBOW_JOINTS)
    prep = r["time"] < r["tracking_start"]
    for key in ["motion_time", "q_ref", "dq_ref", "q_actual"]:
        np.testing.assert_array_equal(r[key], manual[key])
        np.testing.assert_array_equal(r[key][prep], original[key][:prep.sum()])


def test_partial_retimed_completion_uses_source_time(experiment, monkeypatch):
    sim, controller, motion, _ = experiment
    monkeypatch.setattr(mt.time, "sleep", lambda _: None)
    viewer = Mock()
    viewer.is_running.side_effect = lambda: sim.data.time < 0.25
    r = mt.run_motion_tracking(sim, controller, motion, viewer=viewer, playback_rate=0.5)
    assert r["interrupted"] and not r["fallen"]
    raw, _ = mt.compute_motion_time(sim.data.time - 0.12, 0.2, 0.2)
    assert mt.compute_tracking_metrics(r)["completion_percent"] == pytest.approx(100 * raw * 0.5 / motion.duration)


@pytest.mark.parametrize("rate", [0, -1, 1.01, np.inf, np.nan])
def test_invalid_playback_rate(experiment, rate):
    with pytest.raises(ValueError, match="playback_rate"):
        mt.run_motion_tracking(*experiment[:3], playback_rate=rate)


@pytest.mark.parametrize("flags", [
    ["--auto-retime", "--playback-rate", "0.5"], ["--velocity-scale", "0.8"],
    ["--auto-retime", "--velocity-scale", "0"], ["--playback-rate", "nan"],
])
def test_cli_rejects_bad_retiming(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["tracking", "motion.npz", *flags])
    with pytest.raises(SystemExit) as exc:
        mt.main()
    assert exc.value.code == 2


def test_auto_cli_saves_retiming_metadata(experiment, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["tracking", str(experiment[-1]), "--auto-retime", "--velocity-scale", "0.1", "--output-dir", str(tmp_path)])
    mt.main()
    with np.load(tmp_path / "short_elbows.npz", allow_pickle=False) as results:
        assert results["auto_retime"] and results["velocity_scale"] == 0.1
        assert 0 < results["playback_rate"] < 1
        assert results["playback_duration"] * results["playback_rate"] == pytest.approx(results["duration"])
        assert results["completion_percent"] == pytest.approx(100)


def test_metrics_select_tracking_samples_and_active_joints():
    r = dict(time=np.array([0., 1.]), tracking_start=1., active_mask=np.array([True, False]),
             q_ref=np.array([[10., 10.], [np.pi/2, 10.]]), q_actual=np.zeros((2, 2)),
             dq_ref=np.array([[10., 10.], [-2., 10.]]), dq_actual=np.zeros((2, 2)),
             requested_torques=np.array([[6., 6.], [-6., 0.]]), velocity_limits=np.array([6., 6.]),
             torques=np.array([[6., 6.], [-3., 0.]]), torque_limits=np.array([[-6., 6.]]*2),
             trunk_tilt=[0, np.pi/4], self_penetration=[0, 0.002], duration=2., final_motion_time=1.)
    r["dq_actual"][1, 1] = 7
    r["dq_actual"][1, 0] = -3
    r["dq_ref"][1, 0] = -5
    metrics = mt.compute_tracking_metrics(r)
    assert metrics == pytest.approx(dict(completion_percent=50, max_trunk_tilt_deg=45, peak_torque_nm=6,
                                        position_rmse_deg=90, velocity_rmse_rad_s=2, saturation_percent=50,
                                        max_self_penetration_mm=2, velocity_limit_percent=100,
                                        torque_speed_limited_percent=50, torque_rmse_nm=3 / np.sqrt(2)))


@pytest.mark.parametrize("name,value", [("MIN_TRUNK_HEIGHT", 1.0), ("MAX_TRUNK_TILT", -1.0)])
def test_early_fall_truncates_logs(experiment, monkeypatch, name, value):
    monkeypatch.setattr(mt, name, value)
    r = mt.run_motion_tracking(*experiment[:3])
    assert r["fallen"] and not r["interrupted"]
    assert r["time"].shape == (1,)
    assert r["q_actual"].shape == (1, 18)
    metrics = mt.compute_tracking_metrics(r)
    assert metrics["completion_percent"] == 0
    assert np.isnan(metrics["position_rmse_deg"])
    assert np.isnan(metrics["torque_speed_limited_percent"])
    assert np.isnan(metrics["velocity_limit_percent"])


def test_viewer_close_is_not_fall(experiment):
    viewer = Mock()
    viewer.is_running.return_value = False
    r = mt.run_motion_tracking(*experiment[:3], viewer=viewer)
    assert r["interrupted"] and not r["fallen"]


@pytest.mark.parametrize("joints", [(), ("unknown",)])
def test_bad_joint_selection(experiment, joints):
    with pytest.raises(ValueError, match="active joints"):
        mt.run_motion_tracking(*experiment[:3], active_joints=joints)


def test_command_saves_logs_and_metrics(experiment, monkeypatch, tmp_path):
    path = experiment[-1]
    monkeypatch.setattr(sys, "argv", ["tracking", str(path), "--output-dir", str(tmp_path)])
    mt.main()
    with np.load(tmp_path / "short_elbows.npz", allow_pickle=False) as results:
        assert results["active_mask"].sum() == 2
        assert results["completion_percent"] == pytest.approx(100)
        assert results["foot_forces"].shape == (round(0.32 / experiment[0].model.opt.timestep), 2)
        assert np.isfinite(results["position_rmse_deg"])
        ratio = results["dq_actual"] / results["velocity_limits"]
        lower = results["torque_limits"][:, 0] * np.clip(1 + ratio, 0, 1)
        upper = results["torque_limits"][:, 1] * np.clip(1 - ratio, 0, 1)
        np.testing.assert_allclose(results["torques"], np.clip(results["requested_torques"], lower, upper))

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from melman.control.reference_motion import ReferenceMotion
from melman.pose.skeleton.melman_mapping import compute_foot_contact_points
from melman.sim import motion_tracking as mt


@pytest.fixture(scope="module")
def scene():
    return mt.SimulationModel(mt.MODEL_PATH)


@pytest.fixture
def clip(tmp_path, scene):
    sim = mt.Simulation(scene)
    q = sim.reset()
    p = sim.data.qpos[:3].copy()
    path = tmp_path / "clip.npz"
    t = np.array([0., 0.04, 0.12, 0.2])
    angles = np.tile(q, (len(t), 1))
    angles[:, scene.joint_names.index("LFAy")] += 0.5 * t
    quat = np.column_stack((np.cos(0.15 * t), np.zeros((len(t), 2)), np.sin(0.15 * t)))
    quat[1] *= -2
    position = p + np.column_stack((0.2 * t, -0.1 * t, 0.5 * t - 0.002))
    np.savez(path, timestamps_ms=1000 * (t + 1), base_position=position, base_quat=quat,
             q_ref=angles, joint_names=scene.joint_names, valid=np.ones(len(t), bool))
    return path


def test_base_interpolation_sign_normalization_and_rates(scene, clip):
    motion = ReferenceMotion(clip, scene.joint_names)
    for t in (0., 0.02, 0.04, 0.09, motion.duration):
        pos, quat, linear, angular = motion.sample_base(t)
        np.testing.assert_allclose(pos, motion.base_position[0] + np.array([0.2, -0.1, 0.5]) * t, atol=1e-12)
        np.testing.assert_allclose(quat, [np.cos(0.15 * t), 0, 0, np.sin(0.15 * t)], atol=1e-12)
        np.testing.assert_allclose(linear, [0.2, -0.1, 0.5], atol=1e-12)
        np.testing.assert_allclose(angular, [0, 0, 0.3], atol=1e-12)
    for t, i in [(-1., 0), (1., -1)]:
        p, q, v, w = motion.sample_base(t)
        np.testing.assert_allclose(p, motion.base_position[i])
        np.testing.assert_allclose(q, motion.base_quat[i])
        np.testing.assert_array_equal([v, w], 0)
    with pytest.raises(ValueError):
        motion.sample_base(np.nan)


@pytest.mark.parametrize("key,bad", [
    ("base_position", None), ("base_quat", None), ("base_position", np.ones((3, 3))),
    ("base_position", np.full((4, 3), np.inf)), ("base_quat", np.ones((4, 3))),
    ("base_quat", np.zeros((4, 4))), ("base_quat", np.full((4, 4), np.nan)),
])
def test_invalid_base_data(scene, clip, key, bad):
    with np.load(clip) as archive:
        data = dict(archive)
    if bad is None:
        del data[key]
    else:
        data[key] = bad
    np.savez(clip, **data)
    with pytest.raises(ValueError, match="base"):
        ReferenceMotion(clip, scene.joint_names)


def test_joint_only_clip_still_loads(scene, clip):
    with np.load(clip) as archive:
        data = {k: archive[k] for k in archive if not k.startswith("base_")}
    np.savez(clip, **data)
    motion = ReferenceMotion(clip, scene.joint_names)
    np.testing.assert_array_equal(motion.sample(0)[0], data["q_ref"][0])
    with pytest.raises(ValueError, match="base data"):
        mt.Simulation(scene).reset_from_motion(motion)


@pytest.mark.parametrize("t,lift,clearance", [(0., 0.002, 0.), (0.1, 0., 0.048)])
def test_reset_preserves_flight_and_clears_previous_episode(scene, clip, t, lift, clearance):
    motion = ReferenceMotion(clip, scene.joint_names)
    sim = mt.Simulation(scene)
    pd = mt.standing_controller(scene)
    sim.step(np.full(scene.model.nu, 0.1))
    sim.data.xfrc_applied[:] = 1
    assert sim.reset_from_motion(motion, t, 0.6) == pytest.approx(lift)
    d = sim.data
    assert d.time == 0
    np.testing.assert_array_equal(d.xfrc_applied, 0)
    np.testing.assert_array_equal(d.ctrl, 0)
    assert compute_foot_contact_points(d)[..., 2].min() == pytest.approx(clearance)
    pos, quat, v, w = motion.sample_base(t)
    np.testing.assert_allclose(d.qpos[:3], pos + [0, 0, lift], atol=1e-12)
    np.testing.assert_allclose(d.qpos[3:7], quat)
    np.testing.assert_allclose(d.qvel[:6], np.r_[v, w] * 0.6)
    q, dq = motion.sample(t)
    np.testing.assert_allclose(d.qpos[pd.qpos_indices], q)
    np.testing.assert_allclose(d.qvel[pd.qvel_indices], dq * 0.6)
    np.testing.assert_allclose(pd.compute(d, q, dq * 0.6), 0)


@pytest.mark.parametrize("args", [
    dict(initialization="bad"), dict(start_time=0.1), dict(initialization="reference", start_time=-0.1),
    dict(initialization="reference", start_time=np.nan), dict(initialization="reference", start_time=0.21),
    dict(initialization="reference", active_joints=mt.ARM_JOINTS),
])
def test_bad_initialization_options(scene, clip, args):
    with pytest.raises(ValueError):
        mt.run_motion_tracking(mt.Simulation(scene), mt.standing_controller(scene), ReferenceMotion(clip, scene.joint_names), **args)


@pytest.mark.parametrize("reason", ["collision", "limits"])
def test_rejected_state_preserves_live_simulation(scene, clip, reason):
    sim = mt.Simulation(scene)
    sim.step(np.full(scene.model.nu, 0.1))
    before = sim.data.qpos.copy(), sim.data.qvel.copy(), sim.data.time
    with np.load(clip) as archive:
        data = dict(archive)
    if reason == "collision":
        data["q_ref"][:] = 0  # The straight arms intersect the hips in the raw zero pose.
    else:
        data["q_ref"][:, 0] = 10
    np.savez(clip, **data)
    motion = ReferenceMotion(clip, scene.joint_names)
    with pytest.raises(ValueError, match="penetration" if reason == "collision" else "limits"):
        sim.reset_from_motion(motion)
    np.testing.assert_array_equal(sim.data.qpos, before[0])
    np.testing.assert_array_equal(sim.data.qvel, before[1])
    assert sim.data.time == before[2]


def test_reset_allows_last_frame_but_tracking_needs_time_left(scene, clip):
    sim = mt.Simulation(scene)
    motion = ReferenceMotion(clip, scene.joint_names)
    sim.reset_from_motion(motion, motion.duration)
    with pytest.raises(ValueError):
        mt.run_motion_tracking(sim, mt.standing_controller(scene), motion, initialization="reference", start_time=motion.duration)
    for t, rate in [(-1, 1), (np.nan, 1), (1, 1), (0, 0), (0, np.inf), (0, 1.1)]:
        with pytest.raises(ValueError):
            sim.reset_from_motion(motion, t, rate)


def test_reference_clock_and_first_torque(scene, clip):
    sim = mt.Simulation(scene)
    motion = ReferenceMotion(clip, scene.joint_names)
    result = mt.run_motion_tracking(sim, mt.standing_controller(scene), motion, initialization="reference", start_time=0.15, playback_rate=0.5)
    assert not result["fallen"]
    assert result["tracking_start"] == 0
    assert result["survival_time"] == result["tracking_time"] == pytest.approx(0.1)
    assert mt.compute_tracking_metrics(result)["completion_percent"] == 100
    np.testing.assert_allclose(result["motion_time"], 0.15 + result["time"] * 0.5)
    np.testing.assert_allclose(result["q_ref"], motion.interpolator(result["motion_time"]))
    np.testing.assert_allclose(result["dq_ref"], motion.velocity_interpolator(result["motion_time"]) * 0.5)
    np.testing.assert_array_equal(result["requested_torques"][0], 0)
    np.testing.assert_allclose(result["base_angular_velocity"][0], [0, 0, 0.15])
    np.testing.assert_allclose(result["base_linear_velocity"][0], [0.1, -0.05, 0.25])


def test_early_fall_counts_only_remaining_clip(scene, clip, monkeypatch):
    monkeypatch.setattr(mt, "MIN_TRUNK_HEIGHT", 1.0)
    result = mt.run_motion_tracking(mt.Simulation(scene), mt.standing_controller(scene), ReferenceMotion(clip, scene.joint_names),
                                    initialization="reference", start_time=0.1, playback_rate=0.5)
    assert result["fallen"]
    assert result["final_motion_time"] == pytest.approx(0.1005)
    assert mt.compute_tracking_metrics(result)["completion_percent"] == pytest.approx(0.5)


@pytest.mark.parametrize("flags", [
    ["--start-time", "0.1"], ["--initialization", "reference"],
    ["--joints", "full", "--initialization", "reference", "--start-frame", "-1"],
    ["--joints", "full", "--initialization", "reference", "--start-frame", "3"],
    ["--joints", "full", "--initialization", "reference", "--start-time", "inf"],
    ["--joints", "full", "--initialization", "reference", "--start-frame", "1", "--start-time", "0.1"],
])
def test_invalid_cli(clip, monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["tracking", str(clip), *flags])
    with pytest.raises(SystemExit) as exc:
        mt.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("flags", [["--start-frame", "2"], ["--start-time", "0.12"]])
def test_cli_source_clock(clip, tmp_path, monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["tracking", str(clip), "--joints", "full", "--initialization", "reference",
                                      "--auto-retime", "--output-dir", str(tmp_path), *flags])
    mt.main()
    with np.load(next(tmp_path.glob("clip_full_reference_*.npz"))) as r:
        assert r["initialization"] == "reference" and r["auto_retime"]
        assert r["start_time"] == pytest.approx(0.12)
        assert r["motion_time"][0] == pytest.approx(0.12)
        assert r["tracking_start"] == 0


@pytest.mark.parametrize("name", ["standing", "boxing", "boxing2", "dance", "jumping_jacks"])
def test_reference_reset_every_saved_frame(scene, name):
    path = Path(__file__).resolve().parents[1] / "data/trajectories/collision" / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"Local trajectory unavailable: {path}")
    sim = mt.Simulation(scene)
    motion = ReferenceMotion(path, scene.joint_names)
    rate = motion.compute_playback_rate(scene.velocity_limits, np.ones(scene.model.nu, bool), 0.9)
    pd = mt.standing_controller(scene)
    d = sim.data
    for i, t in enumerate(motion.timestamps):
        lift = sim.reset_from_motion(motion, t, rate)
        assert lift >= 0 and d.time == 0
        assert compute_foot_contact_points(d)[..., 2].min() >= -1e-10
        assert np.isfinite(d.qacc).all()
        np.testing.assert_allclose(d.qpos[:3], motion.base_position[i] + [0, 0, lift], atol=1e-10)
        assert abs(d.qpos[3:7] @ motion.base_quat[i]) == pytest.approx(1.0)
        np.testing.assert_allclose(d.qpos[pd.qpos_indices], motion.q_ref[i], atol=1e-10)
        assert np.all(np.abs(d.qvel[pd.qvel_indices]) <= 0.9 * scene.velocity_limits + 1e-9)
        # Independent angular velocity in the free-joint tangent space.
        lo, hi = max(0, t - 1e-6), min(t + 1e-6, motion.duration)
        a, b = d.qpos.copy(), d.qpos.copy()
        a[3:7], b[3:7] = motion.sample_base(lo)[1], motion.sample_base(hi)[1]
        numeric = np.empty(scene.model.nv)
        mujoco.mj_differentiatePos(scene.model, numeric, hi - lo, a, b)
        np.testing.assert_allclose(d.qvel[3:6], numeric[3:6] * rate, atol=1e-4)

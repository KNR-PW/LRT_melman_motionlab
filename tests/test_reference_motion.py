from pathlib import Path

import numpy as np
import pytest

from melman.control.reference_motion import ReferenceMotion
from melman.sim.simulation import Simulation
from melman.sim.simulation_model import SimulationModel
from melman.sim.standing import MODEL_PATH, standing_controller


NAMES = ("A", "B")
TRAJECTORIES = Path(__file__).resolve().parents[1] / "data/trajectories/dynamic/best"


def save_motion(tmp_path, **overrides):
    path = tmp_path / "motion.npz"
    arrays = dict(timestamps_ms=[5000, 5250, 6000], joint_names=NAMES,
                  q_ref=[[1, 0], [1, 0.5], [1, 2]], valid=[True, True, True])
    np.savez(path, **(arrays | overrides))
    return path


def test_linear_and_constant_angles_at_irregular_timestamps(tmp_path):
    motion = ReferenceMotion(save_motion(tmp_path), NAMES)
    np.testing.assert_allclose(motion.compute_peak_velocities(), [0, 2])
    np.testing.assert_allclose(motion.timestamps, [0, 0.25, 1])
    assert motion.duration == 1
    for time in (0, 0.002, 0.25, 0.63, 1):
        q, dq = motion.sample(time)
        np.testing.assert_allclose(q, [1, 2 * time])
        np.testing.assert_allclose(dq, [0, 2])


def test_peak_in_middle_of_negative_and_positive_segments(tmp_path):
    # Flat neighbors force zero slopes at both ends of a 0.5 s movement.
    path = save_motion(tmp_path, timestamps_ms=[0, 100, 600, 800], valid=[True] * 4,
                       q_ref=[[0, 2], [0, 2], [1, 0], [1, 0]])
    motion = ReferenceMotion(path, NAMES)
    np.testing.assert_allclose(motion.velocity_interpolator(motion.timestamps), 0, atol=1e-12)
    np.testing.assert_allclose(motion.compute_peak_velocities(), [3, 6])
    assert motion.compute_playback_rate([6, 3], [True, True]) == pytest.approx(0.4)
    assert motion.compute_playback_rate([6, 3], [True, False]) == 1
    assert motion.compute_playback_rate([6, 3], [False, True], 1.0) == pytest.approx(0.5)


def test_static_joints_and_short_linear_motion(tmp_path):
    path = save_motion(tmp_path, timestamps_ms=[500, 1000], valid=[True, True], q_ref=[[2, 1], [2, -1]])
    motion = ReferenceMotion(path, NAMES)
    np.testing.assert_allclose(motion.compute_peak_velocities(), [0, 4])
    assert motion.compute_playback_rate([1, 1], [True, False]) == 1
    assert motion.compute_playback_rate([1, 1], [True, True]) == pytest.approx(0.2)


@pytest.mark.parametrize("limits,mask", [
    ([0, 2], [True, True]), ([-1, 2], [True, True]), ([np.nan, 2], [True, True]),
    ([1, np.inf], [True, True]), ([1], [True, True]), ([1, 2], [False, False]),
    ([1, 2], [True]), ([1, 2], [0, 1]),
])
def test_bad_speed_limits_and_mask(tmp_path, limits, mask):
    motion = ReferenceMotion(save_motion(tmp_path), NAMES)
    with pytest.raises(ValueError):
        motion.compute_playback_rate(limits, mask)


@pytest.mark.parametrize("scale", [0, -0.5, 1.01, np.inf, np.nan])
def test_bad_velocity_scale(tmp_path, scale):
    motion = ReferenceMotion(save_motion(tmp_path), NAMES)
    with pytest.raises(ValueError, match="velocity_scale"):
        motion.compute_playback_rate([1, 2], [True, True], scale)


def test_reversal_and_continuous_velocity(tmp_path):
    motion = ReferenceMotion(save_motion(tmp_path, q_ref=[[0, 1], [1, 0], [0, 1]]), NAMES)
    q, dq = motion.sample(0.25)
    np.testing.assert_allclose(q, [1, 0])
    np.testing.assert_allclose(dq, 0)
    for t in (0.25 - 1e-8, 0.25 + 1e-8):
        np.testing.assert_allclose(motion.sample(t)[1], 0, atol=1e-5)
    for t in (0.1, 0.6):
        difference = (motion.sample(t + 1e-6)[0] - motion.sample(t - 1e-6)[0]) / 2e-6
        np.testing.assert_allclose(motion.sample(t)[1], difference, atol=1e-8)


@pytest.mark.parametrize("time,index", [(-0.1, 0), (1.01, -1)])
def test_hold_outside_motion(tmp_path, time, index):
    motion = ReferenceMotion(save_motion(tmp_path), NAMES)
    q, dq = motion.sample(time)
    np.testing.assert_array_equal(q, motion.q_ref[index])
    np.testing.assert_array_equal(dq, 0)
    assert not np.shares_memory(q, motion.q_ref)


@pytest.mark.parametrize("time", [np.nan, np.inf, -np.inf])
def test_invalid_sample_time(tmp_path, time):
    motion = ReferenceMotion(save_motion(tmp_path), NAMES)
    with pytest.raises(ValueError, match="time"):
        motion.sample(time)


@pytest.mark.parametrize("key,value", [
    ("timestamps_ms", [0]), ("timestamps_ms", [[0, 1, 2]]),
    ("timestamps_ms", [0, 1, 1]), ("timestamps_ms", [0, 2, 1]),
    ("timestamps_ms", [0, 1, np.inf]), ("timestamps_ms", [0, np.nan, 2]),
    ("joint_names", ["B", "A"]), ("q_ref", np.zeros((2, 3))),
    ("q_ref", np.full((3, 2), np.nan)), ("q_ref", np.full((3, 2), np.inf)),
    ("valid", [True, False, True]), ("valid", [1, 1, 1]), ("valid", [True, True]),
])
def test_invalid_trajectory(tmp_path, key, value):
    with pytest.raises(ValueError):
        ReferenceMotion(save_motion(tmp_path, **{key: value}), NAMES)


def test_pd_accepts_sample_in_motor_order(tmp_path):
    scene = SimulationModel(MODEL_PATH)
    sim = Simulation(scene)
    controller = standing_controller(scene)
    q = sim.reset()
    path = save_motion(tmp_path, timestamps_ms=[0, 1000], valid=[True, True],
                       joint_names=scene.joint_names, q_ref=[q, q + 0.01])
    motion = ReferenceMotion(path, scene.joint_names)
    torques = controller.compute(sim.data, *motion.sample(0.5))
    np.testing.assert_allclose(torques, 0.005 * controller.kp + 0.01 * controller.kd)
    sim.step(torques)
    assert sim.data.time == pytest.approx(scene.model.opt.timestep)


@pytest.mark.parametrize("name", ["standing", "boxing", "boxing2", "dance", "jumping_jacks"])
def test_saved_motion_at_simulation_rate(name):
    path = TRAJECTORIES / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"Local trajectory unavailable: {path}")

    scene = SimulationModel(MODEL_PATH)
    motion = ReferenceMotion(path, scene.joint_names)
    with np.load(path, allow_pickle=False) as archive:
        times = archive["timestamps_ms"]
        angles = archive["q_ref"]
    np.testing.assert_allclose(motion.timestamps, (times - times[0]) / 1000)
    np.testing.assert_allclose([motion.sample(t)[0] for t in motion.timestamps], angles, atol=1e-12, rtol=0)

    grid = np.arange(0, motion.duration, scene.model.opt.timestep)
    q, dq = np.asarray([motion.sample(t) for t in grid]).transpose(1, 0, 2)
    assert q.shape == dq.shape == (len(grid), scene.model.nu)
    assert np.isfinite(q).all() and np.isfinite(dq).all()
    right = np.searchsorted(motion.timestamps, grid, side="right")
    a, b = angles[right - 1], angles[right]
    assert np.all(q >= np.minimum(a, b) - 1e-12)
    assert np.all(q <= np.maximum(a, b) + 1e-12)
    limits = scene.model.jnt_range[scene.model.actuator_trnid[:, 0]]
    assert np.all(q >= limits[:, 0] - 1e-8)
    assert np.all(q <= limits[:, 1] + 1e-8)

import mujoco
import numpy as np
import pytest

from melman.pose.skeleton.melman_mapping import compute_foot_contact_points
from melman.sim.simulation import Simulation
from melman.sim.simulation_model import SimulationModel
from melman.sim.standing import MODEL_PATH


@pytest.fixture(scope="module")
def scene():
    return SimulationModel(MODEL_PATH)


def test_reset_restores_standing_and_clears_motion(scene):
    sim = Simulation(scene)
    initial = sim.data.qpos.copy()
    target = sim.reset()
    sim.data.qvel[:] = 0.1
    sim.step(np.full(scene.model.nu, 0.2))
    np.testing.assert_array_equal(sim.reset(), target)
    np.testing.assert_array_equal(sim.data.qpos, initial)
    np.testing.assert_array_equal(sim.data.qvel, 0)
    np.testing.assert_array_equal(sim.data.ctrl, 0)
    np.testing.assert_allclose(compute_foot_contact_points(sim.data)[..., 2], 0, atol=1e-9)
    assert sim.data.time == 0
    # MuJoCo can report touching soles even at zero penetration.
    ground = scene.model.geom("ground").id
    for contact in sim.data.contact:
        assert ground in contact.geom
        assert contact.dist >= -1e-9


def test_custom_reset_accepts_view_and_returns_independent_target(scene):
    sim = Simulation(scene)
    angles = np.linspace(-0.15, 0.15, scene.model.nu)
    sim.data.qpos[7:] = angles
    target = sim.reset(sim.data.qpos[7:])
    np.testing.assert_array_equal(target, angles)
    assert compute_foot_contact_points(sim.data)[..., 2].min() == pytest.approx(0)
    target[:] = 0
    for name, angle in zip(scene.joint_names, angles):
        assert sim.data.joint(name).qpos[0] == angle


def test_independent_states_and_torque_limits(scene):
    a, b = Simulation(scene), Simulation(scene)
    a.step(np.full(scene.model.nu, 10.0))
    assert a.data.time == pytest.approx(scene.model.opt.timestep)
    assert b.data.time == 0
    np.testing.assert_array_equal(b.data.ctrl, 0)
    np.testing.assert_allclose(a.data.actuator_force, scene.model.actuator_ctrlrange[:, 1])


@pytest.mark.parametrize("side,index", [("L", 0), ("R", 1)])
def test_raised_foot_has_no_load(scene, side, index):
    sim = Simulation(scene)
    angles = sim.reset()
    for joint, angle in zip(("Ty", "Sy", "Fy"), (0.35, -0.7, 0.35)):
        angles[scene.joint_names.index(side + joint)] = angle
    sim.reset(angles)
    for _ in range(4):
        sim.step(np.zeros(scene.model.nu))
    forces = sim.get_foot_contact_forces()
    assert forces[index] == 0
    assert forces[1 - index] > 1


def test_self_contact_above_ground_is_not_support(scene):
    sim = Simulation(scene)
    sim.reset(np.zeros(scene.model.nu))
    sim.data.joint("root").qpos[2] += 0.1
    mujoco.mj_forward(scene.model, sim.data)
    assert sim.data.ncon > 0
    np.testing.assert_array_equal(sim.get_foot_contact_forces(), [0, 0])


@pytest.mark.parametrize("method", ["reset", "step"])
@pytest.mark.parametrize("value", [np.zeros(17), np.zeros((18, 1)), np.full(18, np.nan), np.full(18, np.inf)])
def test_invalid_input_preserves_state(scene, method, value):
    sim = Simulation(scene)
    sim.step(np.ones(scene.model.nu))
    before = sim.data.qpos.copy()
    with pytest.raises(ValueError):
        getattr(sim, method)(value)
    np.testing.assert_array_equal(sim.data.qpos, before)
    np.testing.assert_array_equal(sim.data.ctrl, 1)
    assert sim.data.time == pytest.approx(scene.model.opt.timestep)

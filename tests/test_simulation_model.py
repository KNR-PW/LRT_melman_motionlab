from pathlib import Path

import mujoco
import numpy as np
import pytest

from melman.sim.simulation_model import ARM_JOINTS, LEG_JOINTS, JointDynamics, SimulationModel, SimulationModelParams


MODEL_PATH = Path(__file__).resolve().parents[1] / "assets/melman/melman_raw.xml"


def test_motor_order_and_torque_limits():
    scene = SimulationModel(MODEL_PATH)
    model = scene.model
    data = mujoco.MjData(model)
    assert (model.nq, model.nv, model.nu) == (25, 24, 18)
    assert scene.joint_names == tuple(model.joint(i).name for i in range(1, model.njnt))
    np.testing.assert_array_equal(model.actuator_ctrlrange, model.jnt_actfrcrange[1:])
    for sign in (-1, 1):
        data.ctrl[:] = sign * np.linspace(0.1, 10, model.nu)
        mujoco.mj_forward(model, data)
        expected = np.clip(data.ctrl, *model.actuator_ctrlrange.T)
        np.testing.assert_allclose(data.actuator_force, expected)
        np.testing.assert_allclose(data.qfrc_actuator[:6], 0)
        np.testing.assert_allclose(data.qfrc_actuator[6:], expected)


def test_ground_contacts_during_passive_fall():
    model = SimulationModel(MODEL_PATH, SimulationModelParams(ground_friction=0.4)).model
    data = mujoco.MjData(model)
    ground = model.geom("ground").id
    data.qpos[2] += 0.05
    for _ in range(round(0.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        for contact in data.contact:
            if ground in contact.geom and contact.efc_address >= 0:
                assert contact.friction[0] == pytest.approx(0.4)
                assert data.qpos[2] < 0.05
                return
    pytest.fail("No active ground contact during the first 0.5 s")


def test_physics_overrides_leave_root_passive():
    legs = JointDynamics(armature=0.002, damping=0.1, frictionloss=0.03)
    arms = JointDynamics(armature=0.0005, damping=0.02, frictionloss=0.01)
    params = SimulationModelParams(timestep=0.002, gravity=5, legs=legs, arms=arms)
    model = SimulationModel(MODEL_PATH, params).model
    assert model.opt.timestep == params.timestep
    np.testing.assert_allclose(model.opt.gravity, [0, 0, -5])
    for name in ("damping", "armature", "frictionloss"):
        values = getattr(model, f"dof_{name}")
        np.testing.assert_allclose(values[:6], 0)
        for joints, dynamics in ((LEG_JOINTS, legs), (ARM_JOINTS, arms)):
            for joint in joints:
                np.testing.assert_allclose(values[model.joint(joint).dofadr], getattr(dynamics, name))


def test_unset_preserves_mjcf_and_explicit_zero_is_allowed():
    params = SimulationModelParams(legs=JointDynamics(), arms=JointDynamics(armature=0, frictionloss=0.05))
    model = SimulationModel(MODEL_PATH, params).model
    assert model.opt.timestep == 0.001
    np.testing.assert_array_equal(model.dof_frictionloss[:18], 0)
    np.testing.assert_array_equal(model.dof_frictionloss[18:], 0.05)
    np.testing.assert_array_equal(model.dof_armature, 0)


@pytest.mark.parametrize("kwargs", [{"damping": np.nan}, {"armature": -1}, {"frictionloss": -1}, {"armature": np.inf}])
def test_invalid_joint_parameters(kwargs):
    with pytest.raises(ValueError):
        JointDynamics(**kwargs)


def test_invalid_motor_group():
    with pytest.raises(TypeError):
        SimulationModelParams(arms=0.5)


@pytest.mark.parametrize("kwargs", [
    {"timestep": 0}, {"gravity": np.inf}, {"ground_friction": -1},
])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        SimulationModelParams(**kwargs)

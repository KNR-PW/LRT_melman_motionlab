from pathlib import Path

import mujoco
import numpy as np
import pytest

from melman.sim.simulation_model import SimulationModel, SimulationModelParams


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
    for _ in range(250):
        mujoco.mj_step(model, data)
        for contact in data.contact:
            if ground in contact.geom and contact.efc_address >= 0:
                assert contact.friction[0] == pytest.approx(0.4)
                assert data.qpos[2] < 0.05
                return
    pytest.fail("No active ground contact during the first 0.5 s")


def test_physics_overrides_leave_root_passive():
    params = SimulationModelParams(timestep=0.001, gravity=5, damping=0.1, armature=0.002, frictionloss=0.03)
    model = SimulationModel(MODEL_PATH, params).model
    assert model.opt.timestep == params.timestep
    np.testing.assert_allclose(model.opt.gravity, [0, 0, -5])
    for values, expected in (
        (model.dof_damping, params.damping),
        (model.dof_armature, params.armature),
        (model.dof_frictionloss, params.frictionloss),
    ):
        np.testing.assert_allclose(values[:6], 0)
        np.testing.assert_allclose(values[6:], expected)


@pytest.mark.parametrize("kwargs", [
    {"timestep": 0}, {"gravity": np.inf}, {"ground_friction": -1},
    {"damping": np.nan}, {"armature": -1}, {"frictionloss": -1},
])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        SimulationModelParams(**kwargs)

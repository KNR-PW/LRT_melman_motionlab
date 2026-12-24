from pathlib import Path

import mujoco
import numpy as np
import pytest

from melman.control.pd_controller import PDController
from melman.sim.simulation_model import SimulationModel


MODEL_PATH = Path(__file__).resolve().parents[1] / "assets/melman/melman_raw.xml"


@pytest.fixture(scope="module")
def model():
    return SimulationModel(MODEL_PATH).model


@pytest.fixture
def data(model):
    return mujoco.MjData(model)


def test_matching_state_ignores_floating_base(model, data):
    controller = PDController(model, 15, 0.5)
    data.qpos[:7] = [1, 2, 3, 0, 0, 0, 1]
    data.qvel[:6] = 4
    data.qpos[7:] = np.linspace(-0.2, 0.2, model.nu)
    data.qvel[6:] = np.linspace(0.5, -0.5, model.nu)
    np.testing.assert_array_equal(controller.compute(data, data.qpos[7:], data.qvel[6:]), np.zeros(model.nu))


def test_position_error_and_damping(model, data):
    controller = PDController(model, 15, 0.5)
    target = np.zeros(model.nu)
    target[:2] = [0.5, -0.5]
    data.qpos[7:9] = [0.2, -0.2]
    data.qvel[6:10] = [0.4, -0.4, 1, -1]
    torques = controller.compute(data, target)
    np.testing.assert_allclose(torques[:4], [4.3, -4.3, -0.5, 0.5])
    np.testing.assert_array_equal(torques[4:], 0)
    np.testing.assert_array_equal(data.ctrl, 0)


def test_individual_gains_and_reference_velocity(model, data):
    kp = np.arange(1, model.nu + 1)
    kd = np.linspace(0.1, 0.5, model.nu)
    controller = PDController(model, kp, kd)
    data.qpos[7:] = 0.05
    data.qvel[6:] = 0.3
    target = np.full(model.nu, 0.15)
    velocity = np.full(model.nu, -0.2)
    np.testing.assert_allclose(controller.compute(data, target, velocity), kp * 0.1 - kd * 0.5)


@pytest.mark.parametrize("sign", [-1, 1])
def test_saturation_and_applied_torques(model, data, sign):
    controller = PDController(model, 50, 0)
    data.ctrl[:] = controller.compute(data, np.full(model.nu, sign))
    expected = sign * np.array([6.0] * 12 + [2.5] * 6)
    np.testing.assert_allclose(data.ctrl, expected)
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.qfrc_actuator[:6], 0)
    np.testing.assert_allclose(data.qfrc_actuator[6:], expected)


@pytest.mark.parametrize("key", ["kp", "kd"])
@pytest.mark.parametrize("value", [-0.1, np.inf, np.nan, np.ones(17)])
def test_invalid_gains(model, key, value):
    gains = dict(kp=10, kd=0.1)
    gains[key] = value
    with pytest.raises(ValueError):
        PDController(model, **gains)


@pytest.mark.parametrize("key", ["q_ref", "dq_ref"])
@pytest.mark.parametrize("value", [np.zeros(17), np.zeros((18, 1)), np.full(18, np.nan), np.full(18, np.inf)])
def test_invalid_reference(model, data, key, value):
    controller = PDController(model, 10, 0.1)
    refs = dict(q_ref=np.zeros(model.nu), dq_ref=None)
    refs[key] = value
    with pytest.raises(ValueError):
        controller.compute(data, **refs)

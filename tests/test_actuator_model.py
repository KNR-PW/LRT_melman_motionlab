import mujoco
import numpy as np
import pytest

from melman.control.pd_controller import PDController
from melman.sim.actuator_model import ActuatorModel
from melman.sim.simulation import Simulation
from melman.sim.simulation_model import ARM_JOINTS, LEG_JOINTS, SimulationModel
from melman.sim.standing import MODEL_PATH


@pytest.fixture(scope="module")
def scene():
    return SimulationModel(MODEL_PATH)


def test_urdf_limits_follow_motor_order(scene, tmp_path):
    limits = dict.fromkeys(LEG_JOINTS, 6.597) | dict.fromkeys(ARM_JOINTS, 5.76)
    np.testing.assert_allclose(scene.velocity_limits, [limits[name] for name in scene.joint_names])
    path = tmp_path / "test.urdf"
    joints = [f'<joint name="{name}"><limit velocity="{i+1}"/></joint>' for i, name in enumerate(scene.joint_names)]
    path.write_text("<robot>" + "".join(reversed(joints)) + '<joint name="unused"/></robot>')
    np.testing.assert_array_equal(scene._load_velocity_limits(path), np.arange(1, 19))


@pytest.mark.parametrize("value", [None, "0", "-1", "nan", "inf", "unknown"])
def test_bad_urdf_speeds(scene, tmp_path, value):
    path = tmp_path / "test.urdf"
    path.write_text('<robot><joint name="LTz"><limit velocity="' + str(value) + '"/></joint></robot>' if value else "<robot/>")
    with pytest.raises(ValueError):
        scene._load_velocity_limits(path)


@pytest.mark.parametrize("fraction,low,high", [(0, -1, 1), (0.5, -1, 0.5), (1, -1, 0), (1.2, -1, 0)])
@pytest.mark.parametrize("sign", [1, -1])
def test_drive_brake_and_symmetry(scene, fraction, low, high, sign):
    motor = ActuatorModel(scene.model, scene.velocity_limits)
    lower, upper = motor.compute_torque_limits(sign * fraction * scene.velocity_limits)
    if sign < 0:
        low, high = -high, -low
    np.testing.assert_allclose(lower, low * motor.torque_max)
    np.testing.assert_allclose(upper, high * motor.torque_max)


def test_step_uses_measured_speed_for_mixed_commands(scene):
    sim = Simulation(scene)
    sim.data.qvel[:6] = 0.1
    sim.data.qvel[sim.actuator_model.qvel_indices] = scene.velocity_limits * np.tile([0.75, -1.2, 0.5], 6)
    request = np.tile([5., -4., -1.], 6)
    sim.step(request)
    expected = [1.5, 0, -1] * 4 + [0.625, 0, -1] * 2
    np.testing.assert_allclose(sim.data.ctrl, expected)
    np.testing.assert_allclose(sim.data.actuator_force, expected)
    np.testing.assert_array_equal(request, np.tile([5., -4., -1.], 6))


@pytest.mark.parametrize("value", [np.ones(17), np.ones((18, 1)), np.full(18, np.nan), np.full(18, np.inf)])
def test_bad_limits_velocities_and_requests(scene, value):
    with pytest.raises(ValueError):
        ActuatorModel(scene.model, value)
    sim = Simulation(scene)
    with pytest.raises(ValueError):
        sim.actuator_model.compute_torque_limits(value)
    with pytest.raises(ValueError):
        sim.actuator_model.compute(sim.data, value)


@pytest.mark.parametrize("speed", [0, -1])
def test_nonpositive_speed_limit(scene, speed):
    with pytest.raises(ValueError):
        ActuatorModel(scene.model, np.full(18, speed))


@pytest.fixture
def isolated_joint():
    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <option timestep="0.001" gravity="0 0 0"/>
          <worldbody><body>
            <joint name="hinge" type="hinge"/>
            <inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
          </body></worldbody>
          <actuator><motor joint="hinge" ctrllimited="true" ctrlrange="-2.5 2.5"/></actuator>
        </mujoco>
    """)
    return model, mujoco.MjData(model), ActuatorModel(model, np.array([5.76]))


@pytest.mark.parametrize("sign", [-1, 1])
def test_unloaded_motor_reaches_no_load_speed_then_brakes(isolated_joint, sign):
    model, data, motor = isolated_joint
    for _ in range(500):
        data.ctrl[:] = motor.compute(data, np.array([sign * 2.5]))
        mujoco.mj_step(model, data)
        assert 0 < sign * data.qvel[0] <= 5.76
    assert data.qvel[0] == pytest.approx(sign * 5.76)
    assert abs(data.actuator_force[0]) < 1e-6
    data.ctrl[:] = motor.compute(data, np.array([-sign * 2.5]))
    mujoco.mj_step(model, data)
    assert data.actuator_force[0] == -sign * 2.5
    assert abs(data.qvel[0]) < 5.76


def test_isolated_joint_pd_step_response(isolated_joint):
    model, data, motor = isolated_joint
    pd = PDController(model, kp=10, kd=0.5)
    limited = False
    for _ in range(1000):
        request = pd.compute(data, np.array([1.0]))
        data.ctrl[:] = motor.compute(data, request)
        limited |= abs(data.ctrl[0] - request[0]) > 1e-8
        mujoco.mj_step(model, data)
    assert limited
    assert data.qpos[0] == pytest.approx(1.0, abs=1e-5)
    assert abs(data.qvel[0]) < 1e-4

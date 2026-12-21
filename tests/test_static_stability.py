import mujoco
import numpy as np
import pytest

from melman.pose.skeleton.melman_mapping import get_foot_contact_points
from melman.robot.floating_base import load_floating_model
from melman.stability.static_stability import (
    analyze_static_stability,
    compute_center_of_mass,
    compute_foot_contact_points,
    evaluate_support,
    compute_stability_margin,
    compute_support_points,
    compute_support_polygon,
)


def test_com_and_world_corners_under_rigid_motion(kinematics):
    model = load_floating_model(kinematics.mj_model_path)
    data = mujoco.MjData(model)
    assert model.body_mass.sum() == pytest.approx(4.039)
    mujoco.mj_forward(model, data)
    neutral = compute_center_of_mass(model, data)
    data.qpos[7:] = np.linspace(-0.2, 0.3, model.nq - 7)
    mujoco.mj_forward(model, data)
    com = compute_center_of_mass(model, data)
    assert not np.allclose(neutral, com)
    np.testing.assert_allclose(com, model.body_mass @ data.xipos / model.body_mass.sum())
    kinematics.forward_kinematics(data.qpos[7:])
    corners = get_foot_contact_points(kinematics)
    data.qpos[:3] = [0.2, -0.5, 0.05]
    data.qpos[3:7] = [0.8, 0.0, 0.6, 0.0]
    mujoco.mj_forward(model, data)
    rotation = data.body("base_link").xmat.reshape(3, 3)
    np.testing.assert_allclose(compute_center_of_mass(model, data), rotation @ com + data.qpos[:3])
    np.testing.assert_allclose(compute_foot_contact_points(data), corners @ rotation.T + data.qpos[:3])


def test_neutral_pose_with_soles_on_floor(kinematics):
    model = load_floating_model(kinematics.mj_model_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    data.qpos[2] -= compute_foot_contact_points(data)[:, :, 2].min()
    mujoco.mj_forward(model, data)
    frame = analyze_static_stability(model, data)
    assert frame["status"] == "INSIDE"
    assert frame["support_area"] == pytest.approx(0.134 * 0.152)
    assert frame["stability_margin"] == pytest.approx(0.054614, abs=1e-6)
    mask = np.array([[True] * 4, [False] * 4])
    left = evaluate_support(frame["com"], frame["contact_points"], mask, None, 0.005)
    assert left["support_area"] == pytest.approx(0.134 * 0.072)
    assert left["status"] == "OUTSIDE"


def test_geometric_support_selects_individual_corners():
    corners = np.arange(24, dtype=float).reshape(2, 4, 3)
    corners[:, :, 2] = [[-0.005, 0.005, 0.006, -0.006], [0, 0, 0, 0]]
    points = compute_support_points(corners)
    assert points.shape == (6, 2)
    np.testing.assert_array_equal(points[:2], corners[0, :2, :2])


@pytest.mark.parametrize("n", [0, 1, 2, 3, 8])
def test_degenerate_support(n):
    points = np.column_stack((np.arange(n), np.arange(n)))
    assert compute_support_polygon(points) is None
    assert np.isnan(compute_stability_margin(np.zeros(3), None))


@pytest.mark.parametrize("x,margin", [(0, 1), (0.5, 0.5), (1, 0), (1.5, -0.5)])
def test_margin_invariant_to_translation(x, margin):
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [1, 1]])
    for offset in (np.zeros(2), np.array([3, -5])):
        hull = compute_support_polygon(square + offset)
        assert len(hull.vertices) == 4
        com = np.r_[np.array([x, 0]) + offset, 0.3]
        assert compute_stability_margin(com, hull) == pytest.approx(margin)


def test_excessive_penetration_is_not_flight(kinematics):
    model = load_floating_model(kinematics.mj_model_path)
    data = mujoco.MjData(model)
    contact = np.zeros(2, dtype=bool)
    for height, status in [(0.1, "FLIGHT"), (-0.1, "EXCESSIVE_PENETRATION")]:
        data.qpos[2] = height
        mujoco.mj_forward(model, data)
        assert analyze_static_stability(model, data, contact)["status"] == status
    data.qpos[2] = 0.1
    mujoco.mj_forward(model, data)
    assert analyze_static_stability(model, data)["status"] == "NO_SUPPORT"

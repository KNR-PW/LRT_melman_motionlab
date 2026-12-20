from unittest.mock import patch

import numpy as np
import pytest

from melman.pose.skeleton.melman_mapping import get_foot_contact_points, map_robotq_to_skeleton, melman_tpose
from melman.retargeting.proximity_weights import compute_proximity_weights
from melman.retargeting.retarget_sequence import RetargetSequence
from melman.retargeting.retargeting_cost import RetargetingCost
from melman.retargeting.retargeting_solver import RetargetingSolver, RetargetingSolverParams
from melman.retargeting.stability_weights import compute_stability_weights
from melman.stability.static_stability import compute_center_of_mass, compute_margin_geometry, compute_stability_margin, compute_support_polygon


def numerical_jacobian(function, x, step=1e-6):
    return np.column_stack([(function(x + d) - function(x - d)) / (2 * step) for d in np.eye(x.size) * step])


def test_motion_weight_and_flight():
    t = np.arange(10) * 0.1
    xyz = np.column_stack((0.4 * t ** 2, t, t * 0))
    contact = np.tile([True, False], (10, 1))
    contact[4] = False
    soft = np.tile([0.8, 0.1], (10, 1))
    weights = compute_stability_weights(xyz, t * 1000, contact, soft, sigma=0)
    assert weights[4] == 0
    np.testing.assert_allclose(weights[[2, 3, 5, 6, 7]], 0.8 ** 2 / 2)
    faster = compute_stability_weights(xyz * 2, t * 1000, contact, soft, sigma=0)
    assert faster[3] < weights[3]


@pytest.mark.parametrize("n", [1, 2, 10])
def test_constant_motion_and_gaps(n):
    xyz = np.ones((n, 3))
    contact = np.ones((n, 2), dtype=bool)
    if n > 2:
        xyz[4] = np.nan
        xyz[5:] += 100
    weights = compute_stability_weights(xyz, np.arange(n) * 40, contact, contact.astype(float))
    np.testing.assert_allclose(weights, np.isfinite(xyz).all(axis=1))


@pytest.mark.parametrize("arg,value", [("sigma", -1), ("acceleration_scale", 0), ("contact_weights", np.full((3, 2), np.nan)), ("timestamps_ms", np.ones(3)), ("foot_contact", np.ones((3, 2)))])
def test_invalid_weights(arg, value):
    args = dict(pelvis_positions=np.ones((3, 3)), timestamps_ms=np.arange(3) * 40, foot_contact=np.ones((3, 2), bool), contact_weights=np.ones((3, 2)))
    args[arg] = value
    with pytest.raises(ValueError):
        compute_stability_weights(**args)


@pytest.mark.parametrize("key,value", [("stability_scale", -1), ("stability_scale", np.nan), ("stability_margin", np.inf), ("stability_margin", -0.01)])
def test_invalid_balance_parameters(kinematics, key, value):
    pose = melman_tpose(kinematics)
    with pytest.raises(ValueError, match=key):
        RetargetingCost(kinematics, pose, pose, **{key: value})


@pytest.mark.parametrize("margin,deficit", [(0.05, 0), (0.01, 0), (0.005, 0.005), (0, 0.01), (-0.02, 0.03)])
def test_squared_hinge(cost, margin, deficit):
    assert cost.stability_cost(margin) == pytest.approx((deficit / cost.robot_reference_height) ** 2)


def test_com_jacobian(kinematics):
    def com(x):
        kinematics.forward_kinematics(x)
        return compute_center_of_mass(kinematics.model, kinematics.data)

    q = np.linspace(-0.2, 0.3, kinematics.model.nq)
    com(q)
    np.testing.assert_allclose(kinematics.compute_com_jacobian(), numerical_jacobian(com, q), atol=1e-8)


@pytest.mark.parametrize("xy", [[0.04, 0.01], [0.099, 0.01], [0.1, 0.01], [0.23, -0.04], [0.23, 0.17]])
def test_moving_edge_derivatives(cost, xy):
    mask = np.array([[True, False, False, True], [False, True, True, False]])
    points = np.array([[0.1, 0.08], [-0.1, -0.08], [-0.1, 0.08], [0.1, -0.08]])
    com = np.array(xy)
    geometry = compute_margin_geometry(com, points)
    assert geometry[0] == pytest.approx(compute_stability_margin(np.r_[com, 0], compute_support_polygon(points)))
    gc, gp = cost.stability_gradient(*geometry, mask, np.eye(3))
    np.testing.assert_allclose(gc + gp.sum(axis=(0, 1)), 0, atol=1e-12)
    np.testing.assert_array_equal(gp[~mask], 0)

    def evaluate(x):
        return cost.stability_cost(compute_margin_geometry(x[:2], x[2:].reshape(-1, 2))[0])

    expected = numerical_jacobian(evaluate, np.r_[com, points.ravel()])
    np.testing.assert_allclose(np.r_[gc[:2], gp[mask, :2].ravel()], expected.ravel(), atol=1e-8)


@pytest.mark.parametrize("feet", [[True, False], [False, True], [True, True]])
def test_integrated_gradient_all_joints(kinematics, cost, feet):
    ref = melman_tpose(kinematics)
    weights, ground = compute_proximity_weights(ref, 1, cost.connections)
    q = np.linspace(-0.2, 0.23, kinematics.model.nq)
    rotation = np.array([[0, -1, 0], [0.8, 0, -0.6], [0.6, 0, 0.8]])
    mask = np.repeat(np.array(feet)[:, None], 4, axis=1)
    args = dict(world_skeleton=ref, rotation=rotation, root_height=0.25, ground_weights=ground, contact_weights=np.ones(2))
    stability = dict(support_mask=mask, stability_weight=0.65)
    pose = map_robotq_to_skeleton(q, kinematics)
    baseline, dh = cost.gradient(pose, ref, weights, **args)
    grad, new_dh = cost.gradient(pose, ref, weights, **args, **stability)
    assert new_dh == dh
    assert np.linalg.norm(grad - baseline) > 1e-4

    def objective(x):
        return cost.compute(map_robotq_to_skeleton(x, kinematics), ref, weights, **args, **stability)

    np.testing.assert_allclose(grad, numerical_jacobian(objective, q).ravel(), atol=1e-7, rtol=1e-5)


def test_solver_freezes_mask_after_early_convergence(kinematics, cost):
    pose = map_robotq_to_skeleton(cost.q_rest, kinematics)
    cost.ground_scale = 0
    weights, ground = compute_proximity_weights(pose, 0, cost.connections)
    solver = RetargetingSolver(RetargetingSolverParams(10, 0.001), cost)
    args = dict(world_skeleton=pose, rotation=np.eye(3), ground_weights=ground, contact_weights=np.ones(2))
    mask = np.array([[True] * 4, [False] * 4])
    with patch.object(solver, "_compute_support_mask", return_value=mask) as select, patch.object(cost, "gradient", wraps=cost.gradient) as gradient:
        q, _, _, frozen = solver.solve(cost.q_rest, pose, weights, stability_weight=1, **args)
    assert frozen is mask
    assert select.call_count == 1
    masks = [call.kwargs["support_mask"] for call in gradient.call_args_list]
    assert masks[0] is None and len(masks) > 1
    assert all(m is mask for m in masks[1:])
    assert not np.array_equal(q, cost.q_rest)


def test_solver_rejects_bad_support(kinematics, cost):
    pose = map_robotq_to_skeleton(cost.q_rest, kinematics)
    solver = RetargetingSolver(RetargetingSolverParams(3, 0.001), cost)
    h = pose.PELVIS[2] - get_foot_contact_points(kinematics)[0, 0, 2]
    assert solver._compute_support_mask(pose, np.eye(3), h).all()
    for delta in [-0.006, 0.006]:
        assert solver._compute_support_mask(pose, np.eye(3), h + delta) is None
    assert compute_margin_geometry(np.ones(2), np.zeros((3, 2))) is None


def test_sequence_mask_matches_reported_cost_and_disables_in_flight(kinematics, cost):
    pose = map_robotq_to_skeleton(cost.q_rest, kinematics)
    solver = RetargetingSolver(RetargetingSolverParams(10, 0.001), cost)
    contacts = np.array([[True, True], [False, False]])
    with patch.object(cost, "compute", wraps=cost.compute) as compute:
        result = RetargetSequence(solver, contact_sigma=0).solve(np.array([0, 40]), [pose, pose], contacts)
    np.testing.assert_array_equal(result["stability_weights"], [1, 0])
    mask = compute.call_args_list[0].kwargs["support_mask"]
    assert mask is not None
    np.testing.assert_array_equal(result["stability_support_masks"][0], mask)
    assert compute.call_args_list[1].kwargs["support_mask"] is None
    assert not result["stability_support_masks"][1].any()
    cost.stability_scale = 0
    off = RetargetSequence(solver).solve(np.array([0]), [pose], contacts[:1])
    assert not off["stability_support_masks"].any()


def test_stability_only_and_disabled_terms(kinematics):
    pose = melman_tpose(kinematics)
    cost = RetargetingCost(kinematics, pose, pose, contact_scale=0, penetration_scale=0, sliding_scale=0, ground_scale=0)
    weights, ground = compute_proximity_weights(pose, 0, cost.connections)
    robot = map_robotq_to_skeleton(cost.q_rest, kinematics)
    args = dict(world_skeleton=pose, rotation=np.eye(3), root_height=0.25, ground_weights=ground)
    left = np.array([[True] * 4, [False] * 4])
    baseline = cost.compute(robot, pose, weights, **args)
    full = cost.compute(robot, pose, weights, **args, support_mask=left, stability_weight=1)
    half = cost.compute(robot, pose, weights, **args, support_mask=left, stability_weight=0.5)
    assert full > baseline
    assert half == pytest.approx((baseline + full) / 2)
    before, _ = cost.gradient(robot, pose, weights, **args)
    after, _ = cost.gradient(robot, pose, weights, **args, support_mask=left, stability_weight=1)
    assert not np.allclose(before, after)
    for mask, w in [(left, 0), (None, 1), (np.zeros_like(left), 1), (np.ones_like(left), 1)]:
        assert cost.compute(robot, pose, weights, **args, support_mask=mask, stability_weight=w) == baseline
        np.testing.assert_array_equal(cost.gradient(robot, pose, weights, **args, support_mask=mask, stability_weight=w)[0], before)

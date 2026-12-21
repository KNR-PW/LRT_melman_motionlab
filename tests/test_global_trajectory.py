from dataclasses import fields, replace

import numpy as np
import pytest

from melman.pose.skeleton.melman_mapping import get_foot_contact_points, map_robotq_to_skeleton
from melman.retargeting.optimize_trajectory import prepare_trajectory
from melman.retargeting.retarget_sequence import RetargetSequence
from melman.retargeting.retargeting_solver import RetargetingSolver, RetargetingSolverParams
from melman.retargeting.trajectory_cost import TrajectoryCost
from melman.retargeting.trajectory_optimizer import TrajectoryOptimizer


def central_difference(function, Q, step=1e-6):
    derivative = np.zeros_like(Q)
    for index in np.ndindex(Q.shape):
        offset = np.zeros_like(Q)
        offset[index] = step
        derivative[index] = (function(Q + offset) - function(Q - offset)) / (2 * step)
    return derivative


def sequence(cost, contacts):
    kin = cost.kin
    pose = map_robotq_to_skeleton(cost.q_rest, kin)
    z = -get_foot_contact_points(kin)[0, 0, 2]
    targets = [replace(pose, **{f.name: getattr(pose, f.name) + [i * 0.003, 0, z] for f in fields(pose)}) for i in range(len(contacts))]
    times = np.cumsum([0, 32, 45, 37, 39, 43, 42][:len(contacts)])
    solver = RetargetingSolver(RetargetingSolverParams(4, 0.002), cost)
    data = RetargetSequence(solver, contact_sigma=0).solve(times, targets, contacts)
    return data, targets


@pytest.mark.parametrize("times", [[0], [0, 25], [0, 22, 75, 120, 171]])
@pytest.mark.parametrize("term", ["velocity", "acceleration"])
def test_temporal_finite_differences(cost, times, term):
    obj = TrajectoryCost(cost, times)
    Q = np.random.default_rng(7).normal(0, 0.15, obj.shape)
    value = getattr(obj, term + "_cost")
    exact = getattr(obj, term + "_gradient")(Q)
    np.testing.assert_allclose(exact, central_difference(value, Q), atol=1e-3, rtol=2e-6)
    np.testing.assert_allclose(exact.sum(axis=0), 0, atol=1e-8)


@pytest.mark.parametrize("v,a", [(0, 0), (0.25, 0), (-0.3, 0.4)])
def test_exact_temporal_polynomials(cost, v, a):
    obj = TrajectoryCost(cost, [0, 27, 55, 96, 142])
    t = obj.timestamps[:, None]
    Q = np.repeat(v * t + 0.5 * a * t**2, 18, axis=1)
    np.testing.assert_allclose(obj._acceleration(Q), a, atol=1e-12)
    np.testing.assert_allclose(obj._velocity(Q), np.repeat(v + a * (t[:-1] + t[1:]) / 2, 18, axis=1))
    assert obj.acceleration_cost(Q) == pytest.approx(3 * 18 * a**2)


def test_jump_changes_neighbors_and_respects_gaps(cost):
    obj = TrajectoryCost(cost, np.arange(5) * 1000)
    Q = np.zeros(obj.shape)
    Q[2, 0] = 1
    np.testing.assert_array_equal(obj.velocity_gradient(Q)[:, 0], [0, -2, 4, -2, 0])
    np.testing.assert_array_equal(obj.acceleration_gradient(Q)[:, 0], [2, -8, 12, -8, 2])
    gap = TrajectoryCost(cost, np.arange(5) * 1000, [{}, {}, None, {}, {}])
    Q[2] = np.nan
    Q[3:] = 2
    assert gap.velocity_cost(Q) == gap.acceleration_cost(Q) == 0
    np.testing.assert_array_equal(gap.velocity_gradient(Q), 0)
    np.testing.assert_array_equal(gap.acceleration_gradient(Q), 0)


@pytest.mark.parametrize("times", [[], [np.nan], [0, 0], [50, 20], [[1, 2]]])
def test_bad_clock(cost, times):
    with pytest.raises(ValueError):
        TrajectoryCost(cost, times)


@pytest.mark.parametrize("feet", [[False, False], [True, False], [False, True], [True, True]])
def test_global_gradient_all_angles_and_height_minimum(cost, feet):
    contacts = np.tile(feet, (3, 1))
    data, targets = sequence(cost, contacts)
    data["stability_support_masks"][:] = contacts[:, :, None]
    # Keep the hinge active even for a broad two-foot polygon.
    cost.stability_margin = 0.13
    prepared, obj = prepare_trajectory(data, targets, contacts, cost)
    Q = data["q_ref"] + np.random.default_rng(19).normal(0, 0.046, obj.shape)
    masks = prepared["stability_support_masks"].copy()
    total, analytic = obj.compute_and_gradient(Q)
    np.testing.assert_allclose(analytic, central_difference(obj.compute, Q), atol=1e-6, rtol=1e-5)
    np.testing.assert_array_equal(prepared["stability_support_masks"], masks)
    rebuilt = obj.rebuild_trajectory(prepared, Q)
    assert total == pytest.approx(rebuilt["cost"].sum())
    spatial = 0
    for i, frame in enumerate(obj.frames):
        robot = map_robotq_to_skeleton(Q[i], cost.kin)
        R = frame["rotation"]
        root = rebuilt["base_position"][i] + R @ robot.PELVIS
        _, dh = cost.gradient(robot, q=Q[i], root_height=root[2], **frame)
        assert abs(dh) < 1e-8
        feet_xy = cost._foot_xy(get_foot_contact_points(cost.kin), robot.PELVIS, R)
        xy = cost.optimal_root_xy(feet_xy, frame["foot_anchors"], frame["sliding_weights"], frame["root_xy_target"])
        np.testing.assert_allclose(root[:2], xy, atol=1e-12)
        spatial += cost.compute(robot, q=Q[i], root_height=root[2], **frame)
    assert total == pytest.approx(spatial + cost.velocity_scale * obj.velocity_cost(Q) + cost.acceleration_scale * obj.acceleration_cost(Q))


@pytest.mark.parametrize("scale", ["velocity_scale", "acceleration_scale", "contact_scale", "stability_scale", "penetration_scale", "joint_scale", "sliding_scale", "ground_scale"])
def test_disabled_term_directional_derivative(cost, scale):
    fc = np.tile([True, True], (3, 1))
    data, targets = sequence(cost, fc)
    setattr(cost, scale, 0)
    _, obj = prepare_trajectory(data, targets, fc, cost)
    rng = np.random.default_rng(433)
    Q = rng.normal(0, 0.04, obj.shape)
    direction = rng.normal(size=obj.shape)
    _, grad = obj.compute_and_gradient(Q)
    numeric = (obj.compute(Q + 1e-6 * direction) - obj.compute(Q - 1e-6 * direction)) / 2e-6
    assert np.sum(grad * direction) == pytest.approx(numeric, abs=1e-6, rel=1e-5)


def test_legacy_replays_lock_release_and_xy_targets(cost):
    contacts = np.array([[1, 0], [1, 1], [1, 1], [0, 1], [1, 0], [1, 0]], dtype=bool)
    data, targets = sequence(cost, contacts)
    keys = ("foot_anchors", "sliding_weights", "root_xy_targets")
    legacy = {key: value for key, value in data.items() if key not in keys}
    restored, obj = prepare_trajectory(legacy, targets, contacts, cost)
    for key in keys:
        np.testing.assert_allclose(data[key], restored[key], atol=1e-12)
    updated = obj.rebuild_trajectory(restored, data["q_ref"])
    np.testing.assert_allclose(updated["base_position"], data["base_position"], atol=1e-12)
    np.testing.assert_allclose(updated["cost"], data["cost"], atol=1e-10)


def test_reactivating_stability_restores_geometric_support_only_in_contact(cost):
    contacts = np.array([[True, True], [False, False]])
    cost.stability_scale = 0
    data, targets = sequence(cost, contacts)
    assert not data["stability_support_masks"].any()
    cost.stability_scale = 2
    restored, obj = prepare_trajectory(data, targets, contacts, cost)
    assert obj.frames[0]["support_mask"].all()
    assert obj.frames[1]["support_mask"] is None
    assert not data["stability_support_masks"].any()
    assert restored["stability_support_masks"][0].all()


def test_temporal_history_cannot_be_charged_twice(cost):
    with pytest.raises(ValueError, match="local temporal"):
        TrajectoryCost(cost, [0, 40], [{}, {"q_prev": cost.q_rest, "dt": 0.04}])


@pytest.mark.parametrize("bad", ["timestamps_ms", "base_position", "base_quat", "joint_names", "valid", "stability_weights", "foot_contact"])
def test_reject_inconsistent_archives(cost, bad):
    contacts = np.ones((3, 2), dtype=bool)
    data, targets = sequence(cost, contacts)
    if bad == "timestamps_ms":
        data[bad] = data[bad][:-1]
    elif bad == "joint_names":
        data[bad] = data[bad][::-1]
    elif bad in ("foot_contact", "valid", "base_quat"):
        data[bad] = np.zeros_like(data[bad])
    else:
        data[bad][0] = np.nan
    with pytest.raises(ValueError):
        prepare_trajectory(data, targets, contacts, cost)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_lbfgsb_improves_feasible_start_and_skips_nan(cost, n):
    fc = np.ones((n, 2), dtype=bool)
    data, targets = sequence(cost, fc)
    start = data["q_ref"].copy()
    start[0, 0] = cost.kin.model.jnt_range[0, 0]
    if n == 5:
        data["valid"][2] = False
        start[2] = np.nan
    _, obj = prepare_trajectory(data, targets, fc, cost)
    before = start.copy()
    Q, result = TrajectoryOptimizer(obj, 8).optimize(start)
    assert result.nit > 0 and result.nfev >= result.nit
    np.testing.assert_equal(before, start)
    assert result.initial_cost == pytest.approx(obj.compute(start))
    assert obj.compute(Q) == pytest.approx(result.fun)
    assert result.fun < result.initial_cost
    limits = cost.kin.model.jnt_range
    assert np.all(Q[obj.valid] >= limits[:, 0]) and np.all(Q[obj.valid] <= limits[:, 1])
    if n == 5:
        assert np.isnan(Q[2]).all()
        np.testing.assert_array_equal(obj.compute_and_gradient(Q)[1][2], 0)
    Q[0, 0] = np.nan
    with pytest.raises(ValueError):
        TrajectoryOptimizer(obj).optimize(Q)

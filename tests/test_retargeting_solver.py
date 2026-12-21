from dataclasses import fields, replace
from unittest.mock import patch

import numpy as np
import pytest

from melman.pose.skeleton.melman_mapping import map_robotq_to_skeleton, melman_tpose
from melman.pose.skeleton.skeleton import COMPLETE_CONNECTIONS, RETARGETING_CONNECTIONS
from melman.retargeting.contact_weights import compute_contact_weights
from melman.retargeting.proximity_weights import compute_proximity_weights
from melman.retargeting.retarget_sequence import RetargetSequence
from melman.retargeting.retargeting_cost import RetargetingCost
from melman.retargeting.retargeting_solver import (
    RetargetingSolver,
    RetargetingSolverParams,
)


@pytest.mark.parametrize("contacts", [(False, False), (True, False), (False, True), (True, True), (0.35, 0.85)])
def test_solver_returns_height_for_final_pose(kinematics, cost, contacts):
    q = kinematics.model.qpos0.copy()
    target = map_robotq_to_skeleton(q + 0.2, kinematics)
    world = type(target)(**{f.name: getattr(target, f.name) + [0, 0, 0.15] for f in fields(target)})
    weights, ground = compute_proximity_weights(world, 1.0, cost.connections)
    solver = RetargetingSolver(RetargetingSolverParams(5, 0.002), cost)
    options = dict(world_skeleton=world, rotation=np.eye(3), ground_weights=ground, contact_weights=np.array(contacts))
    initial = map_robotq_to_skeleton(q, kinematics)
    h0 = cost.optimal_root_height(initial, world, np.eye(3), ground, options["contact_weights"])
    before = cost.compute(initial, target, weights, root_height=h0, **options)
    result, h, _, _ = solver.solve(q, target, weights, **options)
    np.testing.assert_array_equal(kinematics.data.qpos, result)
    final = map_robotq_to_skeleton(result, kinematics)
    assert cost.compute(final, target, weights, root_height=h, **options) < before
    _, grad_h = cost.gradient(final, target, weights, root_height=h, **options)
    assert grad_h == pytest.approx(0.0, abs=1e-10)
    with pytest.raises(ValueError, match="positive ground weights"):
        cost.optimal_root_height(final, world, np.eye(3), np.zeros_like(ground))


def test_solve_recovers_reachable_pose_and_updates_kinematics(kinematics, cost):
    q_initial = kinematics.model.qpos0.copy()
    initial_snapshot = q_initial.copy()
    target_q = q_initial + np.linspace(-0.35, 0.35, q_initial.size)
    target = map_robotq_to_skeleton(target_q, kinematics)
    initial_pose = map_robotq_to_skeleton(q_initial, kinematics)
    solver = RetargetingSolver(
        RetargetingSolverParams(iterations=1500, rate=0.002),
        cost,
    )

    weights, ground = compute_proximity_weights(target, 0.0)
    result, _, _, _ = solver.solve(q_initial, target, weights, world_skeleton=target, rotation=np.eye(3), ground_weights=ground)

    np.testing.assert_array_equal(q_initial, initial_snapshot)
    np.testing.assert_array_equal(kinematics.data.qpos, result)
    final_pose = map_robotq_to_skeleton(result, kinematics)

    def point_rmse(pose):
        errors = [getattr(pose, field.name) - getattr(target, field.name)
                  for field in fields(target)]
        return np.sqrt(np.mean(np.sum(np.square(errors), axis=1)))

    assert point_rmse(initial_pose) > 0.01
    assert point_rmse(final_pose) < 0.002


def test_contact_smoothing_preserves_bounds_and_independent_feet():
    contacts = np.ones((24, 2), dtype=bool)
    contacts[12:, 0] = False
    raw = compute_contact_weights(contacts, sigma=0)
    np.testing.assert_array_equal(raw, contacts)
    assert raw.dtype == float
    smoothed = compute_contact_weights(contacts, sigma=2)
    assert np.all((smoothed >= 0) & (smoothed <= 1))
    np.testing.assert_allclose(smoothed[:, 1], 1)
    assert 0 < smoothed[12, 0] < 0.5 < smoothed[11, 0] < 1


@pytest.mark.parametrize("sigma", [-1.0, np.nan, np.inf])
def test_sequence_rejects_invalid_contact_sigma(cost, sigma):
    solver = RetargetingSolver(RetargetingSolverParams(1, 0.01), cost)
    with pytest.raises(ValueError, match="contact_sigma"):
        RetargetSequence(solver, contact_sigma=sigma)


@pytest.mark.parametrize("edges", [RETARGETING_CONNECTIONS, COMPLETE_CONNECTIONS], ids=["extended", "complete"])
@pytest.mark.parametrize("sigma", [0.0, 0.75, 1.5])
def test_sequence_shares_one_set_of_weights_per_valid_frame(kinematics, edges, sigma):
    reference = melman_tpose(kinematics)
    cost = RetargetingCost(kinematics, reference, reference, edges)
    solver = RetargetingSolver(RetargetingSolverParams(3, 0.002), cost)
    sequence = RetargetSequence(solver, proximity_c=2.0, contact_sigma=sigma)
    missing = replace(reference, CHEST=np.full(3, np.nan))
    skeletons = [reference, missing, reference]
    contacts = np.array([[True, False], [True, True], [False, True]])
    with patch("melman.retargeting.retarget_sequence.compute_proximity_weights", wraps=compute_proximity_weights) as weights:
        with patch.object(cost, "gradient", wraps=cost.gradient) as gradient, patch.object(cost, "compute", wraps=cost.compute) as compute:
            result = sequence.solve(np.array([0, 40, 80]), skeletons, contacts)
    np.testing.assert_array_equal(result["valid"], [True, False, True])
    assert weights.call_count == compute.call_count == 2
    smoothed = compute_contact_weights(contacts, sigma)
    for i, frame, evaluation in zip([0, 2], weights.call_args_list, compute.call_args_list):
        np.testing.assert_array_equal(evaluation.kwargs["contact_weights"], smoothed[i])
        world, c, connections = frame.args
        assert connections == edges
        assert set(evaluation.args[2]) == set(edges)
        assert c == 2.0
        assert evaluation.kwargs["world_skeleton"] is world
        target = evaluation.args[1]
        steps = [step for step in gradient.call_args_list if step.args[1] is target]
        assert steps and all(step.args[2] is evaluation.args[2] for step in steps)
        assert all(step.kwargs["ground_weights"] is evaluation.kwargs["ground_weights"] for step in steps)
        assert all(step.kwargs["contact_weights"] is evaluation.kwargs["contact_weights"] for step in steps)
        np.testing.assert_array_equal(evaluation.kwargs["q"], result["q_ref"][i])
        for call in [evaluation, *steps]:
            if i == 0:
                assert call.kwargs["q_prev"] is None and call.kwargs["dt"] is None
            else:
                np.testing.assert_array_equal(call.kwargs["q_prev"], result["q_ref"][0])
                assert call.kwargs["dt"] == pytest.approx(0.08)


def test_joint_regularization_reaches_solver_and_sequence_on_first_frame(kinematics):
    reference = melman_tpose(kinematics)
    rest = kinematics.model.qpos0.copy()
    rest[-1] += 0.25
    results = []
    for scale in (0.0, 0.5):
        cost = RetargetingCost(kinematics, reference, reference, joint_scale=scale, q_rest=rest)
        solver = RetargetingSolver(RetargetingSolverParams(1, 0.01), cost)
        with patch.object(cost, "joint_cost", wraps=cost.joint_cost) as penalty:
            result = RetargetSequence(solver).solve(np.array([0]), [reference])
        assert result["valid"][0]
        assert penalty.call_count == int(scale > 0)
        if scale:
            np.testing.assert_array_equal(penalty.call_args.args[0], result["q_ref"][0])
        results.append(result["q_ref"][0])
    np.testing.assert_allclose(results[1] - results[0], 0.01 * (rest - kinematics.model.qpos0), atol=1e-12)


def test_acceleration_history_skips_invalid_frames(kinematics, cost):
    reference = melman_tpose(kinematics)
    missing = replace(reference, CHEST=np.full(3, np.nan))
    sequence = RetargetSequence(RetargetingSolver(RetargetingSolverParams(3, 0.002), cost))
    frames = [missing, reference, missing, reference, reference, missing, reference]
    with patch.object(cost, "gradient", wraps=cost.gradient) as gradient, patch.object(cost, "compute", wraps=cost.compute) as compute:
        result = sequence.solve(np.array([0, 40, 80, 120, 160, 200, 230]), frames)
    np.testing.assert_array_equal(result["valid"], [False, True, False, True, True, False, True])
    assert len(compute.call_args_list) == 4
    for evaluation, older, dt_prev, dt in zip(compute.call_args_list, [None, None, 1, 3], [None, None, 0.08, 0.04], [None, 0.08, 0.04, 0.07]):
        steps = [step for step in gradient.call_args_list if step.args[1] is evaluation.args[1]]
        assert steps
        for call in [evaluation, *steps]:
            assert call.kwargs["dt"] == dt
            assert call.kwargs["dt_prev"] == dt_prev
            if older is None:
                assert call.kwargs["q_prev_prev"] is None
            else:
                np.testing.assert_array_equal(call.kwargs["q_prev_prev"], result["q_ref"][older])


@pytest.mark.parametrize("mask", [np.zeros((2, 1), dtype=bool), np.zeros((2, 2)), np.zeros((1, 2), dtype=bool)])
def test_sequence_rejects_misaligned_contacts(kinematics, cost, mask):
    pose = melman_tpose(kinematics)
    sequence = RetargetSequence(RetargetingSolver(RetargetingSolverParams(1, 0.01), cost))
    with pytest.raises(ValueError, match="foot_contact"):
        sequence.solve(np.array([0, 40]), [pose, pose], mask)


@pytest.mark.parametrize("c", [0.0, 2.0, 5.0])
def test_solve_enforces_joint_limits_from_out_of_bounds_start(kinematics, cost, c):
    target = map_robotq_to_skeleton(kinematics.model.qpos0, kinematics)
    q_initial = np.where(np.arange(kinematics.model.nq) % 2, -10.0, 10.0)
    initial_snapshot = q_initial.copy()
    solver = RetargetingSolver(
        RetargetingSolverParams(iterations=5, rate=0.05),
        cost,
    )

    weights, ground = compute_proximity_weights(target, c)
    result, _, _, _ = solver.solve(q_initial, target, weights, world_skeleton=target, rotation=np.eye(3), ground_weights=ground)

    assert np.isfinite(result).all()
    for joint_id in range(kinematics.model.njnt):
        joint = kinematics.model.joint(joint_id)
        if joint.limited.item():
            lower, upper = joint.range
            assert lower <= result[joint.qposadr.item()] <= upper, joint.name
    np.testing.assert_array_equal(q_initial, initial_snapshot)

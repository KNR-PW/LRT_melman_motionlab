from dataclasses import fields
from unittest.mock import patch

import numpy as np
import pytest

from melman.pose.skeleton.melman_mapping import map_robotq_to_skeleton, melman_tpose
from melman.pose.skeleton.skeleton import COMPLETE_CONNECTIONS, RETARGETING_CONNECTIONS
from melman.retargeting.proximity_weights import compute_proximity_weights
from melman.retargeting.retarget_sequence import RetargetSequence, map_mediapipe_sequence
from melman.retargeting.retargeting_cost import RetargetingCost
from melman.retargeting.retargeting_solver import (
    RetargetingSolver,
    RetargetingSolverParams,
)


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

    result = solver.solve(q_initial, target, compute_proximity_weights(target, 0.0))

    np.testing.assert_array_equal(q_initial, initial_snapshot)
    np.testing.assert_array_equal(kinematics.data.qpos, result)
    final_pose = map_robotq_to_skeleton(result, kinematics)

    def point_rmse(pose):
        errors = [getattr(pose, field.name) - getattr(target, field.name)
                  for field in fields(target)]
        return np.sqrt(np.mean(np.sum(np.square(errors), axis=1)))

    assert point_rmse(initial_pose) > 0.01
    assert point_rmse(final_pose) < 0.002


@pytest.mark.parametrize("edges", [RETARGETING_CONNECTIONS, COMPLETE_CONNECTIONS], ids=["extended", "complete"])
def test_sequence_shares_one_set_of_weights_per_valid_frame(kinematics, edges):
    reference = melman_tpose(kinematics)
    cost = RetargetingCost(kinematics, reference, reference, edges)
    solver = RetargetingSolver(RetargetingSolverParams(3, 0.002), cost)
    sequence = RetargetSequence(solver, proximity_c=2.0)
    poses = np.random.default_rng(42).normal(size=(3, 33, 3))
    poses[1] = np.nan
    with patch("melman.retargeting.retarget_sequence.compute_proximity_weights", wraps=compute_proximity_weights) as weights:
        with patch.object(cost, "gradient", wraps=cost.gradient) as gradient, patch.object(cost, "compute", wraps=cost.compute) as compute:
            result = sequence.solve(np.array([0, 40, 80]), map_mediapipe_sequence(poses))
    np.testing.assert_array_equal(result["valid"], [True, False, True])
    assert weights.call_count == compute.call_count == 2
    for frame, evaluation in zip(weights.call_args_list, compute.call_args_list):
        target, c, connections = frame.args
        assert connections == edges
        assert set(evaluation.args[2]) == set(edges)
        assert c == 2.0
        assert evaluation.args[1] is target
        steps = [step for step in gradient.call_args_list if step.args[1] is target]
        assert steps and all(step.args[2] is evaluation.args[2] for step in steps)


@pytest.mark.parametrize("c", [0.0, 2.0, 5.0])
def test_solve_enforces_joint_limits_from_out_of_bounds_start(kinematics, cost, c):
    target = map_robotq_to_skeleton(kinematics.model.qpos0, kinematics)
    q_initial = np.where(np.arange(kinematics.model.nq) % 2, -10.0, 10.0)
    initial_snapshot = q_initial.copy()
    solver = RetargetingSolver(
        RetargetingSolverParams(iterations=5, rate=0.05),
        cost,
    )

    result = solver.solve(q_initial, target, compute_proximity_weights(target, c))

    assert np.isfinite(result).all()
    for joint_id in range(kinematics.model.njnt):
        joint = kinematics.model.joint(joint_id)
        if joint.limited.item():
            lower, upper = joint.range
            assert lower <= result[joint.qposadr.item()] <= upper, joint.name
    np.testing.assert_array_equal(q_initial, initial_snapshot)

from dataclasses import fields

import numpy as np

from melman.pose.skeleton.melman_mapping import map_robotq_to_skeleton
from melman.retargeting.retargeting_cost import RetargetingCost
from melman.retargeting.retargeting_solver import RetargetingSolver, RetargetingSolverParams


def test_solve_recovers_reachable_pose_and_updates_kinematics(kinematics):
    q_initial = kinematics.model.qpos0.copy()
    initial_snapshot = q_initial.copy()
    target_q = q_initial + np.linspace(-0.35, 0.35, q_initial.size)
    target = map_robotq_to_skeleton(target_q, kinematics)
    initial_pose = map_robotq_to_skeleton(q_initial, kinematics)
    solver = RetargetingSolver(
        RetargetingSolverParams(iterations=100, rate=0.05),
        RetargetingCost(kinematics),
    )

    result = solver.solve(q_initial, target)

    np.testing.assert_array_equal(q_initial, initial_snapshot)
    np.testing.assert_array_equal(kinematics.data.qpos, result)
    final_pose = map_robotq_to_skeleton(result, kinematics)

    def point_rmse(pose):
        errors = [getattr(pose, field.name) - getattr(target, field.name)
                  for field in fields(target)]
        return np.sqrt(np.mean(np.sum(np.square(errors), axis=1)))

    assert point_rmse(initial_pose) > 0.01
    assert point_rmse(final_pose) < 0.002


def test_solve_enforces_joint_limits_from_out_of_bounds_start(kinematics):
    target = map_robotq_to_skeleton(kinematics.model.qpos0, kinematics)
    q_initial = np.where(np.arange(kinematics.model.nq) % 2, -10.0, 10.0)
    initial_snapshot = q_initial.copy()
    solver = RetargetingSolver(
        RetargetingSolverParams(iterations=5, rate=0.05),
        RetargetingCost(kinematics),
    )

    result = solver.solve(q_initial, target)

    assert np.isfinite(result).all()
    for joint_id in range(kinematics.model.njnt):
        joint = kinematics.model.joint(joint_id)
        if joint.limited.item():
            lower, upper = joint.range
            assert lower <= result[joint.qposadr.item()] <= upper, joint.name
    np.testing.assert_array_equal(q_initial, initial_snapshot)

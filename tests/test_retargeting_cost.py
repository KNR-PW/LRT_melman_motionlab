from dataclasses import replace

import numpy as np
import pytest

from melman.pose.skeleton.melman_mapping import map_robotq_to_skeleton
from melman.pose.skeleton.skeleton import RETARGETING_CONNECTIONS


def test_identical_skeletons_have_zero_cost(kinematics, cost):
    skeleton = map_robotq_to_skeleton(kinematics.model.qpos0, kinematics)

    assert cost.compute(skeleton, skeleton) == pytest.approx(0.0)


def test_wrist_displacement_affects_all_incident_edges(kinematics, cost):
    robot = map_robotq_to_skeleton(kinematics.model.qpos0, kinematics)
    forearm = robot.L_WRIST - robot.L_ELBOW
    perpendicular = np.cross(forearm, [0.0, 1.0, 0.0])
    target = replace(robot, L_WRIST=robot.L_ELBOW + perpendicular)

    displacement = np.linalg.norm(target.L_WRIST - robot.L_WRIST)
    expected = sum(
        (displacement / cost.robot_reference_lengths[edge]) ** 2
        for edge in RETARGETING_CONNECTIONS if "L_WRIST" in edge
    )
    assert expected > 2.0
    assert cost.compute(robot, target) == pytest.approx(expected)


def test_public_gradient_returns_one_value_per_joint(kinematics, cost):
    q = kinematics.model.qpos0
    target = map_robotq_to_skeleton(q + 0.15, kinematics)
    robot = map_robotq_to_skeleton(q, kinematics)

    gradient = cost.gradient(robot, target)

    assert isinstance(gradient, np.ndarray)
    assert gradient.shape == q.shape
    assert np.isfinite(gradient).all()


@pytest.mark.parametrize("pose_scale", [0.0, 0.25, -0.4])
def test_graph_gradient_matches_central_differences(kinematics, cost, pose_scale):
    q_reference = kinematics.model.qpos0
    q = q_reference + np.linspace(-pose_scale, pose_scale, q_reference.size)
    target = map_robotq_to_skeleton(q_reference + 0.15, kinematics)
    robot = map_robotq_to_skeleton(q, kinematics)
    analytical = cost.gradient(robot, target)

    def objective(configuration):
        candidate = map_robotq_to_skeleton(configuration, kinematics)
        return cost.compute(candidate, target)

    step = 1e-6
    numerical = np.array([
        (objective(q + delta) - objective(q - delta)) / (2 * step)
        for delta in np.eye(q.size) * step
    ])

    np.testing.assert_allclose(analytical, numerical, rtol=1e-5, atol=1e-7)

from dataclasses import replace

import numpy as np
import pytest

from melman.pose.skeleton.melman_mapping import map_robotq_to_skeleton
from melman.pose.skeleton.skeleton import SKELETON_CONNECTIONS
from melman.retargeting.retargeting_cost import RetargetingCost


def test_identical_skeletons_have_zero_cost(kinematics):
    skeleton = map_robotq_to_skeleton(kinematics.model.qpos0, kinematics)
    cost = RetargetingCost(kinematics)

    assert cost.compute(skeleton, skeleton) == pytest.approx(0.0)


def test_one_perpendicular_segment_has_cost_two(kinematics):
    robot = map_robotq_to_skeleton(kinematics.model.qpos0, kinematics)
    forearm = robot.L_WRIST - robot.L_ELBOW
    perpendicular = np.cross(forearm, [0.0, 1.0, 0.0])
    target = replace(robot, L_WRIST=robot.L_ELBOW + perpendicular)

    assert RetargetingCost(kinematics).compute(robot, target) == pytest.approx(2.0)


def test_public_gradient_returns_one_value_per_joint(kinematics):
    q = kinematics.model.qpos0
    target = map_robotq_to_skeleton(q + 0.15, kinematics)
    robot = map_robotq_to_skeleton(q, kinematics)

    gradient = RetargetingCost(kinematics).gradient(robot, target)

    assert isinstance(gradient, np.ndarray)
    assert gradient.shape == q.shape
    assert np.isfinite(gradient).all()


@pytest.mark.parametrize("pose_scale", [0.0, 0.25, -0.4])
def test_direction_gradient_matches_central_differences(kinematics, pose_scale):
    q_reference = kinematics.model.qpos0
    q = q_reference + np.linspace(-pose_scale, pose_scale, q_reference.size)
    target = map_robotq_to_skeleton(q_reference + 0.15, kinematics)
    robot = map_robotq_to_skeleton(q, kinematics)
    analytical = RetargetingCost(kinematics).direction_gradient(1.0, robot, target)

    def directions(skeleton):
        segments = np.stack([
            getattr(skeleton, end) - getattr(skeleton, start)
            for start, end in SKELETON_CONNECTIONS
        ])
        return segments / np.linalg.norm(segments, axis=1, keepdims=True)

    target_directions = directions(target)

    def objective(configuration):
        candidate = map_robotq_to_skeleton(configuration, kinematics)
        return np.sum((directions(candidate) - target_directions) ** 2)

    step = 1e-6
    numerical = np.array([
        (objective(q + delta) - objective(q - delta)) / (2 * step)
        for delta in np.eye(q.size) * step
    ])

    np.testing.assert_allclose(analytical, numerical, rtol=1e-5, atol=1e-7)

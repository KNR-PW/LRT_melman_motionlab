from collections import Counter
from dataclasses import fields, replace

import numpy as np
import pytest

from melman.pose.skeleton.melman_mapping import map_robotq_to_skeleton, melman_tpose
from melman.pose.skeleton.skeleton import (
    COMPLETE_CONNECTIONS,
    RETARGETING_CONNECTIONS,
    Skeleton,
)
from melman.retargeting.proximity_weights import compute_proximity_weights
from melman.retargeting.retargeting_cost import RetargetingCost


def test_complete_graph_has_all_unique_pairs():
    assert len(COMPLETE_CONNECTIONS) == 153
    assert all(a != b for a, b in COMPLETE_CONNECTIONS)
    assert len({frozenset(edge) for edge in COMPLETE_CONNECTIONS}) == 153
    assert Counter(name for edge in COMPLETE_CONNECTIONS for name in edge) == {f.name: 17 for f in fields(Skeleton)}


def test_identical_skeletons_have_zero_cost(kinematics, cost):
    skeleton = map_robotq_to_skeleton(kinematics.model.qpos0, kinematics)

    assert cost.compute(skeleton, skeleton, compute_proximity_weights(skeleton, 2.0)) == pytest.approx(0.0)


@pytest.mark.parametrize("c", [0.0, 2.0])
def test_wrist_displacement_affects_all_incident_edges(kinematics, cost, c):
    robot = map_robotq_to_skeleton(kinematics.model.qpos0, kinematics)
    forearm = robot.L_WRIST - robot.L_ELBOW
    perpendicular = np.cross(forearm, [0.0, 1.0, 0.0])
    target = replace(robot, L_WRIST=robot.L_ELBOW + perpendicular)

    displacement = np.linalg.norm(target.L_WRIST - robot.L_WRIST)
    weights = compute_proximity_weights(target, c)
    expected = sum(
        weights[edge] * (displacement / cost.robot_reference_lengths[edge]) ** 2
        for edge in RETARGETING_CONNECTIONS if "L_WRIST" in edge
    )
    assert expected > 2.0 * weights[("L_ELBOW", "L_WRIST")]
    assert cost.compute(robot, target, weights) == pytest.approx(expected)


def test_vectorized_cost_matches_edge_sum_with_different_proportions(kinematics):
    reference = melman_tpose(kinematics)
    human = replace(reference, L_WRIST=reference.L_WRIST + np.array([0.05, 0.1, 0.0]))
    edges = COMPLETE_CONNECTIONS
    cost = RetargetingCost(kinematics, reference, human, edges)
    target = map_robotq_to_skeleton(kinematics.model.qpos0 + 0.15, kinematics)
    robot = map_robotq_to_skeleton(kinematics.model.qpos0, kinematics)
    weights = compute_proximity_weights(target, 2.0, edges[::-1])

    expected = 0.0
    for start, end in edges:
        edge = (start, end)
        robot_edge = (getattr(robot, end) - getattr(robot, start)) / cost.robot_reference_lengths[edge]
        human_edge = (getattr(target, end) - getattr(target, start)) / cost.human_reference_lengths[edge]
        diff = robot_edge - human_edge
        expected += weights[edge] * np.dot(diff, diff)

    assert cost.compute(robot, target, weights) == pytest.approx(expected, rel=1e-12)


def test_public_gradient_returns_one_value_per_joint(kinematics, cost):
    q = kinematics.model.qpos0
    target = map_robotq_to_skeleton(q + 0.15, kinematics)
    robot = map_robotq_to_skeleton(q, kinematics)

    gradient = cost.gradient(robot, target, compute_proximity_weights(target, 0.0))

    assert isinstance(gradient, np.ndarray)
    assert gradient.shape == q.shape
    assert np.isfinite(gradient).all()


@pytest.mark.parametrize("pose_scale", [0.0, 0.25, -0.4])
@pytest.mark.parametrize("c", [0.0, 2.0, 5.0])
@pytest.mark.parametrize("edges", [RETARGETING_CONNECTIONS, COMPLETE_CONNECTIONS], ids=["extended", "complete"])
def test_graph_gradient_matches_central_differences(kinematics, pose_scale, c, edges):
    reference = melman_tpose(kinematics)
    cost = RetargetingCost(kinematics, reference, reference, edges)
    for lengths in (cost.robot_reference_lengths, cost.human_reference_lengths):
        assert set(lengths) == set(edges)
        assert all(np.isfinite(length) and length > 0 for length in lengths.values())
    q_reference = kinematics.model.qpos0
    q = q_reference + np.linspace(-pose_scale, pose_scale, q_reference.size)
    target = map_robotq_to_skeleton(q_reference + 0.15, kinematics)
    robot = map_robotq_to_skeleton(q, kinematics)
    weights = compute_proximity_weights(target, c, edges)
    analytical = cost.gradient(robot, target, weights)

    def objective(configuration):
        candidate = map_robotq_to_skeleton(configuration, kinematics)
        return cost.compute(candidate, target, weights)

    step = 1e-6
    numerical = np.array([
        (objective(q + delta) - objective(q - delta)) / (2 * step)
        for delta in np.eye(q.size) * step
    ])

    np.testing.assert_allclose(analytical, numerical, rtol=1e-5, atol=1e-7)

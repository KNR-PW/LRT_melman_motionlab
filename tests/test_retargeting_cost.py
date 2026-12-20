from collections import Counter
from dataclasses import fields, replace

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from melman.pose.skeleton.melman_mapping import get_foot_contact_points, map_robotq_to_skeleton, melman_tpose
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

    assert cost.compute(skeleton, skeleton, compute_proximity_weights(skeleton, 2.0)[0]) == pytest.approx(0.0)


@pytest.mark.parametrize("c", [0.0, 2.0])
def test_wrist_displacement_affects_all_incident_edges(kinematics, cost, c):
    robot = map_robotq_to_skeleton(kinematics.model.qpos0, kinematics)
    forearm = robot.L_WRIST - robot.L_ELBOW
    perpendicular = np.cross(forearm, [0.0, 1.0, 0.0])
    target = replace(robot, L_WRIST=robot.L_ELBOW + perpendicular)

    displacement = np.linalg.norm(target.L_WRIST - robot.L_WRIST)
    weights, _ = compute_proximity_weights(target, c)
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
    weights, _ = compute_proximity_weights(target, 2.0, edges[::-1])

    expected = 0.0
    for start, end in edges:
        edge = (start, end)
        robot_edge = (getattr(robot, end) - getattr(robot, start)) / cost.robot_reference_lengths[edge]
        human_edge = (getattr(target, end) - getattr(target, start)) / cost.human_reference_lengths[edge]
        diff = robot_edge - human_edge
        expected += weights[edge] * np.dot(diff, diff)

    assert cost.compute(robot, target, weights) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("offset, weight", [(0.0, 1.0), (0.1, 1.0), (0.1, 0.0)])
def test_ground_cost_for_vertical_translation(kinematics, cost, offset, weight):
    pose = melman_tpose(kinematics)
    weights = np.full(len(cost._names), weight)
    value = cost.ground_cost(pose, pose, np.eye(3), pose.PELVIS[2] + offset, weights)
    assert value == pytest.approx(weights.sum() * (offset / cost.robot_reference_height) ** 2)


def test_ground_cost_rotates_about_pelvis_and_normalizes_scale(kinematics):
    robot = melman_tpose(kinematics)
    human = Skeleton(**{f.name: 2 * getattr(robot, f.name) for f in fields(robot)})
    cost = RetargetingCost(kinematics, robot, human, COMPLETE_CONNECTIONS)
    weights = np.zeros(len(cost._names))
    weights[cost._names.index("L_HEEL")] = 2.0
    # A quarter turn about X maps local Y to world Z.
    rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    height = 0.35
    heel_z = height + robot.L_HEEL[1] - robot.PELVIS[1]
    expected = 2 * ((heel_z - robot.L_HEEL[2]) / cost.robot_reference_height) ** 2
    assert cost.ground_cost(robot, human, rotation, height, weights) == pytest.approx(expected)


@pytest.mark.parametrize("edges", [RETARGETING_CONNECTIONS, COMPLETE_CONNECTIONS], ids=["extended", "complete"])
@pytest.mark.parametrize("angle", [0.0, 0.47])
def test_ground_gradient_matches_central_differences(kinematics, edges, angle):
    reference = melman_tpose(kinematics)
    human = Skeleton(**{f.name: 2 * getattr(reference, f.name) for f in fields(reference)})
    cost = RetargetingCost(kinematics, reference, human, edges, penetration_scale=0.0)
    q = kinematics.model.qpos0 + np.linspace(-0.4, 0.3, kinematics.model.nq)
    height = 0.32
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    weights = np.linspace(0.0, 1.0, len(cost._names))
    robot = map_robotq_to_skeleton(q, kinematics)
    body_weights = dict.fromkeys(edges, 0.0)
    grad_q, grad_h = cost.gradient(robot, human, body_weights, world_skeleton=human, rotation=rotation, root_height=height, ground_weights=weights)

    def objective(x):
        candidate = map_robotq_to_skeleton(x[:-1], kinematics)
        return cost.ground_cost(candidate, human, rotation, x[-1], weights)

    x = np.r_[q, height]
    step = 1e-6
    numerical = np.array([(objective(x + d) - objective(x - d)) / (2 * step) for d in np.eye(x.size) * step])
    np.testing.assert_allclose(np.r_[grad_q, grad_h], numerical, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("weight", [0.0, 2.0])
def test_ground_gradient_pelvis_only_affects_root_height(kinematics, cost, weight):
    pose = map_robotq_to_skeleton(kinematics.model.qpos0, kinematics)
    weights = np.zeros(len(cost._names))
    weights[cost._names.index("PELVIS")] = weight
    point_grad, grad_h = cost.ground_gradient(pose, pose, np.eye(3), pose.PELVIS[2] + 0.1, weights)
    np.testing.assert_array_equal(point_grad, np.zeros((len(cost._names), 3)))
    assert grad_h == pytest.approx(2 * weight * 0.1 / cost.robot_reference_height ** 2)


def test_point_gradients_match_xyz_differences(kinematics, cost):
    robot = map_robotq_to_skeleton(kinematics.model.qpos0, kinematics)
    human = melman_tpose(kinematics)
    weights, ground = compute_proximity_weights(human, 1.0, cost.connections)
    rotation = np.array([[1, 0, 0], [0, 0.8, -0.6], [0, 0.6, 0.8]])
    direction_grad = cost.direction_gradient(robot, human, weights)
    ground_grad, _ = cost.ground_gradient(robot, human, rotation, 0.34, ground)
    assert direction_grad.shape == ground_grad.shape == (len(cost._names), 3)

    def objectives(pose):
        return np.array([cost.direction_cost(pose, human, weights), cost.ground_cost(pose, human, rotation, 0.34, ground)])

    step = 1e-6
    for i, name in enumerate(cost._names):
        point = getattr(robot, name)
        for axis, delta in enumerate(np.eye(3) * step):
            plus = replace(robot, **{name: point + delta})
            minus = replace(robot, **{name: point - delta})
            numerical = (objectives(plus) - objectives(minus)) / (2 * step)
            np.testing.assert_allclose([direction_grad[i, axis], ground_grad[i, axis]], numerical, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("contacts", [(False, False), (True, False), (False, True), (True, True), (0.35, 0.85)])
@pytest.mark.parametrize("scale", [0.0, 7.5, 50.0])
def test_combined_cost_gradient_matches_central_differences(kinematics, contacts, scale):
    reference = melman_tpose(kinematics)
    cost = RetargetingCost(kinematics, reference, reference, COMPLETE_CONNECTIONS, ground_scale=2.5, contact_scale=scale)
    target = map_robotq_to_skeleton(kinematics.model.qpos0 + 0.1, kinematics)
    rotation = np.array([[1, 0, 0], [0, 0.8, -0.6], [0, 0.6, 0.8]])
    world = Skeleton(**{f.name: rotation @ getattr(target, f.name) + [0, 0, 0.1] for f in fields(target)})
    weights, ground = compute_proximity_weights(world, 1.0, cost.connections)
    assert len(weights) == 153 and ground.shape == (18,)
    assert sum(weights.values()) + ground.sum() == pytest.approx(34)
    mask = np.array(contacts)
    options = dict(world_skeleton=world, rotation=rotation, ground_weights=ground, contact_weights=mask)
    q = np.linspace(-0.2, 0.3, kinematics.model.nq)
    robot = map_robotq_to_skeleton(q, kinematics)
    h = 0.22
    expected = cost.direction_cost(robot, target, weights) + 2.5 * cost.ground_cost(robot, world, rotation, h, ground)
    corners = get_foot_contact_points(kinematics)
    z = (corners - robot.PELVIS) @ rotation[2] + h
    assert z.min() < 0 < z.max()
    expected += scale * np.sum(mask[:, None] * z ** 2) / (4 * cost.robot_reference_height ** 2)
    expected += cost.penetration_scale * np.sum(z[z < 0] ** 2) / (4 * cost.robot_reference_height ** 2)
    assert cost.compute(robot, target, weights, root_height=h, **options) == pytest.approx(expected)
    grad_q, grad_h = cost.gradient(robot, target, weights, root_height=h, **options)

    def objective(x):
        candidate = map_robotq_to_skeleton(x[:-1], kinematics)
        return cost.compute(candidate, target, weights, root_height=x[-1], **options)

    x = np.r_[q, h]
    step = 1e-6
    numerical = [(objective(x + d) - objective(x - d)) / (2 * step) for d in np.eye(x.size) * step]
    np.testing.assert_allclose(np.r_[grad_q, grad_h], numerical, rtol=1e-5, atol=1e-7)

    robot = map_robotq_to_skeleton(q, kinematics)
    optimum = cost.optimal_root_height(robot, world, rotation, ground, mask)
    _, derivative = cost.gradient(robot, target, weights, root_height=optimum, **options)
    assert derivative == pytest.approx(0.0, abs=1e-10)
    best = objective(np.r_[q, optimum])
    for offset in (-0.01, 0.01):
        assert best < objective(np.r_[q, optimum + offset])


@pytest.mark.parametrize("scale", [-1.0, np.inf, np.nan])
def test_invalid_penetration_scale(kinematics, scale):
    pose = melman_tpose(kinematics)
    with pytest.raises(ValueError, match="penetration_scale"):
        RetargetingCost(kinematics, pose, pose, penetration_scale=scale)


@pytest.mark.parametrize("count", [0, 1, 5, 8])
def test_only_negative_heights_contribute_to_penetration(cost, count):
    z = np.full((2, 4), 0.1)
    z[0, 0] = 0.0
    z.flat[:count] = -0.02
    h = cost.robot_reference_height
    assert cost.penetration_cost(z) == pytest.approx(count * 0.02 ** 2 / (4 * h ** 2))
    grad, grad_h = cost.penetration_gradient(z, np.eye(3))
    np.testing.assert_array_equal(grad[z >= 0], 0)
    np.testing.assert_allclose(grad[z < 0, 2], -0.02 / (2 * h ** 2))
    assert grad_h == pytest.approx(-count * 0.02 / (2 * h ** 2))
    assert cost.penetration_cost(np.zeros_like(z)) == 0


@pytest.mark.parametrize("scale", [0.0, 100.0, 500.0])
@pytest.mark.parametrize("contacts", [None, (0.0, 0.0), (0.25, 0.9)])
def test_penetration_height_matches_scalar_minimum(kinematics, contacts, scale):
    reference = melman_tpose(kinematics)
    cost = RetargetingCost(kinematics, reference, reference, penetration_scale=scale)
    mask = None if contacts is None else np.array(contacts)
    pose = map_robotq_to_skeleton(np.linspace(-0.2, 0.3, kinematics.model.nq), kinematics)
    rotation = np.array([[1, 0, 0], [0, 0.8, -0.6], [0, 0.6, 0.8]])
    ground = np.linspace(0.1, 1, len(cost._names))
    z = (get_foot_contact_points(kinematics) - pose.PELVIS) @ rotation[2]
    for offset in (-0.4, -0.05, 0.35):
        world = Skeleton(**{f.name: getattr(reference, f.name) + [0, 0, offset] for f in fields(reference)})

        def objective(h):
            value = cost.ground_cost(pose, world, rotation, h, ground)
            if mask is not None:
                value += cost.contact_scale * cost.contact_cost(z + h, mask)
            return value + scale * sum(min(p + h, 0) ** 2 for p in z.flat) / (4 * cost.robot_reference_height ** 2)

        result = minimize_scalar(objective, bounds=(-1, 2), method="bounded", options={"xatol": 1e-12})
        assert result.success
        height = cost.optimal_root_height(pose, world, rotation, ground, mask)
        assert height == pytest.approx(result.x, abs=1e-7)


def test_penetration_only_lifts_soles_without_contact(kinematics):
    pose = map_robotq_to_skeleton(kinematics.model.qpos0, kinematics)
    world = replace(pose, PELVIS=pose.PELVIS - [0, 0, 0.12])
    cost = RetargetingCost(kinematics, pose, pose, ground_scale=0.0)
    weights = np.zeros(len(cost._names))
    weights[cost._names.index("PELVIS")] = 1.0
    h = cost.optimal_root_height(pose, world, np.eye(3), weights)
    assert h == pytest.approx(pose.PELVIS[2] - pose.L_HEEL[2])


@pytest.mark.parametrize("scale", [-1.0, np.inf, np.nan])
def test_invalid_contact_scale(kinematics, scale):
    pose = melman_tpose(kinematics)
    with pytest.raises(ValueError, match="contact_scale"):
        RetargetingCost(kinematics, pose, pose, contact_scale=scale)


@pytest.mark.parametrize("values", [[0.1], [0.1, 0.3, 0.5], [np.nan, 0], [0, np.inf], [-0.01, 1], [0, 1.01]])
def test_invalid_contact_weights(cost, values):
    with pytest.raises(ValueError, match="contact_weights"):
        cost._has_contact(np.array(values))


def test_contact_only_height_places_neutral_soles_on_floor(kinematics):
    pose = map_robotq_to_skeleton(kinematics.model.qpos0, kinematics)
    cost = RetargetingCost(kinematics, pose, pose, ground_scale=0.0)
    ground = np.zeros(len(cost._names))
    height = cost.optimal_root_height(pose, pose, np.eye(3), ground, np.ones(2, dtype=bool))
    z = cost._contact_heights(get_foot_contact_points(kinematics), pose.PELVIS, np.eye(3), height)
    np.testing.assert_allclose(z, 0.0, atol=1e-12)


@pytest.mark.parametrize("contacts", [(False, False), (True, False), (False, True), (True, True), (0.35, 0.85)])
def test_contact_gradient_matches_central_differences(cost, contacts):
    points = np.random.default_rng(42).uniform(-0.1, 0.1, (2, 4, 3))
    pelvis = np.array([0.0, 0.0, 0.3])
    rotation = np.array([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]])
    height = 0.25
    mask = np.array(contacts)
    heights = cost._contact_heights(points, pelvis, rotation, height)
    point_grad, grad_h = cost.contact_gradient(heights, mask, rotation)
    assert point_grad.shape == points.shape

    def objective(x):
        z = cost._contact_heights(x[:-1].reshape(points.shape), pelvis, rotation, x[-1])
        return cost.contact_cost(z, mask)

    x = np.r_[points.ravel(), height]
    step = 1e-6
    numerical = [(objective(x + d) - objective(x - d)) / (2 * step) for d in np.eye(x.size) * step]
    np.testing.assert_allclose(np.r_[point_grad.ravel(), grad_h], numerical, rtol=1e-5, atol=1e-7)


def test_default_rest_pose_is_neutral_and_level(kinematics, cost):
    np.testing.assert_array_equal(cost.q_rest, kinematics.model.qpos0)
    pose = map_robotq_to_skeleton(cost.q_rest, kinematics)
    assert pose.L_WRIST[2] < pose.L_ELBOW[2] < pose.L_SHOULDER[2]
    assert pose.R_WRIST[2] < pose.R_ELBOW[2] < pose.R_SHOULDER[2]
    assert np.ptp(get_foot_contact_points(kinematics)[:, :, 2]) < 1e-10
    assert cost.joint_cost(cost.q_rest) == 0
    np.testing.assert_array_equal(cost.joint_gradient(cost.q_rest), 0)


@pytest.mark.parametrize("scale", [0.0, 0.01, 0.5])
def test_joint_regularization_without_history(kinematics, scale):
    target = melman_tpose(kinematics)
    rest = np.linspace(-0.2, 0.1, kinematics.model.nq)
    cost = RetargetingCost(kinematics, target, target, joint_scale=scale, q_rest=rest)
    delta = np.linspace(-0.3, 0.3, rest.size)
    q = rest + delta
    rest[:] = 0
    robot = map_robotq_to_skeleton(q, kinematics)
    weights, _ = compute_proximity_weights(target, 1.0, cost.connections)
    expected = cost.direction_cost(robot, target, weights) + scale * (delta @ delta)
    assert cost.compute(robot, target, weights, q=q) == pytest.approx(expected)
    grad = cost.gradient(robot, target, weights, q=q)
    np.testing.assert_allclose(grad - cost.gradient(robot, target, weights), 2 * scale * delta, atol=1e-12)


@pytest.mark.parametrize("scale", [-0.01, np.inf, np.nan])
def test_invalid_joint_scale(kinematics, scale):
    target = melman_tpose(kinematics)
    with pytest.raises(ValueError, match="joint_scale"):
        RetargetingCost(kinematics, target, target, joint_scale=scale)


@pytest.mark.parametrize("rest", [np.zeros(17), np.zeros((18, 1)), np.full(18, np.nan), np.full(18, 5.0)])
def test_invalid_rest_pose(kinematics, rest):
    target = melman_tpose(kinematics)
    with pytest.raises(ValueError, match="q_rest"):
        RetargetingCost(kinematics, target, target, q_rest=rest)


@pytest.mark.parametrize("scale", [0.0, 0.001])
def test_velocity_contribution_and_gradient(kinematics, scale):
    target = melman_tpose(kinematics)
    cost = RetargetingCost(kinematics, target, target, velocity_scale=scale)
    weights, _ = compute_proximity_weights(target, 0.0, cost.connections)
    q_prev = kinematics.model.qpos0.copy()
    q = q_prev + np.linspace(-0.15, 0.15, q_prev.size)
    dt = 0.04

    def objective(x):
        robot = map_robotq_to_skeleton(x, kinematics)
        return cost.compute(robot, target, weights, q=x, q_prev=q_prev, dt=dt)

    robot = map_robotq_to_skeleton(q, kinematics)
    baseline = cost.compute(robot, target, weights, q=q)
    assert objective(q) == pytest.approx(baseline + scale * np.sum(((q - q_prev) / dt) ** 2))
    grad = cost.gradient(robot, target, weights, q=q, q_prev=q_prev, dt=dt)
    step = 1e-6
    numeric = [(objective(q + d) - objective(q - d)) / (2 * step) for d in np.eye(q.size) * step]
    np.testing.assert_allclose(grad, numeric, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("dt", [0, -0.01, np.inf, np.nan])
def test_invalid_velocity_interval(cost, dt):
    q = cost.kin.model.qpos0
    for function in (cost.velocity_cost, cost.velocity_gradient):
        with pytest.raises(ValueError, match="dt"):
            function(q, q, dt)


@pytest.mark.parametrize("dt, dt_prev", [(0.04, 0.04), (0.08, 0.04), (0.03, 0.09)])
def test_acceleration_for_quadratic_motion(cost, dt, dt_prev):
    v = np.linspace(-1, 1, cost.kin.model.nq)
    q_prev = np.zeros_like(v)
    for a in (np.zeros_like(v), 3 * v):
        q = v * dt + 0.5 * a * dt ** 2
        older = -v * dt_prev + 0.5 * a * dt_prev ** 2
        assert cost.acceleration_cost(q, q_prev, older, dt, dt_prev) == pytest.approx(a @ a)
        np.testing.assert_allclose(cost.acceleration_gradient(q, q_prev, older, dt, dt_prev), 4 * a / (dt * (dt + dt_prev)), atol=1e-10)


@pytest.mark.parametrize("scale", [0.0, 1e-6])
@pytest.mark.parametrize("velocity_scale", [0.0, 0.001])
def test_acceleration_contribution_and_gradient(kinematics, scale, velocity_scale):
    reference = melman_tpose(kinematics)
    cost = RetargetingCost(kinematics, reference, reference, velocity_scale=velocity_scale, acceleration_scale=scale)
    weights, ground = compute_proximity_weights(reference, 1.0, cost.connections)
    older = kinematics.model.qpos0.copy()
    prev = older + np.linspace(-0.15, 0.15, older.size)
    q = prev + 0.03
    options = dict(world_skeleton=reference, rotation=np.eye(3), ground_weights=ground, root_height=0.4, contact_weights=np.array([0.3, 0.9]), q_prev=prev, dt=0.04)
    history = dict(q_prev_prev=older, dt_prev=0.08)

    def objective(x):
        robot = map_robotq_to_skeleton(x, kinematics)
        return cost.compute(robot, reference, weights, q=x, **options, **history)

    robot = map_robotq_to_skeleton(q, kinematics)
    baseline = cost.compute(robot, reference, weights, q=q, **options)
    expected = cost.acceleration_cost(q, prev, older, 0.04, 0.08)
    assert objective(q) == pytest.approx(baseline + scale * expected)
    grad, height_grad = cost.gradient(robot, reference, weights, q=q, **options, **history)
    assert height_grad == cost.gradient(robot, reference, weights, q=q, **options)[1]
    step = 1e-6
    numeric = [(objective(q + d) - objective(q - d)) / (2 * step) for d in np.eye(q.size) * step]
    np.testing.assert_allclose(grad, numeric, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("bad", [0, -0.01, np.inf, np.nan])
def test_invalid_acceleration_intervals(cost, bad):
    q = cost.kin.model.qpos0
    for function in (cost.acceleration_cost, cost.acceleration_gradient):
        for intervals in ((bad, 0.04), (0.04, bad)):
            with pytest.raises(ValueError, match="dt"):
                function(q, q, q, *intervals)


@pytest.mark.parametrize("scale", [-1.0, np.inf, np.nan])
def test_invalid_acceleration_scale(kinematics, scale):
    reference = melman_tpose(kinematics)
    with pytest.raises(ValueError, match="acceleration_scale"):
        RetargetingCost(kinematics, reference, reference, acceleration_scale=scale)


def test_public_gradient_returns_one_value_per_joint(kinematics, cost):
    q = kinematics.model.qpos0
    target = map_robotq_to_skeleton(q + 0.15, kinematics)
    robot = map_robotq_to_skeleton(q, kinematics)

    gradient = cost.gradient(robot, target, compute_proximity_weights(target, 0.0)[0])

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
    weights, _ = compute_proximity_weights(target, c, edges)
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

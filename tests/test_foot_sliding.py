from dataclasses import fields, replace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
from scipy.optimize import minimize

from melman.pose.skeleton.melman_mapping import get_foot_contact_points, map_robotq_to_skeleton, melman_tpose
from melman.retargeting.proximity_weights import compute_proximity_weights
from melman.retargeting.retarget_sequence import RetargetSequence
from melman.retargeting.retargeting_cost import RetargetingCost
from melman.retargeting.retargeting_solver import RetargetingSolver, RetargetingSolverParams
from melman.robot.floating_base import load_floating_model
from melman.sim.melman_renderer import MelmanRenderer


@pytest.mark.parametrize("support", [(0, 0), (1, 0), (0, 1), (0.35, 0.9)])
def test_root_xy_minimizes_world_sliding_and_tracking(cost, support):
    feet = np.array([[0.08, 0.07], [0.02, -0.07]])
    anchors = np.array([[0.3, 0.1], [0.27, -0.2]])
    target = np.array([0.11, 0.15])
    weights = np.array(support)
    root = cost.optimal_root_xy(feet, anchors, weights, target)

    def objective(x):
        return cost.sliding_scale * cost.sliding_cost(feet, x, anchors, weights) + cost.root_xy_scale * cost.root_xy_cost(x, target)

    numerical = minimize(objective, target, method="BFGS")
    np.testing.assert_allclose(root, numerical.x, atol=1e-6)
    assert cost.sliding_cost(feet, root, feet + root, weights) == 0
    if not weights.any():
        np.testing.assert_allclose(root, target)
        assert objective(root) == pytest.approx(0)


@pytest.mark.parametrize("support", [(0, 0), (1, 0), (0, 1), (0.65, 0.8)])
@pytest.mark.parametrize("vertical_scale", [0.0, 100.0])
def test_sliding_gradient_after_xy_minimization(kinematics, support, vertical_scale):
    ref = melman_tpose(kinematics)
    cost = RetargetingCost(kinematics, ref, ref, contact_scale=vertical_scale, penetration_scale=vertical_scale)
    weights, ground = compute_proximity_weights(ref, 1, cost.connections)
    rotation = np.array([[0, -1, 0], [0.8, 0, -0.6], [0.6, 0, 0.8]])
    options = dict(world_skeleton=ref, rotation=rotation, root_height=0.25, ground_weights=ground, contact_weights=np.array([0.5, 0.8]))
    sliding = dict(foot_anchors=np.array([[0.2, 0.17], [-0.05, 0.04]]), sliding_weights=np.array(support), root_xy_target=np.array([0.15, 0.12]))
    q = np.linspace(-0.2, 0.23, kinematics.model.nq)
    pose = map_robotq_to_skeleton(q, kinematics)
    grad, dh = cost.gradient(pose, ref, weights, **options, **sliding)
    assert dh == cost.gradient(pose, ref, weights, **options)[1]
    points = get_foot_contact_points(kinematics)
    feet = ((points - pose.PELVIS) @ rotation.T).mean(axis=1)[:, :2]
    root = cost.optimal_root_xy(feet, **sliding)
    expected = cost.compute(pose, ref, weights, **options)
    expected += cost.sliding_scale * cost.sliding_cost(feet, root, sliding["foot_anchors"], sliding["sliding_weights"])
    expected += cost.root_xy_scale * cost.root_xy_cost(root, sliding["root_xy_target"])

    def objective(x):
        robot = map_robotq_to_skeleton(x, kinematics)
        return cost.compute(robot, ref, weights, **options, **sliding)

    assert objective(q) == pytest.approx(expected)
    step = 1e-6
    numeric = [(objective(q + d) - objective(q - d)) / (2 * step) for d in np.eye(q.size) * step]
    np.testing.assert_allclose(grad, numeric, rtol=1e-5, atol=1e-7)


def translated(pose, dx):
    return replace(pose, **{f.name: getattr(pose, f.name) + [dx, 0, 0] for f in fields(pose)})


def world_points(kin, result, i):
    r = np.empty(9)
    mujoco.mju_quat2Mat(r, result["base_quat"][i])
    r = r.reshape(3, 3)
    pos = result["base_position"][i]
    pose = map_robotq_to_skeleton(result["q_ref"][i], kin)
    feet = get_foot_contact_points(kin).mean(axis=1) @ r.T + pos
    return feet[:, :2], (r @ pose.PELVIS + pos)[:2]


@pytest.mark.parametrize("scale", [0.0, 10.0])
def test_flight_and_disabled_sliding(kinematics, scale):
    ref = melman_tpose(kinematics)
    cost = RetargetingCost(kinematics, ref, ref, sliding_scale=scale)
    sequence = RetargetSequence(RetargetingSolver(RetargetingSolverParams(3, 0.002), cost))
    result = sequence.solve(np.array([0, 40]), [ref, translated(ref, 0.05)], np.zeros((2, 2), dtype=bool))
    _, pelvis = world_points(kinematics, result, 1)
    np.testing.assert_allclose(pelvis, [0.05 if scale else 0, 0], atol=1e-10)


def test_hysteresis_and_relocking_after_missing_frame(kinematics, cost):
    solver = RetargetingSolver(RetargetingSolverParams(3, 0.002), cost)
    ref = melman_tpose(kinematics)
    frames = [translated(ref, i * 0.01) for i in range(7)]
    frames[3] = replace(ref, CHEST=np.full(3, np.nan))
    contact = np.array([[0.9, 0], [0.5, 0], [0.3, 0], [0.1, 0], [0.6, 0], [0.9, 0], [0.7, 0]])
    with patch("melman.retargeting.retarget_sequence.compute_contact_weights", return_value=contact):
        with patch.object(solver, "solve", wraps=solver.solve) as solve:
            result = RetargetSequence(solver).solve(np.arange(7) * 40, frames, contact > 0.5)
    calls = [call.kwargs for call in solve.call_args_list]
    np.testing.assert_array_equal(result["valid"], [True, True, True, False, True, True, True])
    np.testing.assert_allclose([c["sliding_weights"][0] for c in calls], [0, 0.5, 0.3, 0, 0, 0.7])
    initial, _ = world_points(kinematics, result, 0)
    next_anchor, _ = world_points(kinematics, result, 5)
    assert np.linalg.norm(initial[0] - next_anchor[0]) > 0.01
    for i in (1, 2):
        np.testing.assert_allclose(calls[i]["foot_anchors"][0], initial[0])
    np.testing.assert_allclose(calls[-1]["foot_anchors"][0], next_anchor[0])
    feet, root = world_points(kinematics, result, 6)
    expected = cost.optimal_root_xy(feet - root, calls[-1]["foot_anchors"], calls[-1]["sliding_weights"], calls[-1]["root_xy_target"])
    np.testing.assert_allclose(root, expected, atol=1e-10)


@pytest.mark.parametrize("name,value", [("sliding_scale", -1), ("sliding_scale", np.nan), ("root_xy_scale", 0), ("root_xy_scale", np.inf)])
def test_invalid_xy_scale(kinematics, name, value):
    ref = melman_tpose(kinematics)
    with pytest.raises(ValueError, match=name):
        RetargetingCost(kinematics, ref, ref, **{name: value})


@pytest.mark.parametrize("name,bad", [
    ("foot_anchors", np.zeros((2, 3))),
    ("foot_anchors", np.full((2, 2), np.nan)),
    ("sliding_weights", np.array([-0.1, 0.9])),
    ("sliding_weights", np.array([1.0, np.inf])),
    ("root_xy_target", None),
    ("root_xy_target", np.zeros(3)),
])
def test_invalid_sliding_inputs(kinematics, cost, name, bad):
    pose = melman_tpose(kinematics)
    weights, ground = compute_proximity_weights(pose, 1, cost.connections)
    solver = RetargetingSolver(RetargetingSolverParams(2, 0.01), cost)
    options = dict(foot_anchors=np.zeros((2, 2)), sliding_weights=np.ones(2), root_xy_target=np.zeros(2))
    options[name] = bad
    with pytest.raises(ValueError, match=name):
        solver.solve(cost.q_rest, pose, weights, world_skeleton=pose, rotation=np.eye(3), ground_weights=ground, **options)


def test_sliding_disabled_preserves_fixed_pelvis_and_joint_motion(kinematics):
    ref = melman_tpose(kinematics)
    cost = RetargetingCost(kinematics, ref, ref, sliding_scale=0.0)
    solver = RetargetingSolver(RetargetingSolverParams(5, 0.002), cost)
    pose = translated(ref, 0.05)
    weights, ground = compute_proximity_weights(pose, 1, cost.connections)
    options = dict(world_skeleton=pose, rotation=np.eye(3), ground_weights=ground, contact_weights=np.ones(2))
    q, h, xy, _ = solver.solve(cost.q_rest, pose, weights, **options)
    q2, h2, xy2, _ = solver.solve(cost.q_rest, pose, weights, **options, foot_anchors=np.ones((2, 2)), sliding_weights=np.ones(2), root_xy_target=np.ones(2))
    np.testing.assert_array_equal(q, q2)
    np.testing.assert_array_equal(xy, np.zeros(2))
    np.testing.assert_array_equal(xy2, xy)
    assert h2 == h


def test_each_foot_can_release_independently(kinematics, cost):
    ref = melman_tpose(kinematics)
    solver = RetargetingSolver(RetargetingSolverParams(3, 0.002), cost)
    contacts = np.array([[1, 1], [1, 0], [1, 1], [0, 1]], dtype=bool)
    with patch.object(solver, "solve", wraps=solver.solve) as solve:
        RetargetSequence(solver, contact_sigma=0).solve(np.arange(4) * 40, [ref] * 4, contacts)
    np.testing.assert_array_equal([c.kwargs["sliding_weights"] for c in solve.call_args_list], [[0, 0], [1, 0], [1, 0], [0, 1]])


def test_static_camera_frames_pelvis_instead_of_rotating_base(kinematics):
    renderer = MelmanRenderer.__new__(MelmanRenderer)
    renderer.model = load_floating_model(kinematics.mj_model_path)
    renderer.camera = mujoco.MjvCamera()
    renderer.width, renderer.height = 640, 720
    renderer.set_camera()
    initial_distance = renderer.camera.distance
    pose = map_robotq_to_skeleton(kinematics.model.qpos0, kinematics)
    tilted = np.array([0.8, 0.6, 0, 0])
    r = np.empty(9)
    mujoco.mju_quat2Mat(r, tilted)
    quats = np.array([[1, 0, 0, 0], tilted])
    positions = np.array([-pose.PELVIS, -r.reshape(3, 3) @ pose.PELVIS])
    renderer.frame_trajectory(positions, quats)
    assert renderer.camera.distance == pytest.approx(initial_distance)
    positions[1, :2] += [0.2, -0.3]
    renderer.frame_trajectory(positions, quats)
    np.testing.assert_allclose(renderer.camera.lookat[:2], [0.1, -0.15])
    assert renderer.camera.distance > initial_distance

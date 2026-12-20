from dataclasses import fields, replace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from melman.pose.skeleton.melman_mapping import get_foot_contact_points, map_robotq_to_skeleton
from melman.retargeting.contact_refinement import RefinementParams, refine_contacts
from melman.retargeting.dynamic_stability_cost import DynamicParams
from melman.retargeting.optimize_trajectory import prepare_trajectory
from melman.retargeting.retarget_sequence import RetargetSequence
from melman.retargeting.retargeting_solver import RetargetingSolver, RetargetingSolverParams
from melman.retargeting.trajectory_optimizer import TrajectoryOptimizer
from melman.robot.floating_base import load_floating_model
from melman.stability.analyze_trajectory import analyze_trajectory
from melman.visualization.trajectory_viewer import TrajectoryViewer


def make_sequence(cost, flight=False, params=DynamicParams(), gap=False):
    n = 11
    kin = cost.kin
    pose = map_robotq_to_skeleton(cost.q_rest, kin)
    z = -get_foot_contact_points(kin)[0, 0, 2]
    targets = [replace(pose, **{f.name: getattr(pose, f.name) + [.001*i, 0, z] for f in fields(pose)}) for i in range(n)]
    times = np.cumsum([0, 37, 39, 43, 40, 35, 40, 42, 44, 37, 38])
    contacts = np.full((n, 2), not flight)
    data = RetargetSequence(RetargetingSolver(RetargetingSolverParams(2, 0.001), cost)).solve(times, targets, contacts)
    data["q_ref"][:] = 0
    data["base_position"][:] = [0., 0., z + 0.14 * flight]
    rotation = Rotation.from_euler("z", (times * .0015)[:, None]).as_quat()
    data["base_quat"] = rotation[:, [3, 0, 1, 2]]
    data["base_quat"][1::2] *= -1
    if gap:
        data["valid"][5] = False
        data["base_position"][5] = np.nan
        data["q_ref"][5] = np.nan
    return prepare_trajectory(data, targets, contacts, cost, dynamic_params=params)


@pytest.mark.parametrize("key,value", [("dynamic_scale", -1), ("flight_scale", np.nan), ("load_scale", np.inf), ("window_length", 2), ("window_length", 4), ("pelvis_acceleration_scale", -1)])
def test_bad_options(key, value):
    with pytest.raises(ValueError):
        DynamicParams(**{key: value})


@pytest.mark.parametrize("flight", [True, False])
@pytest.mark.parametrize("window", [3, 5, 7])
def test_dynamic_gradient(cost, flight, window):
    data, obj = make_sequence(cost, flight, DynamicParams(3, 1, .2, .02, window))
    assert obj.shape == (11, 21)
    assert obj.dynamic.flight.any() == flight
    assert obj.dynamic.loaded.any() != flight
    rng = np.random.default_rng(42)
    x = obj.dynamic.initial.copy()
    x[:, :18] += rng.normal(0, .04, (11, 18))
    x[:, 18:] += rng.normal(0, .007, (11, 3))
    x[5, 2] += .4
    x[5, -1] += .12
    value, g = obj.compute_and_gradient(x)
    assert value == pytest.approx(obj.compute(x))
    output = obj.rebuild_trajectory(data, x)
    assert output["q_ref"].shape == (11, 18)
    assert value == pytest.approx(output["cost"].sum())
    np.testing.assert_allclose(output["base_position"], x[:, 18:] - obj.dynamic.offset)
    for indices in (slice(18), slice(18, 21), slice(None)):
        delta = np.zeros_like(x)
        delta[:, indices] = rng.normal(size=delta[:, indices].shape)
        numeric = (obj.compute(x + 1e-7*delta) - obj.compute(x - 1e-7*delta)) / 2e-7
        assert np.sum(delta*g) == pytest.approx(numeric, rel=2e-6, abs=1e-5)


def test_dynamic_flight_matches_mujoco(cost):
    data, obj = make_sequence(cost, True, DynamicParams(0, 0, 1, 0))
    x = obj.dynamic.initial.copy()
    x[:, :18] += np.random.default_rng(3).normal(0, .04, (11, 18))
    x[:, -3:] += np.random.default_rng(13).normal(0, .003, (11, 3))
    new = obj.rebuild_trajectory(data, x)
    r = analyze_trajectory(load_floating_model(cost.kin.mj_model_path), new, dynamic=True)
    mask = r["flight_assessable"]
    assert mask.sum() == 5
    dyn = obj.dynamic
    expected = (r["flight_force_error"][mask]/dyn.weight)**2 + (r["flight_moment_error"][mask]/(dyn.weight*dyn.height))**2
    np.testing.assert_allclose(dyn.evaluate(x)[mask], expected, atol=1e-11)


def test_static_and_ballistic_limit(cost):
    _, obj = make_sequence(cost, True, DynamicParams(0, 0, 1, 0))
    t = obj.timestamps - obj.timestamps.mean()
    x = obj.dynamic.initial.copy()
    x[:, -1] += 1 - 4.905 * t**2
    obj.compute(x)
    # A spinning body with constant angular speed has no vertical angular acceleration.
    assert np.max(obj.dynamic.evaluate(x)) < 0.01


@pytest.mark.parametrize("scale", [0.1, 1., 5.])
def test_vertical_force_hinge_and_gradient(cost, scale):
    cost.sliding_scale = cost.preservation_scale = 0
    _, obj = make_sequence(cost, False, DynamicParams(0, scale, 0, 0))
    x = obj.dynamic.initial.copy()
    obj.compute(x)
    np.testing.assert_allclose(obj.dynamic.evaluate(x), 0)
    x[:, -1] -= 6 * (obj.timestamps - obj.timestamps.mean())**2
    obj.compute(x)
    g = np.zeros_like(x)
    value = obj.dynamic.evaluate(x, g)
    np.testing.assert_allclose(value[obj.dynamic.loaded], scale*((9.81 - 12) / 9.81 - 0.05)**2, atol=1e-10)
    delta = np.zeros_like(x)
    delta[4, -1] = 1e-6
    numeric = (obj.dynamic.evaluate(x + delta).sum() - obj.dynamic.evaluate(x - delta).sum()) / 2e-6
    assert g[4, -1] == pytest.approx(numeric, abs=1e-7)


def test_angular_momentum_and_support_edges_match_independent_replay(cost):
    cost.sliding_scale = cost.preservation_scale = 0
    data, obj = make_sequence(cost, False, DynamicParams(1, 0, 0, 0))
    x = obj.dynamic.initial.copy()
    x[:, 12:] += np.random.default_rng(38).normal(0, .03, (11, 9))
    x[:, -1] = obj.dynamic.initial[:, -1]
    new = obj.rebuild_trajectory(data, x)
    r = analyze_trajectory(load_floating_model(cost.kin.mj_model_path), new, dynamic=True)
    dyn = obj.dynamic
    assert r["dynamic_assessable"].sum() == 5
    expected = np.zeros(11)
    for i in np.flatnonzero(r["dynamic_assessable"]):
        polygon = r["support_polygon"][i, :r["polygon_size"][i]]
        edges = np.roll(polygon, -1, axis=0) - polygon
        outward = edges[:, ::-1] * [1, -1] / np.linalg.norm(edges, axis=1, keepdims=True)
        error = np.maximum(0, np.sum((r["zmp"][i] - polygon) * outward, axis=1) + cost.stability_margin)
        expected[i] = np.sum((error*r["required_ground_force"][i, 2]/(dyn.weight*dyn.height))**2)
    assert expected.sum() > 0
    drift = x[:, -3:-1] - dyn.initial[:, -3:-1]
    tracking = cost.root_xy_scale * np.sum(drift**2, axis=1) / dyn.height**2
    np.testing.assert_allclose(dyn.evaluate(x) - tracking, expected, atol=1e-11)


def test_disabling_and_missing_frames(cost):
    _, static = make_sequence(cost, params=DynamicParams(0, 0, 0, 0))
    assert static.dynamic is None and static.shape == (11, 18)
    _, obj = make_sequence(cost, gap=True)
    assert not obj.dynamic.loaded.any()
    value, g = obj.compute_and_gradient(obj.dynamic.initial)
    assert np.isfinite(value) and np.isfinite(g).all()
    np.testing.assert_array_equal(g[5], 0)


@pytest.mark.parametrize("index", [0, 3, 5, 10])
def test_all_21_columns_without_anchors(cost, index):
    cost.sliding_scale = 0.0
    _, obj = make_sequence(cost)
    x = obj.dynamic.initial.copy()
    x += np.random.default_rng(42).normal(0, .003, x.shape)
    _, g = obj.compute_and_gradient(x)
    for column in range(21):
        delta = np.zeros_like(x)
        delta[index, column] = 1e-7
        numeric = (obj.compute(x + delta) - obj.compute(x - delta)) / 2e-7
        assert g[index, column] == pytest.approx(numeric, rel=1e-5, abs=1e-6)


def test_optimizer_and_refinement_roundtrip(cost):
    data, obj = make_sequence(cost)
    x, result = TrajectoryOptimizer(obj, 4).optimize(obj.dynamic.initial)
    assert result.fun < result.initial_cost
    assert obj.compute(x) == pytest.approx(result.fun)
    new = obj.rebuild_trajectory(data, x)
    np.testing.assert_array_equal(data["base_quat"], new["base_quat"])
    assert np.max(abs(data["base_position"] - new["base_position"])) > 1e-6
    best, history = refine_contacts(new, obj, RefinementParams(2, 3))
    assert len(history) >= 2
    assert all("dynamic_score" in row for row in history)
    assert best["q_ref"].shape == (11, 18)


@pytest.mark.parametrize("flight", [True, False])
def test_render_dynamic_overlay(cost, tmp_path, flight):
    data, obj = make_sequence(cost, flight)
    path = tmp_path / "test.npz"
    np.savez(path, **data)
    renderer = Mock(model=load_floating_model(cost.kin.mj_model_path), height=720, width=640)
    renderer.render.return_value = np.zeros((720, 640, 3), np.uint8)
    camera = Mock(pos=np.array([0., 0., 2.]), forward=np.array([0., 0., -1.]), up=np.array([0., 1., 0.]),
                  frustum_near=.1, frustum_top=.05, frustum_bottom=-.05)
    renderer.renderer.scene.camera = (camera, camera)
    with patch("melman.visualization.trajectory_viewer.cv.VideoCapture"):
        viewer = TrajectoryViewer(tmp_path / "test.mp4", path, renderer)
    assert viewer.overlay.results["dynamic_assessable"][5] != flight
    for i in [0, 5]:
        frame = viewer.render_frame(i, np.zeros((720, 400, 3), np.uint8))
        assert frame.shape == (720, 1440, 3)

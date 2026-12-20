import csv
from dataclasses import fields, replace

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from melman.pose.skeleton.melman_mapping import get_foot_contact_points, map_robotq_to_skeleton
from melman.retargeting.contact_refinement import (
    RefinementParams, compute_contact_changes, compute_contact_heights,
    compute_support_weights, refine_contacts, refine_support_masks,
)
from melman.retargeting.optimize_trajectory import prepare_trajectory, save_refinement
from melman.retargeting.proximity_weights import compute_proximity_weights
from melman.retargeting.retarget_sequence import RetargetSequence
from melman.retargeting.retargeting_solver import RetargetingSolver, RetargetingSolverParams


@pytest.mark.parametrize("name,value", [
    ("rounds", 0), ("rounds", True), ("iterations", 1.5), ("iterations", -1),
    ("on_threshold", -0.01), ("off_threshold", 0.001), ("off_threshold", np.inf),
    ("support_sigma", 0), ("support_sigma", np.nan),
])
def test_bad_parameters(name, value):
    with pytest.raises(ValueError):
        RefinementParams(**{name: value})


def test_hysteresis_flight_penetration_and_missing_pose():
    heights = np.tile([0.003, 0.004, 0.007, 0.0071], (6, 2, 1))
    heights[3, 0, 0] = -0.0051
    heights[4] = np.nan
    old = np.zeros_like(heights, bool)
    old[:, 1] = True
    fc = np.ones((6, 2), bool)
    fc[1] = False
    fc[2, 1] = fc[5, 1] = False
    contact = np.ones((6, 2))
    contact[2, 1] = 0.045
    contact[5, 1] = 0.35
    mask = refine_support_masks(heights, old, fc, contact, RefinementParams())
    np.testing.assert_array_equal(mask[0], [[1, 0, 0, 0], [1, 1, 1, 0]])
    assert not mask[[1, 3, 4]].any()
    assert not mask[2, 1].any()
    assert mask[5, 1, 1]
    w = compute_support_weights(heights, mask, contact)
    assert w[5, 1, 1] == pytest.approx(0.35 * np.exp(-0.5 * (4 / 5) ** 2))
    assert np.isfinite(w).all() and not w[~mask].any()
    assert compute_contact_changes(old[:1], mask[:1]) == dict(changed_frames=1, added=1, removed=1)


@pytest.mark.parametrize("z", [-0.01, 0, 0.002, 0.004, 0.02])
def test_preservation_hinge(cost, z):
    heights = np.full((2, 4), z)
    w = np.zeros((2, 4))
    w[1, 2] = 0.5
    error = max(0, z - cost.preservation_tolerance)
    assert cost.preservation_cost(heights, w) == pytest.approx(error**2 / (8 * cost.robot_reference_height**2))
    R = np.array([[1, 0, 0], [0, 0.8, -0.6], [0, 0.6, 0.8]])
    grad, dh = cost.preservation_gradient(heights, w, R)
    assert dh == pytest.approx(error / (4 * cost.robot_reference_height**2))
    np.testing.assert_allclose(grad[1, 2], dh * R[2])
    assert not grad[w == 0].any()


@pytest.mark.parametrize("ground,contact,penetration", [(1, 100, 400), (1, 0, 100), (1, 100, 0), (0, 0, 100), (0, 0, 0)])
@pytest.mark.parametrize("scale", [10, 300, 1000])
def test_height_with_two_sided_hinges(cost, ground, contact, penetration, scale):
    cost.ground_scale, cost.contact_scale = ground, contact
    cost.penetration_scale, cost.preservation_scale = penetration, scale
    rng = np.random.default_rng(42)
    for _ in range(3):
        q = rng.normal(0, 0.13, cost.kin.model.nq)
        pose = map_robotq_to_skeleton(q, cost.kin)
        weights, gw = compute_proximity_weights(pose, 0, cost.connections)
        support = rng.random((2, 4))
        cw = rng.random(2)
        R = np.eye(3)
        opts = dict(world_skeleton=pose, rotation=R, ground_weights=gw, contact_weights=cw, support_weights=support)
        h = cost.optimal_root_height(pose, pose, R, gw, cw, support)
        def value(height):
            return cost.compute(pose, pose, weights, root_height=height, **opts)
        numerical = minimize_scalar(value, bounds=(-1, 1), method="bounded", options={"xatol": 1e-12})
        assert value(h) == pytest.approx(numerical.fun, abs=1e-9)
        assert abs(cost.gradient(pose, pose, weights, root_height=h, **opts)[1]) < 1e-8


def prepared(cost):
    pose = map_robotq_to_skeleton(cost.q_rest, cost.kin)
    height = -get_foot_contact_points(cost.kin)[0, 0, 2]
    world = replace(pose, **{f.name: getattr(pose, f.name) + [0, 0, height] for f in fields(pose)})
    contacts = np.array([[True, True], [True, False], [False, False]])
    solver = RetargetingSolver(RetargetingSolverParams(4, 0.001), cost)
    data = RetargetSequence(solver, contact_sigma=0).solve(np.array([0, 32, 77]), [world] * 3, contacts)
    return data, [world] * 3, contacts


@pytest.mark.parametrize("scale", [0, 100, 600])
def test_refined_global_gradient_all_joints(cost, scale):
    data, skeletons, contacts = prepared(cost)
    cost.preservation_scale = scale
    data["stability_support_masks"] = np.repeat(contacts[:, :, None], 4, axis=2)
    data["support_weights"] = data["stability_support_masks"] * np.linspace(0.1, 0.9, 4)
    _, obj = prepare_trajectory(data, skeletons, contacts, cost)
    Q = np.random.default_rng(42).normal(0, 0.1, obj.shape)
    value, grad = obj.compute_and_gradient(Q)
    assert value == pytest.approx(obj.compute(Q))
    for index in np.ndindex(Q.shape):
        d = np.zeros_like(Q)
        d[index] = 1e-6
        numeric = (obj.compute(Q + d) - obj.compute(Q - d)) / 2e-6
        assert grad[index] == pytest.approx(numeric, abs=1e-6, rel=1e-5)


def test_refine_reload_and_independent_geometry(cost, tmp_path):
    data, skeletons, contacts = prepared(cost)
    d, obj = prepare_trajectory(data, skeletons, contacts, cost)
    original = d["stability_support_masks"].copy()
    h = compute_contact_heights(d, obj)
    assert h.shape == (3, 2, 4)
    snapshots = []
    best, history = refine_contacts(d, obj, RefinementParams(3, 4), lambda tr, row: snapshots.append(tr))
    assert 1 <= len(snapshots) <= 3
    assert history[-1]["stop"] in ("unchanged", "limit", "cycle")
    assert len(history) == len(snapshots) + 1
    assert int(best["refinement_round"]) < len(history)
    np.testing.assert_array_equal(d["stability_support_masks"], original)
    for tr in snapshots:
        assert not tr["support_weights"][2].any()
        assert not tr["stability_support_masks"][2].any()
        assert tr["optimization_final_cost"] <= tr["optimization_initial_cost"] + 1e-9
        path = tmp_path / "round.npz"
        np.savez_compressed(path, **tr)
        with np.load(path, allow_pickle=False) as archive:
            restored, frozen = prepare_trajectory(dict(archive), skeletons, contacts, cost)
        assert frozen.compute(restored["q_ref"]) == pytest.approx(tr["cost"].sum())
        np.testing.assert_allclose(frozen.rebuild_trajectory(restored, tr["q_ref"])["base_position"], tr["base_position"], atol=1e-12)


@pytest.mark.parametrize("states,reason", [([0, 0], "unchanged"), ([0, 1, 0], "cycle"), ([0, 1, 2], "limit")])
def test_stopping_and_round_archives(cost, tmp_path, monkeypatch, states, reason):
    data, skeletons, contacts = prepared(cost)
    data, objective = prepare_trajectory(data, skeletons, contacts, cost)
    sequence = iter(states)

    def select(heights, previous, foot_contact, contact_weights, params):
        mask = np.zeros_like(previous)
        mask[0, 0, next(sequence)] = True
        return mask

    monkeypatch.setattr("melman.retargeting.contact_refinement.refine_support_masks", select)
    output = tmp_path / "test.npz"
    save_refinement(output, data, objective, RefinementParams(2, 2), 0.0)
    folder = tmp_path / "test_rounds"
    with (folder / "history.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len(states)
    assert rows[-1]["stop"] == reason
    with np.load(output, allow_pickle=False) as best:
        assert best["refinement_stop"] == reason
        assert best["refinement_rounds_run"] == len(rows) - 1
        selected = int(best["refinement_round"])
        with np.load(folder / f"round_{selected}.npz", allow_pickle=False) as archive:
            for key in ("q_ref", "base_position", "stability_support_masks"):
                np.testing.assert_array_equal(best[key], archive[key])

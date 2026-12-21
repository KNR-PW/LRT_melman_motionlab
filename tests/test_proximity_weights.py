from dataclasses import fields, replace

import numpy as np
import pytest

from melman.pose.skeleton.skeleton import COMPLETE_CONNECTIONS, RETARGETING_CONNECTIONS, Skeleton
from melman.retargeting.proximity_weights import compute_proximity_weights


@pytest.mark.parametrize("c", [0.0, 2.0])
def test_missing_wrist_reports_affected_edge(c):
    pose = Skeleton(**{f.name: np.zeros(3) for f in fields(Skeleton)})
    pose = replace(pose, L_WRIST=np.full(3, np.nan))
    with pytest.raises(ValueError, match="L_ELBOW - L_WRIST"):
        compute_proximity_weights(pose, c)


def test_missing_point_outside_graph_does_not_affect_weights():
    pose = Skeleton(**{f.name: np.zeros(3) for f in fields(Skeleton)})
    pose = replace(pose, L_WRIST=np.full(3, np.nan), R_WRIST=np.array([0.5, 0, 0]))
    edges = (("CHEST", "PELVIS"), ("CHEST", "R_WRIST"))
    weights, ground = compute_proximity_weights(pose, 2.0, edges)
    assert sum(weights.values()) + ground.sum() == pytest.approx(34.0)
    assert weights[edges[0]] / weights[edges[1]] == pytest.approx(np.e)


def test_missing_entire_skeleton_is_rejected():
    pose = Skeleton(**{f.name: np.full(3, np.nan) for f in fields(Skeleton)})
    with pytest.raises(ValueError, match="CHEST - PELVIS"):
        compute_proximity_weights(pose, 2.0)


@pytest.mark.parametrize("c", [0.0, 2.0, 5.0])
@pytest.mark.parametrize("edges", [RETARGETING_CONNECTIONS, COMPLETE_CONNECTIONS], ids=["extended", "complete"])
def test_weights_have_fixed_sum_and_are_invariant_to_horizontal_rigid_motion(c, edges):
    rng = np.random.default_rng(42)
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    pose = Skeleton(**{f.name: rng.normal(size=3) for f in fields(Skeleton)})
    moved = Skeleton(**{f.name: getattr(pose, f.name) @ rotation.T + [1, 2, 0] for f in fields(pose)})
    weights, ground = compute_proximity_weights(pose, c, edges)
    assert set(weights) == set(edges)
    assert sum(weights.values()) + ground.sum() == pytest.approx(34.0)
    moved_body, moved_ground = compute_proximity_weights(moved, c, edges)
    assert moved_body == pytest.approx(weights)
    np.testing.assert_allclose(moved_ground, ground)
    if c == 0:
        np.testing.assert_allclose(np.r_[list(weights.values()), ground], 34.0 / (len(edges) + len(ground)))


@pytest.mark.parametrize("c", [-1.0, np.nan, np.inf])
def test_invalid_proximity_coefficient(c):
    pose = Skeleton(**{f.name: np.zeros(3) for f in fields(Skeleton)})
    with pytest.raises(ValueError, match="finite and non-negative"):
        compute_proximity_weights(pose, c)


@pytest.mark.parametrize("c", [0.0, 1.5])
def test_ground_weights_share_softmax_with_body(c):
    pose = Skeleton(**{f.name: np.zeros(3) for f in fields(Skeleton)})
    pose = replace(pose, CHEST=np.array([0, 0, 1.0]), PELVIS=np.array([0, 0, -0.2]))
    edges = (("PELVIS", "CHEST"),)
    body, ground = compute_proximity_weights(pose, c, edges)
    expected = np.exp(-c * np.array([1.2, 0.2, 1.0]))
    np.testing.assert_allclose(np.r_[body[edges[0]], ground], 34 * expected / expected.sum())

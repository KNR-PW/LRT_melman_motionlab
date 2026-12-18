from dataclasses import replace

import numpy as np
import pytest

from melman.pose.skeleton.mediapipe_mapping import map_mediapipe_to_skeleton
from melman.pose.skeleton.skeleton import COMPLETE_CONNECTIONS, RETARGETING_CONNECTIONS
from melman.retargeting.proximity_weights import compute_proximity_weights


@pytest.mark.parametrize("c", [0.0, 2.0])
def test_missing_wrist_reports_affected_edge(c):
    pose = map_mediapipe_to_skeleton(np.zeros((33, 3)))
    pose = replace(pose, L_WRIST=np.full(3, np.nan))
    with pytest.raises(ValueError, match="L_ELBOW - L_WRIST"):
        compute_proximity_weights(pose, c)


def test_missing_point_outside_graph_does_not_affect_weights():
    pose = map_mediapipe_to_skeleton(np.zeros((33, 3)))
    pose = replace(pose, L_WRIST=np.full(3, np.nan), R_WRIST=np.array([0.5, 0, 0]))
    edges = (("CHEST", "PELVIS"), ("CHEST", "R_WRIST"))
    weights = compute_proximity_weights(pose, 2.0, edges)
    assert sum(weights.values()) == pytest.approx(34.0)
    assert weights[edges[0]] / weights[edges[1]] == pytest.approx(np.e)


def test_missing_entire_skeleton_is_rejected():
    pose = map_mediapipe_to_skeleton(np.full((33, 3), np.nan))
    with pytest.raises(ValueError, match="CHEST - PELVIS"):
        compute_proximity_weights(pose, 2.0)


@pytest.mark.parametrize("c", [0.0, 2.0, 5.0])
@pytest.mark.parametrize("edges", [RETARGETING_CONNECTIONS, COMPLETE_CONNECTIONS], ids=["extended", "complete"])
def test_weights_have_fixed_sum_and_are_invariant_to_rigid_motion(c, edges):
    points = np.random.default_rng(42).normal(size=(33, 3))
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    pose = map_mediapipe_to_skeleton(points)
    moved = map_mediapipe_to_skeleton(points @ rotation.T + [1, 2, 3])
    weights = compute_proximity_weights(pose, c, edges)
    assert set(weights) == set(edges)
    assert sum(weights.values()) == pytest.approx(34.0)
    assert compute_proximity_weights(moved, c, edges) == pytest.approx(weights)
    if c == 0:
        np.testing.assert_allclose(list(weights.values()), 34.0 / len(edges))


@pytest.mark.parametrize("c", [-1.0, np.nan, np.inf])
def test_invalid_proximity_coefficient(c):
    pose = map_mediapipe_to_skeleton(np.zeros((33, 3)))
    with pytest.raises(ValueError, match="finite and non-negative"):
        compute_proximity_weights(pose, c)

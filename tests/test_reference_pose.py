from dataclasses import replace

import numpy as np
import pytest

from melman.pose.skeleton.melman_mapping import map_robotq_to_skeleton, melman_tpose
from melman.pose.skeleton.reference_pose import compute_reference_lengths, estimate_human_tpose
from melman.pose.skeleton.skeleton import RETARGETING_CONNECTIONS
from melman.retargeting.retargeting_cost import RetargetingCost
from melman.retargeting.proximity_weights import compute_proximity_weights


def test_melman_tpose_preserves_robot_state(kinematics):
    neutral = kinematics.model.qpos0.copy()
    current = neutral + 0.2
    before = map_robotq_to_skeleton(current, kinematics)
    pose = melman_tpose(kinematics)
    np.testing.assert_array_equal(kinematics.model.qpos0, neutral)
    np.testing.assert_array_equal(kinematics.data.qpos, current)
    np.testing.assert_allclose(kinematics.get_body_position("Left_End_Effector"), before.L_WRIST)
    np.testing.assert_allclose(pose.L_WRIST - pose.L_SHOULDER, [0, 0.2246, 0], atol=1e-10)
    np.testing.assert_allclose(pose.R_WRIST - pose.R_SHOULDER, [0, -0.2246, 0], atol=1e-10)
    assert np.linalg.norm(pose.L_WRIST - pose.R_WRIST) == pytest.approx(0.6262)


def test_reconstructed_reference_matches_melman_geometry(kinematics):
    standing = map_robotq_to_skeleton(kinematics.model.qpos0, kinematics)
    outlier = replace(standing, L_WRIST=standing.L_WRIST + 2.0)
    human = estimate_human_tpose([standing, outlier, standing])
    robot = melman_tpose(kinematics)
    assert human.L_WRIST[1] > human.L_ELBOW[1] > human.L_SHOULDER[1] > 0
    assert human.R_WRIST[1] < human.R_ELBOW[1] < human.R_SHOULDER[1] < 0
    assert human.L_TOE[0] > human.L_HEEL[0]
    assert human.CHEST[2] > human.PELVIS[2] > human.L_ANKLE[2]
    # Melman's shoulder bar is offset laterally by 0.159 mm relative to its pelvis.
    lengths = compute_reference_lengths(human)
    assert set(lengths) == set(RETARGETING_CONNECTIONS)
    assert lengths == pytest.approx(compute_reference_lengths(robot), abs=0.00016)
    cost = RetargetingCost(kinematics, robot, human)
    assert cost.compute(standing, standing, compute_proximity_weights(standing, 0.0)[0]) < 1e-6


def test_no_valid_skeletons():
    with pytest.raises(ValueError, match="No valid skeletons"):
        estimate_human_tpose([])


def test_comparison_centres_both_skeletons_at_same_scale(kinematics, monkeypatch):
    from melman.visualization import skeleton_viewer as viewer

    robot = melman_tpose(kinematics)
    human = estimate_human_tpose([robot])
    monkeypatch.setattr(viewer.plt, "show", lambda: None)
    viewer.compare_tposes(human, robot)
    fig = viewer.plt.gcf()
    try:
        left, right = fig.axes
        np.testing.assert_allclose(left.get_w_lims(), right.get_w_lims())
        for ax, pose in zip(fig.axes, (human, robot)):
            spine = np.array(ax.lines[0].get_data_3d()).T
            np.testing.assert_allclose(spine[0], pose.CHEST - pose.PELVIS)
            np.testing.assert_allclose(spine[1], np.zeros(3))
    finally:
        viewer.plt.close(fig)

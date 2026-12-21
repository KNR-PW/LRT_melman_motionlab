from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from melman.robot.floating_base import load_floating_model
from melman.stability.static_stability import compute_stability_margin, compute_support_polygon
from melman.visualization.stability_overlay import StabilityOverlay, margin_endpoint, project_world
from melman.visualization.trajectory_viewer import TrajectoryViewer


def cameras():
    axes = dict(forward=np.array([0., 0., -1.]), up=np.array([0., 1., 0.]),
                frustum_near=0.1, frustum_top=0.05, frustum_bottom=-0.05)
    return [SimpleNamespace(pos=np.array([x, 0, 1]), **axes) for x in (-0.03, 0.03)]


def test_mono_projection():
    points = np.array([[0, 0, 0], [0.1, 0.1, 0], [0.1, 0.1, 0.5]])
    np.testing.assert_array_equal(project_world(points, cameras(), 640, 720), [[320, 360], [392, 288], [464, 216]])
    assert project_world(np.array([[0, 0, 2]]), cameras(), 640, 720) is None


@pytest.mark.parametrize("point", [[0.05, 0.06], [0.1, 0.1], [0.2, 0.3], [0, -0.5]])
def test_displayed_segment_matches_margin(point):
    polygon = np.array([[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]])
    hull = compute_support_polygon(polygon)
    margin = compute_stability_margin(np.r_[point, 0.5], hull)
    endpoint = margin_endpoint(np.asarray(point), polygon)
    assert np.linalg.norm(endpoint - point) == pytest.approx(abs(margin))


def test_viewer_handles_invalid_frames_legacy_contacts_and_stepping(kinematics, tmp_path):
    model = load_floating_model(kinematics.mj_model_path)
    path = tmp_path / "clip.npz"
    np.savez(path, timestamps_ms=np.arange(4) * 40, valid=np.array([True, True, True, False]),
             joint_names=np.array([model.joint(i).name for i in range(1, model.njnt)]),
             q_ref=np.zeros((4, 18)), base_quat=np.tile([1., 0, 0, 0], (4, 1)),
             base_position=np.array([[0, 0, -0.005935], [0, 0, 0.1], [0, 0, -0.03], [0, 0, np.nan]]))
    renderer = Mock(model=model, height=720, width=640)
    renderer.renderer.scene.camera = cameras()
    renderer.render.return_value = np.zeros((720, 640, 3), dtype=np.uint8)
    with patch("melman.visualization.trajectory_viewer.cv.VideoCapture"):
        viewer = TrajectoryViewer(tmp_path / "clip.mp4", path, renderer)
    np.testing.assert_array_equal(viewer.overlay.results["status"], ["INSIDE", "NO_SUPPORT", "EXCESSIVE_PENETRATION", "INVALID"])
    for i in range(4):
        image = viewer.render_frame(i, np.zeros((720, 400, 3), dtype=np.uint8))
        assert image.shape == (720, 1440, 3)
        assert image[:, -400:].any()
        assert image[:, 400:-400].any() == (i != 3)
    assert renderer.render.call_count == 3
    viewer.handle_keyboard(ord("a"))
    assert viewer.paused and viewer.frame_idx == 0
    viewer.handle_keyboard(ord("d"))
    assert viewer.paused and viewer.frame_idx == 1
    viewer.handle_keyboard(ord(" "))
    assert not viewer.paused
    viewer.handle_keyboard(27)
    assert not viewer.running


def test_no_valid_pose_in_overlay():
    overlay = StabilityOverlay(dict(contact_points=np.full((1, 2, 4, 3), np.nan), com=np.full((1, 3), np.nan), tolerance=np.array(0.005)))
    np.testing.assert_array_equal(overlay.top_pixels(np.zeros(2)), [200, 336])

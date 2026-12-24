import numpy as np
import pytest

from melman.pose.skeleton.melman_mapping import map_robotq_to_skeleton, melman_tpose
from melman.retargeting.collision_cost import CollisionCost, check_collisions
from melman.retargeting.optimize_trajectory import save_reference
from melman.retargeting.retargeting_cost import RetargetingCost


@pytest.mark.parametrize("angle", [0.0, 0.03, 0.07, 0.12, 0.17])
def test_distance_gradient_on_penetrating_poses(kinematics, angle):
    collision = CollisionCost(kinematics.mj_model_path)
    q = np.random.default_rng(42).normal(0, 0.01, 18)
    q[1], q[7] = angle, -angle
    value, gradient = collision.evaluate(q)
    assert value > 0
    numeric = [(collision.evaluate(q + e)[0] - collision.evaluate(q - e)[0]) / 2e-6 for e in np.eye(18) * 1e-6]
    np.testing.assert_allclose(gradient, numeric, atol=1e-7, rtol=1e-5)
    assert collision.evaluate(q - gradient * 0.1)[0] < value


def test_proximity_before_touch_and_cache(kinematics):
    collision = CollisionCost(kinematics.mj_model_path)
    q = np.zeros(18)
    q[13], q[16] = -0.08, 0.08
    assert collision.evaluate(q)[0] == 0
    q[16] = 0.03
    assert CollisionCost(kinematics.mj_model_path, 0).evaluate(q)[0] == 0
    value, grad = collision.evaluate(q)
    assert value > 0 and grad[16] < 0
    grad[:] = 0
    assert collision.evaluate(q)[1][16] < 0
    np.testing.assert_array_equal(kinematics.model.geom_margin, 0)


@pytest.mark.parametrize("key", ["collision_margin", "collision_scale"])
@pytest.mark.parametrize("bad", [-0.1, np.inf, np.nan])
def test_invalid_collision_settings(kinematics, key, bad):
    pose = melman_tpose(kinematics)
    with pytest.raises(ValueError, match=key):
        RetargetingCost(kinematics, pose, pose, **{key: bad})


def test_joint_cost_and_gradient_include_collisions(kinematics):
    pose = melman_tpose(kinematics)
    cost = RetargetingCost(kinematics, pose, pose, collision_scale=200, joint_scale=0)
    q = np.random.default_rng(42).normal(0, 0.01, 18)
    robot = map_robotq_to_skeleton(q, kinematics)
    weights = dict.fromkeys(cost.connections, 0.0)
    value, grad = cost.collision.evaluate(q)
    assert value > 0
    assert cost.compute(robot, pose, weights, q=q) == pytest.approx(value * 200)
    np.testing.assert_allclose(cost.gradient(robot, pose, weights, q=q), grad * 200)


def test_validation_includes_interpolation_and_rejects_bad_export(kinematics, tmp_path):
    path = kinematics.mj_model_path
    model = kinematics.model
    angles = np.zeros((2, 18))
    angles[:, 12] = [-1.3, 1.3]
    angles[:, 13] = 0.1
    angles[:, 16] = 0.08
    data = dict(q_ref=angles, timestamps_ms=np.array([0, 40]), valid=np.ones(2, bool),
                joint_names=np.array([model.joint(i).name for i in range(18)]))
    report = check_collisions(path, data)
    assert report["collision_frames"] == 0 and report["collision_samples"] > 0
    assert report["collision_samples_checked"] == 41
    ref = melman_tpose(kinematics)
    cost = RetargetingCost(kinematics, ref, ref, collision_scale=100)
    output = tmp_path / "test.npz"
    with pytest.raises(RuntimeError, match="Reference rejected"):
        save_reference(output, data, cost)
    assert not output.exists()
    angles[:, 13] = -0.08
    save_reference(output, data, cost)
    with np.load(output) as archive:
        assert archive["collision_samples"] == 0


def test_invalid_frames_split_interpolation(kinematics):
    q = np.zeros((3, 18))
    q[:, 12] = [-1.3, 0, 1.3]
    q[:, 13] = 0.1
    q[:, 16] = 0.08
    q[1] = np.nan
    data = dict(q_ref=q, timestamps_ms=np.array([0, 40, 80]), valid=np.array([True, False, True]),
                joint_names=np.array([kinematics.model.joint(i).name for i in range(18)]))
    report = check_collisions(kinematics.mj_model_path, data)
    assert report["collision_samples_checked"] == 2 and report["collision_samples"] == 0

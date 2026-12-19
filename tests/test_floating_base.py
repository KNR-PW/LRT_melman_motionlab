import mujoco
import numpy as np

from melman.pose.skeleton.mediapipe_mapping import map_mediapipe_to_skeleton
from melman.pose.skeleton.melman_mapping import map_robotq_to_skeleton
from melman.retargeting.proximity_weights import compute_proximity_weights
from melman.retargeting.retarget_sequence import RetargetSequence
from melman.retargeting.retargeting_solver import RetargetingSolver, RetargetingSolverParams
from melman.robot.floating_base import load_floating_model


def test_floating_model_preserves_neutral_pose_and_joint_order(kinematics):
    fixed = kinematics.model
    floating = load_floating_model(kinematics.mj_model_path)
    assert (floating.nq, floating.nv) == (25, 24)
    assert floating.joint("root").type.item() == mujoco.mjtJoint.mjJNT_FREE
    for i in range(fixed.njnt):
        joint = fixed.joint(i)
        assert floating.joint(joint.name).qposadr.item() == joint.qposadr.item() + 7

    q = np.linspace(-0.3, 0.3, fixed.nq)
    kinematics.forward_kinematics(q)
    data = mujoco.MjData(floating)
    data.qpos[7:] = q
    mujoco.mj_forward(floating, data)
    np.testing.assert_allclose(data.xpos, kinematics.data.xpos)


def test_torso_rotation_uses_optimal_height_and_holds_missing_frame(kinematics, cost):
    # Synthetic landmarks with the lateral axis along Y and the spine along Z.
    pose = np.random.default_rng(42).normal(size=(33, 3))
    pose[[11, 12, 23, 24]] = [[0, 1, 2], [0, -1, 2], [0, 1, 0], [0, -1, 0]]
    yaw = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    world = np.stack([pose, pose @ yaw.T, np.full_like(pose, np.nan)])
    solver = RetargetingSolver(RetargetingSolverParams(1, 0.01), cost)
    sequence = RetargetSequence(solver)
    skeletons = [map_mediapipe_to_skeleton(frame) for frame in world]
    result = sequence.solve(np.array([0, 500, 540]), skeletons)
    np.testing.assert_array_equal(result["valid"], [True, True, False])
    for key in ("q_ref", "base_position", "base_quat"):
        np.testing.assert_array_equal(result[key][1], result[key][2])

    model = load_floating_model(kinematics.mj_model_path)
    data = mujoco.MjData(model)
    data.qpos[:] = np.r_[result["base_position"][1], result["base_quat"][1], result["q_ref"][1]]
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.body("Trunk").xmat.reshape(3, 3), yaw, atol=1e-10)
    pelvis = (data.body("Left_Hip").xpos + data.body("Right_Hip").xpos) / 2
    robot = map_robotq_to_skeleton(result["q_ref"][1], kinematics)
    _, ground = compute_proximity_weights(skeletons[1], 0.0)
    height = cost.optimal_root_height(robot, skeletons[1], yaw, ground)
    np.testing.assert_allclose(pelvis, [0, 0, height], atol=1e-8)

    limited = sequence.solve(np.array([0, 50]), skeletons[:2])
    angle = 2 * np.arccos(limited["base_quat"][1, 0])
    np.testing.assert_allclose(angle, sequence.max_base_speed * 0.05)

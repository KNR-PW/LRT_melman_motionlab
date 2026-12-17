import numpy as np

from melman.pose.skeleton.skeleton import Skeleton
from melman.robot.melman_kinematics import MelmanKinematics


def melman_tpose(kinematics: MelmanKinematics) -> Skeleton:
    """Return the FK reference with both arms horizontal, preserving the current pose."""
    q = kinematics.model.qpos0.copy()
    for name, angle in (("LAx", -np.pi / 2), ("RAx", np.pi / 2)):
        joint = kinematics.model.joint(name)
        lower, upper = kinematics.get_dof_limit(name)
        if not lower <= angle <= upper:
            raise ValueError(f"T-pose exceeds limits for {name}")
        q[joint.qposadr.item()] = angle

    previous = kinematics.data.qpos.copy()
    try:
        return map_robotq_to_skeleton(q, kinematics)
    finally:
        kinematics.forward_kinematics(previous)


def map_robotq_to_skeleton(q: np.ndarray, kinematics: MelmanKinematics) -> Skeleton:
    """Return Melman's landmarks in the world frame, in metres."""

    if not np.isfinite(q).all():
        raise ValueError("Joint angles must be finite")

    kinematics.forward_kinematics(q)

    l_shoulder = kinematics.get_body_position("Left_Arm")
    r_shoulder = kinematics.get_body_position("Right_Arm")
    l_hip = kinematics.get_body_position("Left_Hip")
    r_hip = kinematics.get_body_position("Right_Hip")

    def foot_points(name: str) -> tuple[np.ndarray, np.ndarray]:
        origin = kinematics.get_body_position(name)
        rotation = kinematics.get_body_orientation(name).reshape(3, 3)
        heel_local = np.array([-0.070, 0.0, -0.038])
        toe_local = np.array([0.064, 0.0, -0.038])

        return origin + rotation @ heel_local, origin + rotation @ toe_local

    l_heel, l_toe = foot_points("Left_Foot")
    r_heel, r_toe = foot_points("Right_Foot")

    return Skeleton(
        CHEST=(l_shoulder + r_shoulder) / 2,
        PELVIS=(l_hip + r_hip) / 2,

        L_SHOULDER=l_shoulder,
        L_ELBOW=kinematics.get_body_position("Left_Forearm"),
        L_WRIST=kinematics.get_body_position("Left_End_Effector"),

        R_SHOULDER=r_shoulder,
        R_ELBOW=kinematics.get_body_position("Right_Forearm"),
        R_WRIST=kinematics.get_body_position("Right_End_Effector"),

        L_HIP=l_hip,
        L_KNEE=kinematics.get_body_position("Left_Shank"),
        L_ANKLE=kinematics.get_body_position("Left_Ankle"),
        L_HEEL=l_heel,
        L_TOE=l_toe,

        R_HIP=r_hip,
        R_KNEE=kinematics.get_body_position("Right_Shank"),
        R_ANKLE=kinematics.get_body_position("Right_Ankle"),
        R_HEEL=r_heel,
        R_TOE=r_toe,
    )


def get_body_name(landmark: str) -> str:

    # Torso
    if landmark == "CHEST":
        return "Trunk"
    if landmark == "PELVIS":
        return "Trunk"

    # Left arm
    if landmark == "L_SHOULDER":
        return "Left_Arm"
    if landmark == "L_ELBOW":
        return "Left_Forearm"
    if landmark == "L_WRIST":
        return "Left_End_Effector"

    # Right arm
    if landmark == "R_SHOULDER":
        return "Right_Arm"
    if landmark == "R_ELBOW":
        return "Right_Forearm"
    if landmark == "R_WRIST":
        return "Right_End_Effector"

    # Left leg
    if landmark == "L_HIP":
        return "Left_Hip"
    if landmark == "L_KNEE":
        return "Left_Shank"
    if landmark == "L_ANKLE":
        return "Left_Ankle"
    if landmark == "L_HEEL":
        return "Left_Foot"
    if landmark == "L_TOE":
        return "Left_Foot"

    # Right leg
    if landmark == "R_HIP":
        return "Right_Hip"
    if landmark == "R_KNEE":
        return "Right_Shank"
    if landmark == "R_ANKLE":
        return "Right_Ankle"
    if landmark == "R_HEEL":
        return "Right_Foot"
    if landmark == "R_TOE":
        return "Right_Foot"

    raise ValueError(f"Unknown skeleton landmark: {landmark}")

import numpy as np

from melman.pose.skeleton.human_skeleton import HumanSkeleton

"pose landmarker model https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker#video_4"

def map_mediapipe_to_skeleton(poses: np.ndarray) -> HumanSkeleton:
    if poses.shape != (33, 3):
        raise ValueError(f"Expected shape (33, 3), got {poses.shape}")

    chest = (poses[11] + poses[12]) / 2
    pelvis = (poses[23] + poses[24]) / 2

    return HumanSkeleton(
        CHEST=chest,
        PELVIS=pelvis,

        L_SHOULDER = poses[11],
        L_ELBOW = poses[13],
        L_WRIST = poses[15],

        R_SHOULDER = poses[12],
        R_ELBOW = poses[14],
        R_WRIST = poses[16],

        L_HIP = poses[23],
        L_KNEE = poses[25],
        L_ANKLE = poses[27],
        L_HEEL = poses[29],
        L_TOE = poses[31],

        R_HIP = poses[24],
        R_KNEE = poses[26],
        R_ANKLE = poses[28],
        R_HEEL = poses[30],
        R_TOE = poses[32]
    )
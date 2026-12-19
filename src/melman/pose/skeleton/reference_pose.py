
import numpy as np

from melman.pose.skeleton.skeleton import (
    RETARGETING_CONNECTIONS,
    SKELETON_CONNECTIONS,
    Skeleton,
)


def estimate_bone_lengths(skeletons: list[Skeleton]) -> dict[tuple[str, str], float]:

    bone_lengths = {}

    for start, end in SKELETON_CONNECTIONS:

        lengths = []

        for skeleton in skeletons:

            v = getattr(skeleton, end) - getattr(skeleton, start)
            length = np.linalg.norm(v)

            if np.isfinite(length) and length > 1e-8:
                lengths.append(length)

        if not lengths:
            raise ValueError(f"Cannot estimate bone length: {start} - {end}")

        bone_lengths[(start, end)] = float(np.median(lengths))

    return bone_lengths


def reconstruct_tpose(bone_lengths: dict[tuple[str, str], float]) -> Skeleton:

    def length(start: str, end: str) -> float:
        return bone_lengths[(start, end)]

    # Melman torso frame: X forward, Y left, Z up.
    forward = np.array([1.0, 0.0, 0.0])
    left = np.array([0.0, 1.0, 0.0])
    right = -left
    up = np.array([0.0, 0.0, 1.0])
    down = -up

    # Torso
    pelvis = np.zeros(3)
    chest = (pelvis + up * length("CHEST", "PELVIS"))

    # Shoulder width
    half_shoulder_width = (length("CHEST", "L_SHOULDER") + length("CHEST", "R_SHOULDER")) / 2

    # Left arm
    l_shoulder = chest + left * half_shoulder_width
    l_elbow = (l_shoulder + left * length("L_SHOULDER", "L_ELBOW"))
    l_wrist = (l_elbow + left * length("L_ELBOW", "L_WRIST"))

    # Right arm
    r_shoulder = chest + right * half_shoulder_width
    r_elbow = (r_shoulder + right * length("R_SHOULDER", "R_ELBOW"))
    r_wrist = (r_elbow + right * length("R_ELBOW", "R_WRIST"))

    # Hip width
    half_hip_width = (length("PELVIS", "L_HIP") + length("PELVIS", "R_HIP")) / 2

    # Left leg
    l_hip = pelvis + left * half_hip_width
    l_knee = (l_hip + down * length("L_HIP", "L_KNEE"))
    l_ankle = (l_knee + down * length("L_KNEE", "L_ANKLE"))

    # Right leg
    r_hip = pelvis + right * half_hip_width
    r_knee = (r_hip + down * length("R_HIP", "R_KNEE"))
    r_ankle = (r_knee + down * length("R_KNEE", "R_ANKLE"))

    
    def reconstruct_foot(ankle: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray]:

        ankle_heel = length(f"{side}_ANKLE", f"{side}_HEEL")
        ankle_toe = length(f"{side}_ANKLE", f"{side}_TOE")
        heel_toe = length(f"{side}_HEEL", f"{side}_TOE")

        # Projection of the ankle onto the heel-toe axis.
        projection = (ankle_heel**2 + heel_toe**2 - ankle_toe**2) / (2 * heel_toe)

        height_squared = ankle_heel**2 - projection**2

        if height_squared <= 1e-12:
            raise ValueError(f"Invalid reference foot geometry: {side}")

        height = np.sqrt(height_squared)

        heel = (ankle - forward * projection + down * height)

        toe = heel + forward * heel_toe

        return heel, toe

    l_heel, l_toe = reconstruct_foot(l_ankle, "L")
    r_heel, r_toe = reconstruct_foot(r_ankle, "R")

    return Skeleton(
        CHEST=chest,
        PELVIS=pelvis,

        L_SHOULDER=l_shoulder,
        L_ELBOW=l_elbow,
        L_WRIST=l_wrist,

        R_SHOULDER=r_shoulder,
        R_ELBOW=r_elbow,
        R_WRIST=r_wrist,

        L_HIP=l_hip,
        L_KNEE=l_knee,
        L_ANKLE=l_ankle,
        L_HEEL=l_heel,
        L_TOE=l_toe,

        R_HIP=r_hip,
        R_KNEE=r_knee,
        R_ANKLE=r_ankle,
        R_HEEL=r_heel,
        R_TOE=r_toe,
    )


def compute_reference_lengths(tpose: Skeleton, connections: tuple[tuple[str, str], ...] = RETARGETING_CONNECTIONS) -> dict[tuple[str, str], float]:

    reference_lengths = {}

    for start, end in connections:

        v = getattr(tpose, end) - getattr(tpose, start)
        length = np.linalg.norm(v)

        if not np.isfinite(length) or length <= 1e-8:
            raise ValueError(f"Invalid reference length: {start} - {end}")

        reference_lengths[(start, end)] = float(length)

    return reference_lengths


def compute_reference_height(tpose: Skeleton) -> float:
    z_feet = 0.25 * (tpose.L_HEEL[2] + tpose.R_HEEL[2] + tpose.L_TOE[2] + tpose.R_TOE[2])
    height = tpose.PELVIS[2] - z_feet

    if np.linalg.norm(height) <= 1e-8:
        raise ValueError("Invalid reference height")

    return height


def estimate_human_tpose(skeletons: list[Skeleton]) -> Skeleton:

    if not skeletons:
        raise ValueError("No valid skeletons for human T-pose estimation")
    bone_lengths = estimate_bone_lengths(skeletons)

    return reconstruct_tpose(bone_lengths)

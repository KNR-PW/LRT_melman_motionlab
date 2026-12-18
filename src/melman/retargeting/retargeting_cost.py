
from dataclasses import fields

import numpy as np

from melman.pose.skeleton.melman_mapping import get_body_name
from melman.pose.skeleton.reference_pose import compute_reference_lengths
from melman.pose.skeleton.skeleton import RETARGETING_CONNECTIONS, Skeleton
from melman.robot.melman_kinematics import MelmanKinematics


class RetargetingCost:

    def __init__(self, kinematics: MelmanKinematics, robot_tpose: Skeleton, human_tpose: Skeleton, connections: tuple[tuple[str, str], ...] = RETARGETING_CONNECTIONS):
        self.kin = kinematics
        self.connections = connections
        self.robot_reference_lengths = compute_reference_lengths(robot_tpose, self.connections)
        self.human_reference_lengths = compute_reference_lengths(human_tpose, self.connections)


    def compute(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, weights: dict[tuple[str, str], float]) -> float:
        return self.direction_cost(robot_skeleton, human_skeleton, weights)


    def direction_cost(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, weights: dict[tuple[str, str], float]) -> float:

        cost = 0.0

        for start, end in self.connections:

            weight = weights[(start, end)]
            v_rob = getattr(robot_skeleton, end) - getattr(robot_skeleton, start)
            v_hum = getattr(human_skeleton, end) - getattr(human_skeleton, start)

            v_rob_normalized = v_rob / self.robot_reference_lengths[(start, end)]
            v_hum_normalized = v_hum / self.human_reference_lengths[(start, end)]

            diff = v_hum_normalized - v_rob_normalized

            cost += weight * np.dot(diff, diff)

        return float(cost)


    def gradient(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, weights: dict[tuple[str, str], float]) -> np.ndarray:
        return self.direction_gradient(robot_skeleton, human_skeleton, weights)


    def direction_gradient(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, weights: dict[tuple[str, str], float]) -> np.ndarray:

        grad = np.zeros(self.kin.model.nv)

        skeleton_jacobian = {}

        # dp/dq
        for point in fields(robot_skeleton):
            name = point.name
            body_name = get_body_name(name)
            position = getattr(robot_skeleton, name)

            skeleton_jacobian[name] = self.kin.compute_jacobian(body_name, position)

        for start, end in self.connections:
            weight = weights[(start, end)]
            v_hum = getattr(human_skeleton, end) - getattr(human_skeleton, start)
            v_rob = getattr(robot_skeleton, end) - getattr(robot_skeleton, start)

            l_hum = self.human_reference_lengths[(start, end)]
            l_rob = self.robot_reference_lengths[(start, end)]

            v_hum_normalized = v_hum / l_hum
            v_rob_normalized = v_rob / l_rob

            # dv/dq
            dv = skeleton_jacobian[end] - skeleton_jacobian[start]

            # dv_norm/dv
            dv_norm = np.identity(3) / l_rob

            # d_eps/dv_norm
            d_eps = -np.identity(3)

            # dF/d_eps
            dF_deps = 2 * weight * (v_hum_normalized - v_rob_normalized)

            grad += dF_deps @ d_eps @ dv_norm @ dv

        return grad

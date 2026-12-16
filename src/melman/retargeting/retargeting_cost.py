from melman.pose.skeleton.skeleton import Skeleton, SKELETON_CONNECTIONS
import numpy as np
from melman.robot.melman_kinematics import MelmanKinematics
from dataclasses import fields
from melman.pose.skeleton.melman_mapping import get_body_name

class RetargetingCost:
    
    def __init__(self, kinematics: MelmanKinematics):
        self.kin = kinematics
    

    def compute(self, robot_skeleton: Skeleton, human_skeleton: Skeleton) -> float:
        return self.direction_cost(1.0, robot_skeleton, human_skeleton)


    def direction_cost(self, weight: float, robot_skeleton: Skeleton, human_skeleton: Skeleton) -> float:
        
        cost = 0
        for start, end in SKELETON_CONNECTIONS:
            v_rob = getattr(robot_skeleton, end) - getattr(robot_skeleton, start)
            v_hum = getattr(human_skeleton, end) - getattr(human_skeleton, start)

            v_rob_normalized = v_rob / np.linalg.norm(v_rob)
            v_hum_normalized = v_hum / np.linalg.norm(v_hum)

            diff = v_hum_normalized - v_rob_normalized

            cost += weight * np.dot(diff, diff)

        return float(cost)
    

    def gradient(self, robot_skeleton: Skeleton, human_skeleton: Skeleton) -> np.ndarray:
        return self.direction_gradient(1.0, robot_skeleton, human_skeleton)


    def direction_gradient(self, weight: float, robot_skeleton: Skeleton, human_skeleton: Skeleton) -> np.ndarray:
        grad = np.zeros(self.kin.model.nv)

        skeleton_jacobian = {}

        # dp/dq 
        for point in fields(robot_skeleton):
            # sequence compatible with ndarrays defined in Skeleton dataclass
            name = point.name
            body_name = get_body_name(name)
            position = getattr(robot_skeleton, name)

            skeleton_jacobian[name] = self.kin.compute_jacobian(body_name, position)

        for start, end in SKELETON_CONNECTIONS:
            
            v_hum = getattr(human_skeleton, end) - getattr(human_skeleton, start)
            v_hum_normalized = v_hum / np.linalg.norm(v_hum)
            
            # dv/dp
            dv = skeleton_jacobian[end] - skeleton_jacobian[start]

            # dv_norm / dv
            v_rob = getattr(robot_skeleton, end) - getattr(robot_skeleton, start)
            v_rob_length = np.linalg.norm(v_rob)
            v_rob_normalized = v_rob / v_rob_length

            dv_norm = (1 / v_rob_length) * (np.identity(3) - np.outer(v_rob_normalized, v_rob_normalized))

            #d_eps / dv_norm
            d_eps = -np.identity(3)

            #d_sum / d_eps
            dF_deps = 2 * weight * (v_hum_normalized - v_rob_normalized)

            grad += dF_deps @ d_eps @ dv_norm @ dv
        
        return grad
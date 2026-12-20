from dataclasses import dataclass

import numpy as np

from melman.pose.skeleton.melman_mapping import map_robotq_to_skeleton
from melman.pose.skeleton.skeleton import Skeleton
from melman.retargeting.retargeting_cost import RetargetingCost


@dataclass(frozen=True)
class RetargetingSolverParams:
    # Number of gradient descent steps per target frame.
    iterations: int
    # Step size applied to the gradient before enforcing joint limits.
    rate: float

    def __post_init__(self) -> None:
        if (isinstance(self.iterations, (bool, np.bool_)) or not isinstance(self.iterations, (int, np.integer)) or self.iterations <= 0):
            raise ValueError(f"iterations must be a positive integer, got {self.iterations!r}")

        if not np.isfinite(self.rate) or self.rate <= 0:
            raise ValueError(f"rate must be finite and greater than zero, got {self.rate!r}")


class RetargetingSolver:

    def __init__(self, params: RetargetingSolverParams, retargeting_cost: RetargetingCost):
        self.params = params
        self.cost = retargeting_cost


    def set_params(self, params: RetargetingSolverParams):
        self.params = params


    def solve(self, q_initial: np.ndarray, human_skeleton: Skeleton, weights: dict[tuple[str, str], float], *, world_skeleton: Skeleton, rotation: np.ndarray, ground_weights: np.ndarray, contact_weights: np.ndarray | None = None, q_prev: np.ndarray | None = None, dt: float | None = None, q_prev_prev: np.ndarray | None = None, dt_prev: float | None = None) -> tuple[np.ndarray, float]:
        """Optimize the local pose and return joint angles and world pelvis height."""
        kin = self.cost.kin
        q_min = np.full(kin.model.nq, -np.inf)
        q_max = np.full(kin.model.nq, np.inf)

        for joint_id in range(kin.model.njnt):
            joint = kin.model.joint(joint_id)
            q_index = joint.qposadr.item()
            q_min[q_index], q_max[q_index] = kin.get_dof_limit(joint.name)

        q = np.clip(q_initial, q_min, q_max)

        for _ in range(self.params.iterations):
            robot_skeleton = map_robotq_to_skeleton(q, kin)
            height = self.cost.optimal_root_height(robot_skeleton, world_skeleton, rotation, ground_weights, contact_weights)
            grad, _ = self.cost.gradient(robot_skeleton, human_skeleton, weights, world_skeleton=world_skeleton, rotation=rotation, root_height=height, ground_weights=ground_weights, contact_weights=contact_weights, q=q, q_prev=q_prev, dt=dt, q_prev_prev=q_prev_prev, dt_prev=dt_prev)
            q_next = np.clip(q - self.params.rate * grad, q_min, q_max)

            if np.linalg.norm(q_next - q) < 1e-6:
                q = q_next
                break

            q = q_next

        robot_skeleton = map_robotq_to_skeleton(q, kin)
        return q, self.cost.optimal_root_height(robot_skeleton, world_skeleton, rotation, ground_weights, contact_weights)

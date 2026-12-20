from dataclasses import dataclass

import numpy as np

from melman.pose.skeleton.melman_mapping import get_foot_contact_points, map_robotq_to_skeleton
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


    def solve(self, q_initial: np.ndarray, human_skeleton: Skeleton, weights: dict[tuple[str, str], float], *, world_skeleton: Skeleton, rotation: np.ndarray, ground_weights: np.ndarray, contact_weights: np.ndarray | None = None, q_prev: np.ndarray | None = None, dt: float | None = None, q_prev_prev: np.ndarray | None = None, dt_prev: float | None = None, foot_anchors: np.ndarray | None = None, sliding_weights: np.ndarray | None = None, root_xy_target: np.ndarray | None = None) -> tuple[np.ndarray, float, np.ndarray]:
        """Return joint angles, world pelvis height and world pelvis XY."""
        if foot_anchors is not None or sliding_weights is not None or root_xy_target is not None:
            if foot_anchors is None or foot_anchors.shape != (2, 2) or not np.isfinite(foot_anchors).all():
                raise ValueError("Expected finite foot_anchors of shape (2, 2)")
            if sliding_weights is None or sliding_weights.shape != (2,) or not np.all((sliding_weights >= 0) & (sliding_weights <= 1)):
                raise ValueError("Expected two sliding_weights in [0, 1]")
            if root_xy_target is None or root_xy_target.shape != (2,) or not np.isfinite(root_xy_target).all():
                raise ValueError("Expected finite root_xy_target of shape (2,)")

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
            grad, _ = self.cost.gradient(robot_skeleton, human_skeleton, weights, world_skeleton=world_skeleton, rotation=rotation, root_height=height, ground_weights=ground_weights, contact_weights=contact_weights, q=q, q_prev=q_prev, dt=dt, q_prev_prev=q_prev_prev, dt_prev=dt_prev, foot_anchors=foot_anchors, sliding_weights=sliding_weights, root_xy_target=root_xy_target)
            q_next = np.clip(q - self.params.rate * grad, q_min, q_max)

            if np.linalg.norm(q_next - q) < 1e-6:
                q = q_next
                break

            q = q_next

        robot_skeleton = map_robotq_to_skeleton(q, kin)
        height = self.cost.optimal_root_height(robot_skeleton, world_skeleton, rotation, ground_weights, contact_weights)
        root_xy = np.zeros(2)
        if self.cost.sliding_scale > 0 and foot_anchors is not None:
            foot_xy = self.cost._foot_xy(get_foot_contact_points(kin), robot_skeleton.PELVIS, rotation)
            root_xy = self.cost.optimal_root_xy(foot_xy, foot_anchors, sliding_weights, root_xy_target)
        return q, height, root_xy

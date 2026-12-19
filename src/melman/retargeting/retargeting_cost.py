
import numpy as np

from melman.pose.skeleton.melman_mapping import get_body_name, get_foot_contact_points
from melman.pose.skeleton.reference_pose import (
    compute_reference_height,
    compute_reference_lengths,
)
from melman.pose.skeleton.skeleton import RETARGETING_CONNECTIONS, Skeleton
from melman.retargeting.proximity_weights import graph_point_names
from melman.robot.melman_kinematics import MelmanKinematics

DEFAULT_CONTACT_SCALE = 100.0


class RetargetingCost:

    def __init__(self, kinematics: MelmanKinematics, robot_tpose: Skeleton, human_tpose: Skeleton, connections: tuple[tuple[str, str], ...] = RETARGETING_CONNECTIONS, ground_scale: float = 1.0, contact_scale: float = DEFAULT_CONTACT_SCALE):
        if not np.isfinite(ground_scale) or ground_scale < 0:
            raise ValueError("ground_scale must be finite and non-negative")
        self.ground_scale = ground_scale
        if not np.isfinite(contact_scale) or contact_scale < 0:
            raise ValueError("contact_scale must be finite and non-negative")
        self.contact_scale = contact_scale
        self.kin = kinematics
        self.connections = connections
        self.robot_reference_lengths = compute_reference_lengths(robot_tpose, self.connections)
        self.human_reference_lengths = compute_reference_lengths(human_tpose, self.connections)
        self.robot_reference_height = compute_reference_height(robot_tpose)
        self.human_reference_height = compute_reference_height(human_tpose)

        self._names = graph_point_names(connections)
        self._bodies = tuple(get_body_name(name) for name in self._names)
        indices = {name: i for i, name in enumerate(self._names)}
        self._pelvis_index = indices.get("PELVIS")
        self._incidence = np.zeros((len(connections), len(self._names)))
        for row, (start, end) in enumerate(connections):
            self._incidence[row, indices[start]] = -1.0
            self._incidence[row, indices[end]] = 1.0

        self._robot_lengths = np.array([self.robot_reference_lengths[edge] for edge in connections])[:, None]
        self._human_lengths = np.array([self.human_reference_lengths[edge] for edge in connections])[:, None]


    def _edge_errors(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, weights: dict[tuple[str, str], float]) -> tuple[np.ndarray, np.ndarray]:
        robot = np.array([getattr(robot_skeleton, name) for name in self._names], dtype=float).reshape(-1, 3)
        human = np.array([getattr(human_skeleton, name) for name in self._names], dtype=float).reshape(-1, 3)
        robot_edges = (self._incidence @ robot) / self._robot_lengths
        human_edges = (self._incidence @ human) / self._human_lengths
        edge_weights = np.array([weights[edge] for edge in self.connections])
        return robot_edges - human_edges, edge_weights


    def compute(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, weights: dict[tuple[str, str], float], *, world_skeleton=None, rotation=None, root_height=None, ground_weights=None, contact_weights: np.ndarray | None = None) -> float:
        """Evaluate the current FK pose. Contact flags are ordered left, right."""
        value = self.direction_cost(robot_skeleton, human_skeleton, weights)
        if world_skeleton is None and rotation is None and root_height is None and ground_weights is None and contact_weights is None:
            return value
        value += self.ground_scale * self.ground_cost(robot_skeleton, world_skeleton, rotation, root_height, ground_weights)
        if self._has_contact(contact_weights):
            heights = self._contact_heights(get_foot_contact_points(self.kin), robot_skeleton.PELVIS, rotation, root_height)
            value += self.contact_scale * self.contact_cost(heights, contact_weights)
        return value


    def direction_cost(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, weights: dict[tuple[str, str], float]) -> float:

        errors, edge_weights = self._edge_errors(robot_skeleton, human_skeleton, weights)
        return float(edge_weights @ np.sum(errors ** 2, axis=1))


    def _ground_errors(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, rotation: np.ndarray, root_height: float, ground_weights: np.ndarray) -> np.ndarray:

        if human_skeleton is None or rotation is None or root_height is None or ground_weights is None:
            raise ValueError("Ground evaluation requires world skeleton, rotation, root height and ground weights")
        if ground_weights.shape != (len(self._names),) or not np.isfinite(ground_weights).all() or np.any(ground_weights < 0):
            raise ValueError(f"Expected {len(self._names)} finite, non-negative ground weights")

        if rotation.shape != (3, 3) or not np.isfinite(rotation).all() or not np.isfinite(root_height):
            raise ValueError("Expected a finite 3x3 rotation and a finite pelvis height")

        human = np.array([getattr(human_skeleton, name) for name in self._names], dtype=float).reshape(-1, 3)
        robot = np.array([getattr(robot_skeleton, name) for name in self._names], dtype=float).reshape(-1, 3)

        human_heights = human[:, 2]
        robot_local = robot - robot_skeleton.PELVIS
        robot_rotated = robot_local @ rotation.T
        robot_heights = robot_rotated[:, 2] + root_height

        return robot_heights / self.robot_reference_height - human_heights / self.human_reference_height


    def optimal_root_height(self, robot_skeleton: Skeleton, world_skeleton: Skeleton, rotation: np.ndarray, ground_weights: np.ndarray, contact_weights: np.ndarray | None = None) -> float:
        """Minimize ground and contact costs for the current FK pose and fixed rotation."""
        errors = self._ground_errors(robot_skeleton, world_skeleton, rotation, 0.0, ground_weights)
        numerator = -self.ground_scale * self.robot_reference_height * (ground_weights @ errors)
        total = self.ground_scale * ground_weights.sum()
        if self._has_contact(contact_weights):
            # Each active foot contributes one weight divided equally among its four corners.
            heights = self._contact_heights(get_foot_contact_points(self.kin), robot_skeleton.PELVIS, rotation, 0.0)
            numerator -= self.contact_scale * (contact_weights @ heights.mean(axis=1))
            total += self.contact_scale * contact_weights.sum()
        if total <= 0:
            # With no height term the minimum is non-unique. Preserve the ground-only estimate.
            if self.ground_scale == 0 and ground_weights.sum() > 0:
                return float(-self.robot_reference_height * (ground_weights @ errors) / ground_weights.sum())
            raise ValueError("Cannot determine root height without positive ground weights or active contact")
        return float(numerator / total)


    def ground_cost(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, rotation: np.ndarray, root_height: float, ground_weights: np.ndarray) -> float:
        errors = self._ground_errors(robot_skeleton, human_skeleton, rotation, root_height, ground_weights)
        return float(ground_weights @ (errors ** 2))


    def direction_gradient(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, weights: dict[tuple[str, str], float]) -> np.ndarray:
        """Return XYZ derivatives of direction_cost in self._names order."""
        errors, edge_weights = self._edge_errors(robot_skeleton, human_skeleton, weights)
        edge_grad = 2.0 * edge_weights[:, None] * errors / self._robot_lengths
        return self._incidence.T @ edge_grad


    def ground_gradient(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, rotation: np.ndarray, root_height: float, ground_weights: np.ndarray) -> tuple[np.ndarray, float]:
        """Return XYZ derivatives of ground_cost in self._names order and the pelvis height derivative."""
        errors = self._ground_errors(robot_skeleton, human_skeleton, rotation, root_height, ground_weights)
        height_grad = 2.0 * ground_weights * errors / self.robot_reference_height
        grad_h = float(height_grad.sum())

        point_grad = height_grad[:, None] * rotation[2]
        if self._pelvis_index is not None:
            point_grad[self._pelvis_index] -= grad_h * rotation[2]
        return point_grad, grad_h


    def _has_contact(self, contact_weights: np.ndarray | None) -> bool:
        if contact_weights is None:
            return False
        if contact_weights.shape != (2,) or contact_weights.dtype.kind not in "bfiu":
            raise ValueError("Expected numeric contact_weights of shape (2,)")
        if not (0 <= contact_weights[0] <= 1 and 0 <= contact_weights[1] <= 1):
            raise ValueError("contact_weights must be finite and in [0, 1]")
        return self.contact_scale > 0 and bool(contact_weights.any())


    def _contact_heights(self, contact_points: np.ndarray, pelvis: np.ndarray, rotation: np.ndarray, root_height: float) -> np.ndarray:
        contact_local = contact_points - pelvis
        contact_rotated = contact_local @ rotation.T
        contact_heights = contact_rotated[:, :, 2] + root_height

        return contact_heights


    def contact_cost(self, contact_heights: np.ndarray, contact_weights: np.ndarray) -> float:
        errors = contact_heights / self.robot_reference_height

        return float(contact_weights @ np.mean(errors ** 2, axis=1))


    def contact_gradient(self, contact_heights: np.ndarray, contact_weights: np.ndarray, rotation: np.ndarray) -> tuple[np.ndarray, float]:
        """Return sole corner XYZ derivatives (2, 4, 3) and the root height derivative."""
        height_grad = contact_weights[:, None] * contact_heights / (2.0 * self.robot_reference_height ** 2)
        point_grad = height_grad[:, :, None] * rotation[2]
        return point_grad, float(height_grad.sum())


    def gradient(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, weights: dict[tuple[str, str], float], *, world_skeleton=None, rotation=None, root_height=None, ground_weights=None, contact_weights: np.ndarray | None = None) -> np.ndarray | tuple[np.ndarray, float]:
        """Return joint derivatives and optionally the height derivative. FK must match robot_skeleton."""
        point_grad = self.direction_gradient(robot_skeleton, human_skeleton, weights)
        grad_h = None
        if world_skeleton is not None or rotation is not None or root_height is not None or ground_weights is not None or contact_weights is not None:
            ground_grad, grad_h = self.ground_gradient(robot_skeleton, world_skeleton, rotation, root_height, ground_weights)
            point_grad += self.ground_scale * ground_grad
            grad_h *= self.ground_scale

        grad_q = np.zeros(self.kin.model.nv)
        if self._has_contact(contact_weights):
            points = get_foot_contact_points(self.kin)
            heights = self._contact_heights(points, robot_skeleton.PELVIS, rotation, root_height)
            corner_grad, contact_h = self.contact_gradient(heights, contact_weights, rotation)
            grad_h += self.contact_scale * contact_h
            if self._pelvis_index is not None:
                point_grad[self._pelvis_index] -= self.contact_scale * contact_h * rotation[2]
            for i, body in enumerate(("Left_Foot", "Right_Foot")):
                if contact_weights[i]:
                    for point, derivative in zip(points[i], corner_grad[i]):
                        grad_q += self.contact_scale * (derivative @ self.kin.compute_jacobian(body, point))

        for name, body, derivative in zip(self._names, self._bodies, point_grad):
            jacobian = self.kin.compute_jacobian(body, getattr(robot_skeleton, name))
            grad_q += derivative @ jacobian

        if grad_h is not None:
            return grad_q, grad_h
        return grad_q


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
DEFAULT_VELOCITY_SCALE = 0.001
DEFAULT_ACCELERATION_SCALE = 1e-6
DEFAULT_JOINT_SCALE = 0.01
DEFAULT_PENETRATION_SCALE = 100.0
DEFAULT_SLIDING_SCALE = 5.0
DEFAULT_ROOT_XY_SCALE = 1.0


class RetargetingCost:

    def __init__(self, kinematics: MelmanKinematics, robot_tpose: Skeleton, human_tpose: Skeleton, 
                 connections: tuple[tuple[str, str]] = RETARGETING_CONNECTIONS, ground_scale: float = 1.0, 
                 contact_scale: float = DEFAULT_CONTACT_SCALE, velocity_scale: float = DEFAULT_VELOCITY_SCALE, 
                 acceleration_scale: float = DEFAULT_ACCELERATION_SCALE, joint_scale: float = DEFAULT_JOINT_SCALE, 
                 q_rest: np.ndarray | None = None, penetration_scale: float = DEFAULT_PENETRATION_SCALE,
                 sliding_scale: float = DEFAULT_SLIDING_SCALE, root_xy_scale: float = DEFAULT_ROOT_XY_SCALE):
        
        if not np.isfinite(ground_scale) or ground_scale < 0:
            raise ValueError("ground_scale must be finite and non-negative")
        self.ground_scale = ground_scale
        if not np.isfinite(contact_scale) or contact_scale < 0:
            raise ValueError("contact_scale must be finite and non-negative")
        self.contact_scale = contact_scale
        if not np.isfinite(velocity_scale) or velocity_scale < 0:
            raise ValueError("velocity_scale must be finite and non-negative")
        self.velocity_scale = velocity_scale
        if not np.isfinite(acceleration_scale) or acceleration_scale < 0:
            raise ValueError("acceleration_scale must be finite and non-negative")
        self.acceleration_scale = acceleration_scale
        if not np.isfinite(joint_scale) or joint_scale < 0:
            raise ValueError("joint_scale must be finite and non-negative")
        self.joint_scale = joint_scale
        if not np.isfinite(penetration_scale) or penetration_scale < 0:
            raise ValueError("penetration_scale must be finite and non-negative")
        self.penetration_scale = penetration_scale
        if not np.isfinite(sliding_scale) or sliding_scale < 0:
            raise ValueError("sliding_scale must be finite and non-negative")
        if not np.isfinite(root_xy_scale) or root_xy_scale <= 0:
            raise ValueError("root_xy_scale must be finite and positive")
        self.sliding_scale = sliding_scale
        self.root_xy_scale = root_xy_scale

        model = kinematics.model
        self.q_rest = np.array(model.qpos0 if q_rest is None else q_rest, dtype=float, copy=True)
        if self.q_rest.shape != (model.nq,) or not np.isfinite(self.q_rest).all():
            raise ValueError("Expected one finite angle per joint in q_rest")
        for i in range(model.njnt):
            joint = model.joint(i)
            lower, upper = joint.range
            if joint.limited.item() and not lower <= self.q_rest[joint.qposadr.item()] <= upper:
                raise ValueError(f"q_rest exceeds limits for {joint.name}")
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


    def compute(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, weights: dict[tuple[str, str], float], *, world_skeleton=None, rotation=None, root_height=None, ground_weights=None, contact_weights: np.ndarray | None = None, q: np.ndarray | None = None, q_prev: np.ndarray | None = None, dt: float | None = None, q_prev_prev: np.ndarray | None = None, dt_prev: float | None = None, foot_anchors: np.ndarray | None = None, sliding_weights: np.ndarray | None = None, root_xy_target: np.ndarray | None = None) -> float:
        """Evaluate the current FK pose, minimizing over world XY when anchors are supplied."""
        value = self.direction_cost(robot_skeleton, human_skeleton, weights)
        if q is not None and self.joint_scale > 0:
            value += self.joint_scale * self.joint_cost(q)
        if self._has_velocity(q, q_prev, dt):
            value += self.velocity_scale * self.velocity_cost(q, q_prev, dt)
        if self._has_acceleration(q, q_prev, q_prev_prev, dt, dt_prev):
            value += self.acceleration_scale * self.acceleration_cost(q, q_prev, q_prev_prev, dt, dt_prev)
        if world_skeleton is None and rotation is None and root_height is None and ground_weights is None and contact_weights is None:
            return value
        value += self.ground_scale * self.ground_cost(robot_skeleton, world_skeleton, rotation, root_height, ground_weights)
        has_contact = self._has_contact(contact_weights)
        sliding = self.sliding_scale > 0 and foot_anchors is not None
        if has_contact or self.penetration_scale > 0 or sliding:
            points = get_foot_contact_points(self.kin)
            heights = self._contact_heights(points, robot_skeleton.PELVIS, rotation, root_height)
            if sliding:
                foot_xy = self._foot_xy(points, robot_skeleton.PELVIS, rotation)
                root_xy = self.optimal_root_xy(foot_xy, foot_anchors, sliding_weights, root_xy_target)
                value += self.sliding_scale * self.sliding_cost(foot_xy, root_xy, foot_anchors, sliding_weights)
                value += self.root_xy_scale * self.root_xy_cost(root_xy, root_xy_target)
            if has_contact:
                value += self.contact_scale * self.contact_cost(heights, contact_weights)
            if self.penetration_scale > 0:
                value += self.penetration_scale * self.penetration_cost(heights)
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
        """Minimize ground, contact and penetration costs at fixed pose and rotation."""
        errors = self._ground_errors(robot_skeleton, world_skeleton, rotation, 0.0, ground_weights)
        numerator = -self.ground_scale * self.robot_reference_height * (ground_weights @ errors)
        total = self.ground_scale * ground_weights.sum()
        has_contact = self._has_contact(contact_weights)
        if has_contact or self.penetration_scale > 0:
            heights = self._contact_heights(get_foot_contact_points(self.kin), robot_skeleton.PELVIS, rotation, 0.0)
        if has_contact:
            numerator -= self.contact_scale * (contact_weights @ heights.mean(axis=1))
            total += self.contact_scale * contact_weights.sum()
        if total <= 0:
            # With only penetration active any height clearing both soles is optimal.
            if self.ground_scale == 0 and ground_weights.sum() > 0:
                height = float(-self.robot_reference_height * (ground_weights @ errors) / ground_weights.sum())
                return max(height, float(-heights.min())) if self.penetration_scale > 0 else height
            raise ValueError("Cannot determine root height without positive ground weights or active contact")

        height = numerator / total
        if self.penetration_scale > 0:
            # Add the deepest corner first. Each update stays below its threshold,
            # so all previously added corners remain active.
            weight = self.penetration_scale / 4.0
            for threshold in np.sort(-heights.ravel())[::-1]:
                if height >= threshold:
                    break
                numerator += weight * threshold
                total += weight
                height = numerator / total
        return float(height)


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


    def penetration_cost(self, contact_heights: np.ndarray) -> float:
        errors = np.minimum(contact_heights, 0.0) / self.robot_reference_height
        return float(np.sum(np.mean(errors ** 2, axis=1)))


    def penetration_gradient(self, contact_heights: np.ndarray, rotation: np.ndarray) -> tuple[np.ndarray, float]:
        height_grad = np.minimum(contact_heights, 0.0) / (2.0 * self.robot_reference_height ** 2)
        return height_grad[:, :, None] * rotation[2], float(height_grad.sum())


    @staticmethod
    def _foot_xy(contact_points: np.ndarray, pelvis: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        """Sole centers relative to the pelvis, in horizontal world axes."""
        return (contact_points.mean(axis=1) - pelvis) @ rotation[:2].T


    def optimal_root_xy(self, foot_xy: np.ndarray, foot_anchors: np.ndarray, sliding_weights: np.ndarray, root_xy_target: np.ndarray) -> np.ndarray:
        """Minimize the sum of support drift and pelvis tracking costs."""
        offsets = foot_anchors - foot_xy
        numerator = self.sliding_scale * (sliding_weights @ offsets) + self.root_xy_scale * root_xy_target
        return numerator / (self.sliding_scale * sliding_weights.sum() + self.root_xy_scale)


    def sliding_cost(self, foot_xy: np.ndarray, root_xy: np.ndarray, foot_anchors: np.ndarray, sliding_weights: np.ndarray) -> float:
        errors = (foot_xy + root_xy - foot_anchors) / self.robot_reference_height
        return float(sliding_weights @ np.sum(errors ** 2, axis=1))


    def root_xy_cost(self, root_xy: np.ndarray, root_xy_target: np.ndarray) -> float:
        error = (root_xy - root_xy_target) / self.robot_reference_height
        return float(error @ error)


    def sliding_gradient(self, foot_xy: np.ndarray, root_xy: np.ndarray, foot_anchors: np.ndarray, sliding_weights: np.ndarray, rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return local corner derivatives and the world XY translation derivative."""
        errors = foot_xy + root_xy - foot_anchors
        xy_grad = 2.0 * sliding_weights[:, None] * errors / self.robot_reference_height ** 2
        center_grad = xy_grad @ rotation[:2]
        return np.repeat(center_grad[:, None, :] / 4.0, 4, axis=1), xy_grad.sum(axis=0)


    def _joint_error(self, q: np.ndarray) -> np.ndarray:
        if q.shape != self.q_rest.shape:
            raise ValueError("Expected one angle per joint in q")
        return q - self.q_rest


    def joint_cost(self, q: np.ndarray) -> float:
        error = self._joint_error(q)
        return float(error @ error)


    def joint_gradient(self, q: np.ndarray) -> np.ndarray:
        return 2.0 * self._joint_error(q)


    def _has_velocity(self, q: np.ndarray | None, q_prev: np.ndarray | None, dt: float | None) -> bool:
        if q_prev is None and dt is None:
            return False
        if q is None or q_prev is None or dt is None:
            raise ValueError("Velocity regularization requires q, q_prev and dt")
        if q.shape != (self.kin.model.nq,) or q_prev.shape != q.shape:
            raise ValueError("Expected one angle per joint in q and q_prev")
        return self.velocity_scale > 0


    def velocity_cost(self, q: np.ndarray, q_prev: np.ndarray, dt: float) -> float:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")

        velocity = (q - q_prev) / dt

        return float(velocity @ velocity)


    def velocity_gradient(self, q: np.ndarray, q_prev: np.ndarray, dt: float) -> np.ndarray:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")

        return 2.0 * (q - q_prev) / dt ** 2


    def _has_acceleration(self, q: np.ndarray | None, q_prev: np.ndarray | None, q_prev_prev: np.ndarray | None, dt: float | None, dt_prev: float | None) -> bool:
        if q_prev_prev is None and dt_prev is None:
            return False
        if q is None or q_prev is None or q_prev_prev is None or dt is None or dt_prev is None:
            raise ValueError("Acceleration regularization requires three poses and two intervals")
        if q_prev_prev.shape != q.shape:
            raise ValueError("Expected one angle per joint in q_prev_prev")
        return self.acceleration_scale > 0


    @staticmethod
    def _acceleration(q: np.ndarray, q_prev: np.ndarray, q_prev_prev: np.ndarray, dt: float, dt_prev: float) -> np.ndarray:
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(dt_prev) or dt_prev <= 0:
            raise ValueError("dt and dt_prev must be finite and positive")

        velocity = (q - q_prev) / dt
        velocity_prev = (q_prev - q_prev_prev) / dt_prev
        return 2.0 * (velocity - velocity_prev) / (dt + dt_prev)


    def acceleration_cost(self, q: np.ndarray, q_prev: np.ndarray, q_prev_prev: np.ndarray, dt: float, dt_prev: float) -> float:
        acceleration = self._acceleration(q, q_prev, q_prev_prev, dt, dt_prev)
        return float(acceleration @ acceleration)


    def acceleration_gradient(self, q: np.ndarray, q_prev: np.ndarray, q_prev_prev: np.ndarray, dt: float, dt_prev: float) -> np.ndarray:
        acceleration = self._acceleration(q, q_prev, q_prev_prev, dt, dt_prev)
        return 4.0 * acceleration / (dt * (dt + dt_prev))


    def gradient(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, weights: dict[tuple[str, str], float], *, world_skeleton=None, rotation=None, root_height=None, ground_weights=None, contact_weights: np.ndarray | None = None, q: np.ndarray | None = None, q_prev: np.ndarray | None = None, dt: float | None = None, q_prev_prev: np.ndarray | None = None, dt_prev: float | None = None, foot_anchors: np.ndarray | None = None, sliding_weights: np.ndarray | None = None, root_xy_target: np.ndarray | None = None) -> np.ndarray | tuple[np.ndarray, float]:
        """Differentiate the XY-minimized cost. FK must match robot_skeleton."""
        point_grad = self.direction_gradient(robot_skeleton, human_skeleton, weights)
        grad_h = None
        if world_skeleton is not None or rotation is not None or root_height is not None or ground_weights is not None or contact_weights is not None:
            ground_grad, grad_h = self.ground_gradient(robot_skeleton, world_skeleton, rotation, root_height, ground_weights)
            point_grad += self.ground_scale * ground_grad
            grad_h *= self.ground_scale

        grad_q = np.zeros(self.kin.model.nv)
        has_contact = self._has_contact(contact_weights)
        sliding = self.sliding_scale > 0 and foot_anchors is not None
        if grad_h is not None and (has_contact or self.penetration_scale > 0 or sliding):
            points = get_foot_contact_points(self.kin)
            heights = self._contact_heights(points, robot_skeleton.PELVIS, rotation, root_height)
            corner_grad = np.zeros_like(points)
            foot_grad_h = 0.0
            if has_contact:
                contact_grad, contact_h = self.contact_gradient(heights, contact_weights, rotation)
                corner_grad += self.contact_scale * contact_grad
                foot_grad_h += self.contact_scale * contact_h
            if self.penetration_scale > 0:
                penetration_grad, penetration_h = self.penetration_gradient(heights, rotation)
                corner_grad += self.penetration_scale * penetration_grad
                foot_grad_h += self.penetration_scale * penetration_h

            if sliding:
                foot_xy = self._foot_xy(points, robot_skeleton.PELVIS, rotation)
                root_xy = self.optimal_root_xy(foot_xy, foot_anchors, sliding_weights, root_xy_target)
                # At the XY minimum the total derivative with respect to translation is zero.
                sliding_grad, sliding_xy = self.sliding_gradient(foot_xy, root_xy, foot_anchors, sliding_weights, rotation)
                corner_grad += self.sliding_scale * sliding_grad
                if self._pelvis_index is not None:
                    point_grad[self._pelvis_index] -= self.sliding_scale * (sliding_xy @ rotation[:2])

            grad_h += foot_grad_h
            if self._pelvis_index is not None:
                point_grad[self._pelvis_index] -= foot_grad_h * rotation[2]
            for i, body in enumerate(("Left_Foot", "Right_Foot")):
                for point, derivative in zip(points[i], corner_grad[i]):
                    if derivative.any():
                        grad_q += derivative @ self.kin.compute_jacobian(body, point)

        for name, body, derivative in zip(self._names, self._bodies, point_grad):
            jacobian = self.kin.compute_jacobian(body, getattr(robot_skeleton, name))
            grad_q += derivative @ jacobian

        if q is not None and self.joint_scale > 0:
            grad_q += self.joint_scale * self.joint_gradient(q)
        if self._has_velocity(q, q_prev, dt):
            grad_q += self.velocity_scale * self.velocity_gradient(q, q_prev, dt)
        if self._has_acceleration(q, q_prev, q_prev_prev, dt, dt_prev):
            grad_q += self.acceleration_scale * self.acceleration_gradient(q, q_prev, q_prev_prev, dt, dt_prev)

        if grad_h is not None:
            return grad_q, grad_h
        return grad_q

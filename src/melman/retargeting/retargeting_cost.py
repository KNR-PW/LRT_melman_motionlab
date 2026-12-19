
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

        self._names = tuple(dict.fromkeys(name for edge in connections for name in edge))
        self._bodies = tuple(get_body_name(name) for name in self._names)
        indices = {name: i for i, name in enumerate(self._names)}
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


    def compute(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, weights: dict[tuple[str, str], float]) -> float:
        return self.direction_cost(robot_skeleton, human_skeleton, weights)


    def direction_cost(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, weights: dict[tuple[str, str], float]) -> float:

        errors, edge_weights = self._edge_errors(robot_skeleton, human_skeleton, weights)
        return float(edge_weights @ np.sum(errors ** 2, axis=1))


    def gradient(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, weights: dict[tuple[str, str], float]) -> np.ndarray:
        return self.direction_gradient(robot_skeleton, human_skeleton, weights)


    def direction_gradient(self, robot_skeleton: Skeleton, human_skeleton: Skeleton, weights: dict[tuple[str, str], float]) -> np.ndarray:

        errors, edge_weights = self._edge_errors(robot_skeleton, human_skeleton, weights)
        edge_grad = 2.0 * edge_weights[:, None] * errors / self._robot_lengths

        # Accumulate signed edge contributions at the endpoints before applying each point Jacobian.
        point_grad = self._incidence.T @ edge_grad
        grad = np.zeros(self.kin.model.nv)
        for name, body, derivative in zip(self._names, self._bodies, point_grad):
            jacobian = self.kin.compute_jacobian(body, getattr(robot_skeleton, name))
            grad += derivative @ jacobian

        return grad

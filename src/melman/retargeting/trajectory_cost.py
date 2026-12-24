"""Spatial costs at fixed targets and temporal derivatives across valid frames."""

import numpy as np

from melman.pose.skeleton.melman_mapping import get_foot_contact_points, map_robotq_to_skeleton
from melman.retargeting.retargeting_cost import RetargetingCost
from melman.retargeting.dynamic_stability_cost import DynamicParams, DynamicStabilityCost


class TrajectoryCost:

    def __init__(self, retargeting_cost: RetargetingCost, timestamps_ms: np.ndarray, frames: list[dict | None] | None = None, trajectory: dict | None = None, dynamic_params: DynamicParams | None = None):
        self.cost = retargeting_cost
        self.timestamps = np.asarray(timestamps_ms, dtype=float) / 1000.0
        if self.timestamps.ndim != 1 or not self.timestamps.size or not np.isfinite(self.timestamps).all():
            raise ValueError("Expected a non-empty vector of finite timestamps")
        self.dt = np.diff(self.timestamps)
        if np.any(self.dt <= 0):
            raise ValueError("Expected strictly increasing timestamps")

        n = len(self.timestamps)
        if frames is not None and len(frames) != n:
            raise ValueError("Expected one frame per timestamp")
        if frames is not None and any(f is not None and any(f.get(k) is not None for k in ("q_prev", "q_prev_prev", "dt", "dt_prev")) for f in frames):
            raise ValueError("Frame options cannot include local temporal terms in a global objective")
        self.frames = frames
        self.valid = np.ones(n, dtype=bool) if frames is None else np.array([f is not None for f in frames])
        if not self.valid.any():
            raise ValueError("No valid frames to optimize")

        # Each pair starts at i, each triple is centered at j. Never span a gap.
        adjacent = self.valid[:-1] & self.valid[1:]
        self.pairs = np.flatnonzero(adjacent)
        self.centers = np.flatnonzero(adjacent[:-1] & adjacent[1:]) + 1
        self.dynamic = None
        if dynamic_params is not None and any((dynamic_params.dynamic_scale, dynamic_params.load_scale, dynamic_params.flight_scale, dynamic_params.pelvis_acceleration_scale)):
            if trajectory is None or frames is None:
                raise ValueError("Dynamic optimization requires a prepared trajectory")
            self.dynamic = DynamicStabilityCost(self, trajectory, dynamic_params)
        self.shape = (n, self.cost.kin.model.nq + (3 if self.dynamic else 0))


    def _velocity(self, Q: np.ndarray) -> np.ndarray:
        i = self.pairs
        return (Q[i + 1] - Q[i]) / self.dt[i, None]


    def velocity_cost(self, Q: np.ndarray) -> float:
        return float(np.sum(self._velocity(Q) ** 2))


    def velocity_gradient(self, Q: np.ndarray) -> np.ndarray:
        gradient = np.zeros_like(Q, dtype=float)
        i = self.pairs
        derivative = 2.0 * self._velocity(Q) / self.dt[i, None]
        gradient[i] -= derivative
        gradient[i + 1] += derivative
        return gradient


    def _acceleration(self, Q: np.ndarray) -> np.ndarray:
        j = self.centers
        before = self.dt[j - 1, None]
        after = self.dt[j, None]
        v_prev = (Q[j] - Q[j - 1]) / before
        v_next = (Q[j + 1] - Q[j]) / after
        return 2.0 * (v_next - v_prev) / (before + after)


    def acceleration_cost(self, Q: np.ndarray) -> float:
        return float(np.sum(self._acceleration(Q) ** 2))


    def acceleration_gradient(self, Q: np.ndarray) -> np.ndarray:
        gradient = np.zeros_like(Q, dtype=float)
        j = self.centers
        before = self.dt[j - 1, None]
        after = self.dt[j, None]
        derivative = 4.0 * self._acceleration(Q) / (before + after)
        gradient[j - 1] += derivative / before
        gradient[j] -= derivative * (1.0 / before + 1.0 / after)
        gradient[j + 1] += derivative / after
        return gradient


    def _evaluate(self, Q: np.ndarray, gradient: np.ndarray | None = None, base_position: np.ndarray | None = None) -> np.ndarray:
        """Assign each temporal term to its last frame for per-frame reporting."""
        if self.frames is None:
            raise ValueError("Spatial evaluation requires prepared frames")
        if Q.shape != self.shape or not np.isfinite(Q[self.valid]).all():
            raise ValueError(f"Expected finite trajectory on valid rows of shape {self.shape}")

        values = np.full(len(Q), np.nan)
        cost = self.cost
        X = Q
        Q = X[:, :cost.kin.model.nq]
        joint_grad = None if gradient is None else gradient[:, :cost.kin.model.nq]
        for i in np.flatnonzero(self.valid):
            frame = self.frames[i]
            q = Q[i]
            robot = map_robotq_to_skeleton(q, cost.kin)
            rotation = frame["rotation"]
            if self.dynamic:
                self.dynamic.capture(i)
                h = X[i, -1]
                frame = dict(frame, pelvis_xy=X[i, -3:-1])
            else:
                h = cost.optimal_root_height(robot, frame["world_skeleton"], rotation, frame["ground_weights"], frame["contact_weights"], frame.get("support_weights"))

            # No q_prev or dt here. All temporal terms are accumulated below.
            values[i] = cost.compute(robot, q=q, root_height=h, **frame)
            if gradient is not None:
                joint_grad[i], root_grad = cost.gradient(robot, q=q, root_height=h, **frame)
                if self.dynamic:
                    gradient[i, -3:] = root_grad

            if base_position is not None:
                xy = np.zeros(2)
                if self.dynamic:
                    xy = X[i, -3:-1]
                elif cost.sliding_scale > 0 and "foot_anchors" in frame:
                    feet = cost._foot_xy(get_foot_contact_points(cost.kin), robot.PELVIS, rotation)
                    xy = cost.optimal_root_xy(feet, frame["foot_anchors"], frame["sliding_weights"], frame["root_xy_target"])
                base_position[i] = np.array([*xy, h]) - rotation @ robot.PELVIS

        if cost.velocity_scale > 0:
            values[self.pairs + 1] += cost.velocity_scale * np.sum(self._velocity(Q) ** 2, axis=1)
            if gradient is not None:
                joint_grad += cost.velocity_scale * self.velocity_gradient(Q)
        if cost.acceleration_scale > 0:
            values[self.centers + 1] += cost.acceleration_scale * np.sum(self._acceleration(Q) ** 2, axis=1)
            if gradient is not None:
                joint_grad += cost.acceleration_scale * self.acceleration_gradient(Q)
        if self.dynamic:
            values += self.dynamic.evaluate(X, gradient)
        return values


    def compute(self, Q: np.ndarray) -> float:
        return float(self._evaluate(Q)[self.valid].sum())


    def compute_and_gradient(self, Q: np.ndarray) -> tuple[float, np.ndarray]:
        gradient = np.zeros_like(Q, dtype=float)
        values = self._evaluate(Q, gradient=gradient)
        return float(values[self.valid].sum()), gradient


    def rebuild_trajectory(self, trajectory: dict[str, np.ndarray], Q: np.ndarray) -> dict[str, np.ndarray]:
        """Keep the original timeline and rotations, updating base translation and cost."""
        base = np.array(trajectory["base_position"], dtype=float, copy=True)
        values = self._evaluate(Q, base_position=base)
        if not np.isfinite(base[self.valid]).all() or not np.isfinite(values[self.valid]).all():
            raise ValueError("Non-finite optimized base position or cost")
        # A previous collision report describes the old angles only.
        updated = dict(trajectory)
        for key in ("collision_frames", "collision_samples", "collision_samples_checked", "collision_step_ms",
                    "max_self_penetration_mm", "worst_collision_time_ms", "worst_collision_pair"):
            updated.pop(key, None)
        return {**updated, "q_ref": Q[:, :self.cost.kin.model.nq].copy(), "base_position": base, "cost": values}

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from melman.retargeting.trajectory_cost import TrajectoryCost


class TrajectoryOptimizer:

    def __init__(self, trajectory_cost: TrajectoryCost, max_iterations: int = 100):
        if isinstance(max_iterations, (bool, np.bool_)) or not isinstance(max_iterations, (int, np.integer)) or max_iterations <= 0:
            raise ValueError("max_iterations must be a positive integer")
        self.trajectory_cost = trajectory_cost
        self.max_iterations = max_iterations


    def optimize(self, Q_initial: np.ndarray) -> tuple[np.ndarray, OptimizeResult]:
        """Optimize only valid frames, retaining placeholders at their source indices."""
        Q = np.array(Q_initial, dtype=float, copy=True)
        valid = self.trajectory_cost.valid
        if Q.shape != self.trajectory_cost.shape or not np.isfinite(Q[valid]).all():
            raise ValueError(f"Expected initial trajectory of shape {self.trajectory_cost.shape} with finite valid rows")

        kin = self.trajectory_cost.cost.kin
        model = kin.model
        if model.nq != model.nv or model.nq != model.njnt:
            raise ValueError("Expected the fixed-base model with one angle per joint")
        bounds = [None] * model.nq
        for i in range(model.njnt):
            joint = model.joint(i)
            bounds[joint.qposadr.item()] = tuple(kin.get_dof_limit(joint.name))

        # A small change in metres affects accelerations much more than a radian of joint motion.
        scale = np.ones(Q.shape[1])
        if self.trajectory_cost.dynamic:
            scale[-3:] = 0.1
            bounds.extend([(-np.inf, np.inf)] * 3)
        initial = Q[valid] / scale
        initial_value = None

        def objective(x):
            nonlocal initial_value
            Q[valid] = x.reshape(initial.shape) * scale
            value, gradient = self.trajectory_cost.compute_and_gradient(Q)
            if not np.isfinite(value) or not np.isfinite(gradient[valid]).all():
                raise FloatingPointError("Non-finite trajectory cost or gradient")
            if initial_value is None:
                initial_value = value
            return value, (gradient[valid] * scale).ravel()

        result = minimize(
            objective,
            initial.ravel(),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds * len(initial),
            options={"maxiter": self.max_iterations, "ftol": 1e-9, "gtol": 1e-5, "maxcor": 10},
        )
        # The last trial point evaluated by the line search need not be the accepted one.
        Q[valid] = result.x.reshape(initial.shape) * scale
        result.initial_cost = initial_value
        return Q, result

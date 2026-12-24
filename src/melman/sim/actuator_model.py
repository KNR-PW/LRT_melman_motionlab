"""Linear torque-speed envelope for Melman's direct, unit-gear torque inputs."""

import mujoco
import numpy as np


class ActuatorModel:
    """Approximate joint-side motor limits using the URDF speeds as no-load speeds."""

    def __init__(self, model: mujoco.MjModel, velocity_limits: np.ndarray) -> None:
        self.num_actuators = model.nu
        self.qvel_indices = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        self.torque_min = model.actuator_ctrlrange[:, 0].copy()
        self.torque_max = model.actuator_ctrlrange[:, 1].copy()
        self.velocity_limits = np.array(velocity_limits, dtype=float, copy=True)

        if self.velocity_limits.shape != (self.num_actuators,):
            raise ValueError("Invalid actuator velocity limits shape")
        if not np.isfinite(self.velocity_limits).all() or np.any(self.velocity_limits <= 0):
            raise ValueError("Velocity limits must be finite and positive")


    def compute_torque_limits(self, velocities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Reduce driving torque linearly, retaining the static bound for braking."""
        velocities = np.asarray(velocities, dtype=float)
        if velocities.shape != (self.num_actuators,) or not np.isfinite(velocities).all():
            raise ValueError("Invalid joint velocities")

        speed_ratio = velocities / self.velocity_limits
        lower = self.torque_min * np.clip(1.0 + speed_ratio, 0.0, 1.0)
        upper = self.torque_max * np.clip(1.0 - speed_ratio, 0.0, 1.0)
        return lower, upper


    def compute(self, data: mujoco.MjData, torques: np.ndarray) -> np.ndarray:
        """Return the feasible command in Nm for the measured joint velocities."""
        torques = np.asarray(torques, dtype=float)
        if torques.shape != (self.num_actuators,) or not np.isfinite(torques).all():
            raise ValueError("Invalid requested torques")

        lower, upper = self.compute_torque_limits(data.qvel[self.qvel_indices])
        return np.clip(torques, lower, upper)

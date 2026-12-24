import mujoco
import numpy as np


class PDController:
    """Compute joint torques using a proportional-derivative controller."""

    def __init__(self, model: mujoco.MjModel, kp: float | np.ndarray, kd: float | np.ndarray) -> None:
        self.num_actuators = model.nu

        joint_ids = model.actuator_trnid[:, 0]

        self.qpos_indices = model.jnt_qposadr[joint_ids]
        self.qvel_indices = model.jnt_dofadr[joint_ids]

        self.torque_min = model.actuator_ctrlrange[:, 0].copy()
        self.torque_max = model.actuator_ctrlrange[:, 1].copy()

        self.kp = np.broadcast_to(np.asarray(kp, dtype=float), (self.num_actuators,)).copy()
        self.kd = np.broadcast_to(np.asarray(kd, dtype=float), (self.num_actuators,)).copy()

        if not np.isfinite(self.kp).all() or np.any(self.kp < 0):
            raise ValueError("Kp must be finite and non-negative")

        if not np.isfinite(self.kd).all() or np.any(self.kd < 0):
            raise ValueError("Kd must be finite and non-negative")


    def compute(self, data: mujoco.MjData, q_ref: np.ndarray, dq_ref: np.ndarray | None = None) -> np.ndarray:
        q_ref = np.asarray(q_ref, dtype=float)

        if q_ref.shape != (self.num_actuators,) or not np.isfinite(q_ref).all():
            raise ValueError("Invalid reference joint positions")

        if dq_ref is None:
            dq_ref = np.zeros_like(q_ref)
        else:
            dq_ref = np.asarray(dq_ref, dtype=float)

        if dq_ref.shape != (self.num_actuators,) or not np.isfinite(dq_ref).all():
            raise ValueError("Invalid reference joint velocities")

        q = data.qpos[self.qpos_indices]
        dq = data.qvel[self.qvel_indices]

        position_error = q_ref - q
        velocity_error = dq_ref - dq

        torques = self.kp * position_error + self.kd * velocity_error

        return np.clip(torques, self.torque_min, self.torque_max)
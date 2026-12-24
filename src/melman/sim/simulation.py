import mujoco
import numpy as np

from melman.control.reference_motion import ReferenceMotion
from melman.pose.skeleton.melman_mapping import compute_foot_contact_points
from melman.sim.actuator_model import ActuatorModel
from melman.sim.simulation_model import SimulationModel


class Simulation:
    """One independent physics state for a Melman scene."""

    def __init__(self, scene: SimulationModel) -> None:
        self.scene = scene
        self.model = scene.model
        self.data = mujoco.MjData(self.model)
        self._reset_data = mujoco.MjData(self.model)
        self.actuator_model = ActuatorModel(self.model, scene.velocity_limits)
        self._qpos_indices = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        self._qvel_indices = self.model.jnt_dofadr[self.model.actuator_trnid[:, 0]]
        self._ground = self.model.geom("ground").id
        self._feet = {self.model.body("Left_Foot").id: 0, self.model.body("Right_Foot").id: 1}
        self.reset()


    def reset(self, q_init: np.ndarray | None = None) -> np.ndarray:
        """Place the lowest sole on the floor and return a copy of the motor angles in radians."""
        if q_init is not None:
            q_init = np.array(q_init, dtype=float, copy=True)
            if q_init.shape != (self.model.nu,) or not np.isfinite(q_init).all():
                raise ValueError(f"Expected {self.model.nu} finite joint angles in motor order")

        mujoco.mj_resetData(self.model, self.data)
        if q_init is None:
            self.data.joint("LAx").qpos[0] = -0.08
            self.data.joint("RAx").qpos[0] = 0.08
        else:
            self.data.qpos[self._qpos_indices] = q_init

        mujoco.mj_forward(self.model, self.data)
        self.data.joint("root").qpos[2] -= compute_foot_contact_points(self.data)[..., 2].min()
        mujoco.mj_forward(self.model, self.data)
        return self.data.qpos[self._qpos_indices].copy()


    def reset_from_motion(self, motion: ReferenceMotion, time: float = 0.0, playback_rate: float = 1.0) -> float:
        """Initialize a free-base state without stepping. Return the upward sole correction in metres."""
        if motion.joint_names != self.scene.joint_names:
            raise ValueError("Reference joint order does not match the simulation")
        if not 0 <= time <= motion.duration:
            raise ValueError("Invalid initialization time")
        if not 0 < playback_rate <= 1:
            raise ValueError("Invalid playback rate")

        q, dq = motion.sample(time)
        position, quaternion, linear, angular = motion.sample_base(time)
        if not np.isfinite(np.concatenate((q, dq, position, quaternion, linear, angular))).all():
            raise ValueError("Non-finite reference state")
        joint_ids = self.model.actuator_trnid[:, 0]
        lower, upper = self.model.jnt_range[joint_ids].T
        if np.any(self.model.jnt_limited[joint_ids] & ((q < lower - 1e-9) | (q > upper + 1e-9))):
            raise ValueError("Reference pose exceeds joint limits")

        # Reject invalid starts without changing the live state or viewer bindings.
        candidate = self._reset_data
        mujoco.mj_resetData(self.model, candidate)
        root = candidate.joint("root")
        root.qpos[:3] = position
        root.qpos[3:] = quaternion
        root.qvel[:3] = linear * playback_rate
        root.qvel[3:] = angular * playback_rate
        candidate.qpos[self._qpos_indices] = q
        candidate.qvel[self._qvel_indices] = dq * playback_rate

        # Compute sole geometry before the contact solver sees any penetration.
        mujoco.mj_fwdKinematics(self.model, candidate)
        lift = max(0.0, -float(compute_foot_contact_points(candidate)[..., 2].min()))
        root.qpos[2] += lift
        mujoco.mj_forward(self.model, candidate)
        for contact in candidate.contact:
            if contact.dist < -1e-8:
                bodies = [self.model.body(self.model.geom_bodyid[g]).name for g in contact.geom]
                raise ValueError(f"Initial penetration at {time:.6f} s between {bodies[0]} and {bodies[1]} ({-contact.dist * 1000:.3f} mm)")
        mujoco.mj_copyData(self.data, self.model, candidate)
        return lift


    def step(self, torques: np.ndarray) -> None:
        """Apply velocity-dependent motor limits and advance one physics step."""
        self.data.ctrl[:] = self.actuator_model.compute(self.data, torques)
        mujoco.mj_step(self.model, self.data)


    def get_foot_contact_forces(self) -> np.ndarray:
        """Sum normal ground forces in N from the last physics solve, left then right."""
        loads = np.zeros(2)
        wrench = np.empty(6)
        for index, contact in enumerate(self.data.contact):
            a, b = contact.geom
            if b == self._ground:
                a, b = b, a
            if a != self._ground or contact.efc_address < 0:
                continue
            foot = self._feet.get(self.model.geom_bodyid[b])
            if foot is not None:
                mujoco.mj_contactForce(self.model, self.data, index, wrench)
                loads[foot] += wrench[0]
        return loads

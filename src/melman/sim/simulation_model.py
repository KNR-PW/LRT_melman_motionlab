from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path

import mujoco

from melman.robot.floating_base import load_floating_spec


@dataclass(frozen=True)
class SimulationModelParams:
    """Scene settings. Optional joint overrides preserve the MJCF values when unset."""

    timestep: float = 0.002
    gravity: float = 9.81
    ground_friction: float = 1.0  # sliding friction coefficient
    damping: float | None = None  # N·m·s/rad
    armature: float | None = None  # kg·m^2
    frictionloss: float | None = None  # N·m

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None and field.default is None:
                continue
            if value is None or not isfinite(value) or value < 0:
                raise ValueError(f"{field.name} must be finite and non-negative")
        if self.timestep == 0:
            raise ValueError("timestep must be positive")


class SimulationModel:
    """Build a floating Melman scene with one direct torque input per hinge."""

    def __init__(self, model_path: Path, params: SimulationModelParams = SimulationModelParams()) -> None:
        self.params = params
        self.model = self._build_model(model_path)
        self.joint_names = tuple(self.model.joint(int(j)).name for j in self.model.actuator_trnid[:, 0])


    def _build_model(self, model_path: Path) -> mujoco.MjModel:
        spec = load_floating_spec(model_path)
        self._add_ground(spec)
        self._configure_physics(spec)
        self._add_actuators(spec)
        return spec.compile()


    def _add_ground(self, spec: mujoco.MjSpec) -> None:
        spec.worldbody.add_geom(
            name="ground",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            pos=[0, 0, 0],
            size=[0, 0, 0.1],
            priority=1,
            friction=[self.params.ground_friction, 0.005, 0.0001],
            rgba=[0.35, 0.38, 0.42, 1.0],
        )


    def _configure_physics(self, spec: mujoco.MjSpec) -> None:
        spec.option.timestep = self.params.timestep
        spec.option.gravity = [0, 0, -self.params.gravity]
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

        for joint in spec.joints:
            if joint.type != mujoco.mjtJoint.mjJNT_HINGE:
                continue
            if self.params.damping is not None:
                joint.damping[0] = self.params.damping
            if self.params.armature is not None:
                joint.armature = self.params.armature
            if self.params.frictionloss is not None:
                joint.frictionloss = self.params.frictionloss


    def _add_actuators(self, spec: mujoco.MjSpec) -> None:
        if spec.actuators:
            raise ValueError("Expected the raw Melman model without actuators")

        for joint in spec.joints:
            if joint.type == mujoco.mjtJoint.mjJNT_FREE:
                continue
            if joint.type != mujoco.mjtJoint.mjJNT_HINGE or not joint.name:
                raise ValueError("Expected named hinge joints for Melman motors")

            lower, upper = joint.actfrcrange
            if not (isfinite(lower) and isfinite(upper) and lower < 0 < upper):
                raise ValueError(f"Missing or invalid torque limits for joint {joint.name}")

            motor = spec.add_actuator(name=f"motor_{joint.name}")
            motor.set_to_motor()
            motor.trntype = mujoco.mjtTrn.mjTRN_JOINT
            motor.target = joint.name
            motor.gear = [1, 0, 0, 0, 0, 0]
            motor.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
            motor.ctrlrange = [lower, upper]

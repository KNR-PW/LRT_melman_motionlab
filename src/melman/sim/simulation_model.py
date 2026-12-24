from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np

from melman.robot.floating_base import load_floating_spec


LEG_JOINTS = ("LTz", "LTx", "LTy", "LSy", "LFy", "LFx", "RTz", "RTx", "RTy", "RSy", "RFy", "RFx")
ARM_JOINTS = ("LAy", "LAx", "LFAy", "RAy", "RAx", "RFAy")


@dataclass(frozen=True)
class JointDynamics:
    """Output-shaft parameters. None preserves the value from MJCF."""

    armature: float | None = None  # kg·m^2
    damping: float | None = None  # N·m·s/rad
    frictionloss: float | None = None  # N·m

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None and (not isfinite(value) or value < 0):
                raise ValueError(f"{field.name} must be finite and non-negative")


@dataclass(frozen=True)
class SimulationModelParams:
    """Scene settings for the two motor families of Melman."""

    timestep: float = 0.001
    gravity: float = 9.81
    ground_friction: float = 1.0
    # Simulation preset combined_005 (seed 42). Use JointDynamics() for raw MJCF values.
    legs: JointDynamics = JointDynamics(armature=0.00225, damping=0.159, frictionloss=0.0174)
    arms: JointDynamics = JointDynamics(armature=0.000124, damping=0.00513, frictionloss=0.00544)

    def __post_init__(self) -> None:
        for name in ("timestep", "gravity", "ground_friction"):
            value = getattr(self, name)
            if value is None or not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.timestep == 0:
            raise ValueError("timestep must be positive")
        if not isinstance(self.legs, JointDynamics) or not isinstance(self.arms, JointDynamics):
            raise TypeError("Expected JointDynamics for legs and arms")


class SimulationModel:
    """Build a floating Melman scene with one direct torque input per hinge."""

    def __init__(self, model_path: Path, params: SimulationModelParams = SimulationModelParams()) -> None:
        self.params = params
        self.model = self._build_model(model_path)
        self.joint_names = tuple(self.model.joint(int(j)).name for j in self.model.actuator_trnid[:, 0])
        self.velocity_limits = self._load_velocity_limits(model_path.with_name("melman.urdf"))


    def _load_velocity_limits(self, urdf_path: Path) -> np.ndarray:
        """Read joint-side speeds in rad/s in actuator order, ignoring unactuated joints."""
        limits = {}
        for joint in ElementTree.parse(urdf_path).findall("joint"):
            name = joint.get("name")
            limit = joint.find("limit")
            if name not in self.joint_names or limit is None or limit.get("velocity") is None:
                continue
            if name in limits:
                raise ValueError(f"Duplicate velocity limit for joint {name}")
            velocity = float(limit.get("velocity"))
            if not isfinite(velocity) or velocity <= 0:
                raise ValueError(f"Invalid velocity limit for joint {name}")
            limits[name] = velocity

        missing = set(self.joint_names) - limits.keys()
        if missing:
            raise ValueError(f"Missing velocity limits for joints: {sorted(missing)}")
        return np.array([limits[name] for name in self.joint_names])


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
            if joint.name in LEG_JOINTS:
                dynamics = self.params.legs
            elif joint.name in ARM_JOINTS:
                dynamics = self.params.arms
            else:
                raise ValueError(f"Unknown joint: {joint.name}")

            if dynamics.damping is not None:
                joint.damping[0] = dynamics.damping
            if dynamics.armature is not None:
                joint.armature = dynamics.armature
            if dynamics.frictionloss is not None:
                joint.frictionloss = dynamics.frictionloss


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

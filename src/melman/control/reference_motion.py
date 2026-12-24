from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, RotationSpline


class ReferenceMotion:
    """Continuous reference joint positions and velocities from a saved trajectory."""

    def __init__(self, path: Path, joint_names: tuple[str, ...]) -> None:
        with np.load(path, allow_pickle=False) as data:
            self.timestamps = np.asarray(data["timestamps_ms"], dtype=float) / 1000.0
            self.q_ref = np.asarray(data["q_ref"], dtype=float)
            self.joint_names = tuple(data["joint_names"].tolist())
            valid = data["valid"]
            self.base_position = np.asarray(data["base_position"], dtype=float) if "base_position" in data else None
            self.base_quat = np.asarray(data["base_quat"], dtype=float) if "base_quat" in data else None

        if self.joint_names != joint_names:
            raise ValueError("Reference joint order does not match the simulation model")

        if self.timestamps.ndim != 1 or len(self.timestamps) < 2:
            raise ValueError("Expected at least two reference timestamps")

        if not np.isfinite(self.timestamps).all() or np.any(np.diff(self.timestamps) <= 0):
            raise ValueError("Reference timestamps must be finite and strictly increasing")

        if self.q_ref.shape != (len(self.timestamps), len(joint_names)):
            raise ValueError("Invalid reference joint positions shape")

        if not np.isfinite(self.q_ref).all():
            raise ValueError("Reference joint positions must be finite")

        if valid.shape != self.timestamps.shape or valid.dtype != np.bool_:
            raise ValueError("Invalid reference frame mask")

        if not valid.all():
            raise ValueError("Reference motion contains invalid frames")

        self.timestamps -= self.timestamps[0]
        self.duration = float(self.timestamps[-1])

        self.interpolator = PchipInterpolator(self.timestamps, self.q_ref, axis=0, extrapolate=False)
        self.velocity_interpolator = self.interpolator.derivative()

        if (self.base_position is None) != (self.base_quat is None):
            raise ValueError("Expected both base_position and base_quat")
        if self.base_position is not None:
            if self.base_position.shape != (len(self.timestamps), 3) or not np.isfinite(self.base_position).all():
                raise ValueError("Invalid base positions")
            if self.base_quat.shape != (len(self.timestamps), 4) or not np.isfinite(self.base_quat).all():
                raise ValueError("Invalid base quaternions")
            norms = np.linalg.norm(self.base_quat, axis=1)
            if np.any(norms < 1e-8) or not np.isfinite(norms).all():
                raise ValueError("Invalid base quaternion norm")
            self.base_quat /= norms[:, None]
            # Keep equivalent q and -q on the same continuous branch.
            flips = np.sum(self.base_quat[1:] * self.base_quat[:-1], axis=1) < 0
            self.base_quat[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]
            self.position_interpolator = PchipInterpolator(self.timestamps, self.base_position, axis=0, extrapolate=False)
            self.linear_velocity_interpolator = self.position_interpolator.derivative()
            rotations = Rotation.from_quat(self.base_quat, scalar_first=True)
            self.rotation_interpolator = RotationSpline(self.timestamps, rotations)


    def sample_base(self, time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return world XYZ, wxyz, world linear velocity and local angular velocity in source time."""
        if self.base_position is None:
            raise ValueError("Reference motion does not contain base data")
        if not np.isfinite(time):
            raise ValueError("Reference time must be finite")
        if time < 0.0 or time > self.duration:
            index = 0 if time < 0.0 else -1
            return self.base_position[index].copy(), self.base_quat[index].copy(), np.zeros(3), np.zeros(3)

        position = self.position_interpolator(time)
        quaternion = self.rotation_interpolator(time).as_quat(scalar_first=True)
        return position, quaternion, self.linear_velocity_interpolator(time), self.rotation_interpolator(time, 1)


    def compute_peak_velocities(self) -> np.ndarray:
        """Maximum absolute speed per joint over the original continuous PCHIP path."""
        # On each interval velocity is a*u² + b*u + c in local time u.
        # Check both endpoints and the vertex, including linear/constant cases.
        a, b, c = self.velocity_interpolator.c
        dt = np.diff(self.timestamps)[:, None]
        vertex = np.divide(-b, 2 * a, out=np.zeros_like(b), where=a != 0)
        vertex = np.clip(vertex, 0.0, dt)
        end = (a * dt + b) * dt + c
        interior = (a * vertex + b) * vertex + c
        return np.maximum.reduce([np.abs(c), np.abs(end), np.abs(interior)]).max(axis=0)


    def compute_playback_rate(self, velocity_limits: np.ndarray, active_mask: np.ndarray, velocity_scale: float = 0.8) -> float:
        """Fastest uniform rate up to 1x respecting the selected joints' speed budgets."""
        limits = np.asarray(velocity_limits, dtype=float)
        mask = np.asarray(active_mask)
        if limits.shape != (len(self.joint_names),) or not np.isfinite(limits).all() or np.any(limits <= 0):
            raise ValueError("Expected one positive finite velocity limit per joint")
        if mask.shape != limits.shape or mask.dtype != np.bool_ or not mask.any():
            raise ValueError("Expected a boolean mask with at least one active joint")
        if not 0 < velocity_scale <= 1:
            raise ValueError("velocity_scale must be in (0, 1]")
        max_ratio = np.max(self.compute_peak_velocities()[mask] / limits[mask])
        return 1.0 if max_ratio <= velocity_scale else float(velocity_scale / max_ratio)


    def sample(self, time: float) -> tuple[np.ndarray, np.ndarray]:
        """Return positions in rad and velocities in rad/s. Hold the nearest pose outside the clip."""
        if not np.isfinite(time):
            raise ValueError("Reference time must be finite")

        if time < 0.0:
            return self.q_ref[0].copy(), np.zeros_like(self.q_ref[0])

        if time > self.duration:
            return self.q_ref[-1].copy(), np.zeros_like(self.q_ref[-1])

        q_ref = self.interpolator(time)
        dq_ref = self.velocity_interpolator(time)

        return q_ref, dq_ref

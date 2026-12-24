"""Self-clearance between the same collision shapes used in free-base playback."""

from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator

from melman.robot.floating_base import load_floating_model


DEFAULT_COLLISION_MARGIN = 0.004
DEFAULT_COLLISION_SCALE = 30000.0
LOCAL_COLLISION_SCALE = 100.0


class CollisionCost:
    """Squared clearance deficits in metres, once per geometry pair."""

    def __init__(self, path: Path, margin: float = DEFAULT_COLLISION_MARGIN):
        if not np.isfinite(margin) or margin < 0:
            raise ValueError("collision_margin must be finite and non-negative")
        # A fixed base is welded to the world, which changes parent-child filtering.
        # Use a private, floorless copy so proximity queries never affect simulation.
        self.model = load_floating_model(path)
        self.data = mujoco.MjData(self.model)
        self.margin = margin
        self.model.geom_margin[:] = margin / 2
        self.jac_a = np.empty((3, self.model.nv))
        self.jac_b = np.empty_like(self.jac_a)
        self._q = None


    def evaluate(self, q: np.ndarray) -> tuple[float, np.ndarray]:
        """Return the cost and its derivative with respect to the hinge angles."""
        m, d = self.model, self.data
        if q.shape != (m.nq - 7,) or not np.isfinite(q).all():
            raise ValueError("Expected finite joint angles in fixed-base model order")
        if self._q is not None and np.array_equal(self._q, q):
            return self._value, self._gradient.copy()
        d.qpos[7:] = q
        mujoco.mj_fwdKinematics(m, d)
        mujoco.mj_collision(m, d)
        value = 0.0
        gradient = np.zeros_like(q, dtype=float)
        # Use the collision detector for pair filtering, then query one signed
        # distance per pair, independently of the size of the contact manifold.
        pairs = {}
        for contact in d.contact:
            pairs[tuple(contact.geom)] = contact
        segment = np.empty(6)
        for (a, b), contact in pairs.items():
            distance = mujoco.mj_geomDistance(m, d, a, b, max(self.margin, 1e-6), segment)
            if distance >= self.margin:
                continue
            deficit = self.margin - distance
            value += deficit**2
            # Signed division preserves the separation direction inside a shape.
            normal = (segment[3:] - segment[:3]) / distance if abs(distance) > 1e-10 else contact.frame[:3]
            mujoco.mj_jac(m, d, self.jac_a, None, segment[:3], m.geom_bodyid[a])
            mujoco.mj_jac(m, d, self.jac_b, None, segment[3:], m.geom_bodyid[b])
            gradient -= 2 * deficit * (normal @ (self.jac_b[:, 6:] - self.jac_a[:, 6:]))

        self._q = q.copy()
        self._value = value
        self._gradient = gradient.copy()
        return value, gradient


def check_collisions(path: Path, trajectory: dict, step_ms: float = 1.0) -> dict:
    """Check all valid knots and densely sampled PCHIP segments without proximity margins."""
    if not np.isfinite(step_ms) or step_ms <= 0:
        raise ValueError("step_ms must be positive and finite")
    model = load_floating_model(path)
    data = mujoco.MjData(model)
    names = [model.joint(int(j)).name for j in np.argsort(model.jnt_qposadr)[1:]]
    if not np.array_equal(trajectory["joint_names"], names):
        raise ValueError("Unexpected joint order for collision validation")
    times = np.asarray(trajectory["timestamps_ms"], dtype=float)
    valid = np.asarray(trajectory["valid"])
    angles = np.asarray(trajectory["q_ref"])
    if times.ndim != 1 or valid.shape != times.shape or valid.dtype != np.bool_ or not valid.any():
        raise ValueError("Expected a time vector and at least one valid frame")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or angles.shape != (len(times), len(names)) or not np.isfinite(angles[valid]).all():
        raise ValueError("Expected increasing timestamps and finite angles on valid frames")
    samples = hits = frames = 0
    depth = 0.0
    worst_pair = ""
    worst_time = np.nan
    indices = np.flatnonzero(valid)
    for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
        t = times[run]
        q = angles[run]
        if len(run) > 1:
            grid = np.arange(t[0] + step_ms, t[-1], step_ms)
            grid = np.setdiff1d(grid[grid < t[-1]], t)
            q = np.vstack((q, PchipInterpolator(t, q, axis=0)(grid)))
            t = np.concatenate((t, grid))
        samples += len(q)
        for i, pose in enumerate(q):
            data.qpos[7:] = pose
            mujoco.mj_fwdKinematics(model, data)
            mujoco.mj_collision(model, data)
            if not data.ncon:
                continue
            contact = min(data.contact, key=lambda c: c.dist)
            if contact.dist < 0:
                hits += 1
                frames += int(i < len(run))
                if -contact.dist > depth:
                    depth = -contact.dist
                    worst_time = t[i]
                    worst_pair = " / ".join(model.body(model.geom_bodyid[g]).name for g in contact.geom)
    return dict(collision_frames=frames, collision_samples=hits, collision_samples_checked=samples,
                collision_step_ms=step_ms, max_self_penetration_mm=depth * 1000,
                worst_collision_time_ms=worst_time, worst_collision_pair=worst_pair)

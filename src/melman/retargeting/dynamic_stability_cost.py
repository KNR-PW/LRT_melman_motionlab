"""Centroidal balance on a frozen contact schedule, with world-space pelvis XYZ."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from melman.pose.skeleton.melman_mapping import get_foot_contact_points, map_robotq_to_skeleton
from melman.stability.dynamic_stability import DEFAULT_MIN_FORCE_RATIO, DEFAULT_WINDOW_LENGTH
from melman.stability.static_stability import DEFAULT_TOLERANCE, compute_support_polygon


@dataclass(frozen=True)
class DynamicParams:
    dynamic_scale: float = 1.0
    load_scale: float = 1.0
    flight_scale: float = 0.1
    pelvis_acceleration_scale: float = 0.01
    window_length: int = DEFAULT_WINDOW_LENGTH

    def __post_init__(self):
        if not isinstance(self.window_length, int) or self.window_length < 3 or self.window_length % 2 == 0:
            raise ValueError("Expected an odd derivative window of at least 3 samples")
        for scale in (self.dynamic_scale, self.load_scale, self.flight_scale, self.pelvis_acceleration_scale):
            if not np.isfinite(scale) or scale < 0:
                raise ValueError("Dynamic cost scales must be finite and non-negative")


class DynamicStabilityCost:
    """One set of frozen phases and edge indices per L-BFGS-B solve."""

    def __init__(self, objective, data: dict, params: DynamicParams):
        self.params = params
        self.cost = objective.cost
        kin = self.cost.kin
        model = kin.model
        n = len(objective.valid)
        if model.nq != model.njnt or len(np.unique(model.jnt_bodyid)) != model.njnt:
            raise ValueError("Expected fixed-base Melman with one hinge per moving body")
        self.mass = model.body_mass.copy()
        self.gravity = -model.opt.gravity[2]
        if self.gravity <= 0 or np.any(model.opt.gravity[:2]) or self.mass.sum() <= 0:
            raise ValueError("Expected positive mass and gravity along negative Z")
        self.weight = self.mass.sum() * self.gravity
        self.height = self.cost.robot_reference_height
        self.feet = [model.body(name).id for name in ("Left_Foot", "Right_Foot")]
        self.joints = model.jnt_bodyid
        # A[b,j] tells which hinges move link b. Melman has one hinge per moving body.
        self.A = np.zeros((model.nbody, model.njnt))
        self.A[self.joints, np.arange(model.njnt)] = 1
        for b in range(1, model.nbody):
            self.A[b] += self.A[model.body_parentid[b]]

        self.rotation = np.array([f["rotation"] if f is not None else np.eye(3) for f in objective.frames])
        self.offset = np.zeros((n, 3))
        self.valid = objective.valid
        self.initial = np.column_stack((data["q_ref"], data["base_position"])).astype(float)
        corners = np.zeros((n, 8, 3))
        for i in np.flatnonzero(objective.valid):
            pose = map_robotq_to_skeleton(data["q_ref"][i], kin)
            # Both hip origins are fixed on the trunk for Melman.
            self.offset[i] = self.rotation[i] @ pose.PELVIS
            self.initial[i, -3:] += self.offset[i]
            corners[i] = get_foot_contact_points(kin).reshape(8, 3) @ self.rotation[i].T + data["base_position"][i]

        # Central differences, then local quadratic slopes as in dynamic_stability.py.
        D, B, D2 = (lil_matrix((n, n)) for _ in range(3))
        self.omega = np.zeros((n, 3))
        for i in objective.centers:
            a, b = objective.dt[i - 1:i + 1]
            coeff = np.array([-b/a, b/a - a/b, a/b]) / (a + b)
            D[i, i - 1:i + 2] = coeff
            D2[i, i - 1:i + 2] = 2 * np.array([1/a, -1/a - 1/b, 1/b]) / (a + b)
            relative = self.rotation[[i - 1, i + 1]] @ self.rotation[i].T
            self.omega[i] = coeff[[0, 2]] @ Rotation.from_matrix(relative).as_rotvec()

        airborne = corners[:, :, 2].min(axis=1) > DEFAULT_TOLERANCE
        self.flight = np.zeros(n, bool)
        self.support = np.zeros((n, 8), bool)
        contact = data["foot_contact"] & objective.valid[:, None]
        self.planted = contact[:-1] & contact[1:]
        self.loaded = np.zeros(n, bool)
        edges = []
        radius = params.window_length // 2
        for i in range(radius + 1, n - radius - 1):
            span = slice(i - radius - 1, i + radius + 2)
            if not objective.valid[span].all() or airborne[span].any() != airborne[span].all():
                continue
            window = slice(i - radius, i + radius + 1)
            t = objective.timestamps[window] - objective.timestamps[i]
            B[i, window] = np.linalg.pinv(np.column_stack((np.ones_like(t), t, t*t)))[1]
            if airborne[i]:
                self.flight[i] = not data["foot_contact"][i].any()
                continue
            if not contact[i].any() or corners[i, :, 2].min() < -DEFAULT_TOLERANCE:
                continue
            # Match the viewer's measured polygon. Keep the ExMR mask for preservation and anchors.
            self.support[i] = np.abs(corners[i, :, 2]) <= DEFAULT_TOLERANCE
            indices = np.flatnonzero(self.support[i])
            self.loaded[i] = bool(len(indices))
            hull = compute_support_polygon(corners[i, indices, :2])
            if hull is not None:
                ids = indices[hull.vertices]
                edges.extend((i, j, k) for j, k in zip(ids, np.roll(ids, -1)))
        self.edges = np.asarray(edges, dtype=int).reshape(-1, 3).T
        self.D, self.B, self.D2 = D.tocsr(), B.tocsr(), D2.tocsr()
        self.position = np.zeros((n, model.nbody, 3))
        self.inertia = np.zeros((n, model.nbody, 3, 3))
        self.axis = np.zeros((n, model.njnt, 3))
        self.anchor = np.zeros_like(self.axis)
        self.corners = np.zeros_like(corners)


    def capture(self, i: int) -> None:
        """Reuse the fixed-base FK pass. Store vectors relative to the base, in world axes."""
        kin = self.cost.kin
        d, R = kin.data, self.rotation[i]
        self.position[i] = d.xipos @ R.T
        basis = R @ d.ximat.reshape(-1, 3, 3)
        self.inertia[i] = (basis * kin.model.body_inertia[:, None, :]) @ basis.transpose(0, 2, 1)
        self.axis[i] = d.xaxis @ R.T
        self.anchor[i] = d.xanchor @ R.T
        self.corners[i] = get_foot_contact_points(kin).reshape(8, 3) @ R.T


    def evaluate(self, X: np.ndarray, gradient: np.ndarray | None = None) -> np.ndarray:
        """Accumulate the analytic gradient through link motion and both time operators."""
        p = self.params
        H, W = self.height, self.weight
        m = self.mass[None, :, None]
        total = self.mass.sum()
        base = X[:, -3:] - self.offset
        base[~self.valid] = 0.0
        r = self.position
        center = (m * r).sum(axis=1) / total
        com = base + center
        # A hinge contributes the twist (axis, anchor x axis) times its speed.
        speed = self.D @ X[:, :-3]
        spin = self.axis * speed[:, :, None]
        omega = self.omega[:, None] + self.A @ spin
        velocity = (self.D @ base)[:, None] + self.A @ np.cross(self.anchor, spin) + np.cross(omega, r)
        vc = (m * velocity).sum(axis=1) / total
        inertia_spin = (self.inertia @ omega[..., None])[..., 0]
        rel = r - center[:, None]
        momentum = (inertia_spin + m * np.cross(rel, velocity)).sum(axis=1)
        force = total * (self.B @ vc - self.cost.kin.model.opt.gravity)
        rate = self.B @ momentum
        raw_acc = self.D2 @ X[:, -3:]
        values = p.pelvis_acceleration_scale * np.sum(raw_acc**2, axis=1) / self.gravity**2
        if not self.cost.sliding_scale:
            # With no anchors, translation still needs a reference to prevent free drift.
            drift = np.where(self.valid[:, None], X[:, -3:-1] - self.initial[:, -3:-1], 0)
            values += self.cost.root_xy_scale * np.sum(drift**2, axis=1) / H**2
            if gradient is not None:
                gradient[:, -3:-1] += 2 * self.cost.root_xy_scale * drift / H**2

        # Moving the pelvis can otherwise trade ZMP for slip or lift a supporting corner.
        feet = self.corners.reshape(len(X), 2, 4, 3).mean(axis=2)[:, :, :2] + base[:, None, :2]
        slip = np.where(self.planted[..., None], np.diff(feet, axis=0), 0.0)
        slip_scale = self.cost.sliding_scale * 10 / H**2
        values[1:] += slip_scale * np.sum(slip**2, axis=(1, 2))
        lift = np.where(self.support, np.maximum(self.corners[:, :, 2] + base[:, 2:] - 0.8 * DEFAULT_TOLERANCE, 0), 0.0)
        keep_scale = self.cost.preservation_scale / H**2
        values += keep_scale * np.sum(lift**2, axis=1)

        # On confirmed flight samples F and dL/dt should both vanish.
        flight = p.flight_scale * self.flight
        values += flight * (np.sum(force**2, axis=1) + np.sum(rate**2, axis=1) / H**2) / W**2
        low = self.loaded * np.minimum(force[:, 2] / W - DEFAULT_MIN_FORCE_RATIO, 0)
        values += p.load_scale * low**2

        # Each CCW edge has an outward normal. Use moments instead of dividing by Fz.
        i, j, k = self.edges
        a = self.corners[i, j, :2]
        edge = self.corners[i, k, :2] - a
        length = np.sqrt(np.sum(edge**2, axis=1) + 1e-16)
        normal = edge[:, ::-1] * [1, -1] / length[:, None]
        f = force[i]
        lever = center[i, :2] - a
        moment = lever * f[:, 2:] - com[i, 2:] * f[:, :2] + rate[i, 1::-1] * [-1, 1]
        violation = np.maximum(0, (normal * moment).sum(axis=1) + self.cost.stability_margin * f[:, 2])
        np.add.at(values, i, p.dynamic_scale * (violation / (W * H))**2)
        if gradient is None:
            return values

        gf = 2 * flight[:, None] * force / W**2
        gl = 2 * flight[:, None] * rate / (W * H)**2
        gf[:, 2] += 2 * p.load_scale * low / W
        gc = np.zeros_like(com)
        feet_grad = np.zeros_like(self.corners)
        scale = 2 * p.dynamic_scale * violation / (W * H)**2
        feet_grad[:, :, 2] = 2 * keep_scale * lift
        slip_grad = np.repeat(0.5 * slip_scale * slip, 4, axis=1)
        feet_grad[1:, :, :2] += slip_grad
        feet_grad[:-1, :, :2] -= slip_grad
        gradient[:, -3:] += feet_grad.sum(axis=1)
        gm = scale[:, None] * normal
        np.add.at(gf[:, :2], i, -gm * com[i, 2:])
        np.add.at(gf[:, 2], i, (gm * lever).sum(axis=1) + scale * self.cost.stability_margin)
        np.add.at(gl[:, :2], i, gm[:, ::-1] * [1, -1])
        np.add.at(gc[:, :2], i, gm * f[:, 2:])
        np.add.at(gc[:, 2], i, -(gm * f[:, :2]).sum(axis=1))
        # Differentiate both the anchor and the unit normal of each moving edge.
        gn = scale[:, None] * moment
        ge = (gn - normal * (normal * gn).sum(axis=1, keepdims=True))[:, ::-1] * [-1, 1] / length[:, None]
        np.add.at(feet_grad[:, :, :2], (i, j), -ge - gm * f[:, 2:])
        np.add.at(feet_grad[:, :, :2], (i, k), ge)

        # Transposes distribute each slope derivative back to every contributing frame.
        gv = total * (self.B.T @ gf)
        gL = (self.B.T @ gl)[:, None]
        gradient[:, -3:] += self.D.T @ gv + 2 * p.pelvis_acceleration_scale / self.gravity**2 * (self.D2.T @ raw_acc)
        gradient[:, -1] += gc[:, 2]  # horizontal translations cancel in lever

        # Reverse the sum of spin and orbital momenta for all rigid links.
        dv = m * (gv[:, None] / total + np.cross(gL, rel))
        dr = m * (gc[:, None] / total + np.cross(velocity - vc[:, None], gL)) + np.cross(dv, omega)
        dw = (self.inertia @ gL[..., None])[..., 0]
        torque = np.cross(inertia_spin, gL) + np.cross(dw, omega)
        spin_grad = self.A.T @ (dw + np.cross(r, dv)) + np.cross(self.A.T @ dv, self.anchor)
        gradient[:, :-3] += self.D.T @ (self.axis * spin_grad).sum(axis=2)

        # Project the accumulated force and moment of each subtree onto its hinge.
        torque += np.cross(r, dr)
        anchor_grad = np.cross(spin, self.A.T @ dv)
        torque[:, self.joints] += np.cross(spin, spin_grad) + np.cross(self.anchor, anchor_grad)
        dr[:, self.joints] += anchor_grad
        torque[:, self.feet] += np.cross(self.corners, feet_grad).reshape(len(X), 2, 4, 3).sum(axis=2)
        dr[:, self.feet] += feet_grad.reshape(len(X), 2, 4, 3).sum(axis=2)
        joint_torque = self.A.T @ torque - np.cross(self.anchor, self.A.T @ dr)
        gradient[:, :-3] += (self.axis * joint_torque).sum(axis=2)
        return values

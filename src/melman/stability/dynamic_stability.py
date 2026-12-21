"""Centroidal dynamics required by a saved trajectory on a horizontal floor at z=0."""

import mujoco
import numpy as np

from melman.stability.static_stability import compute_stability_margin, compute_support_polygon


DEFAULT_WINDOW_LENGTH = 5
DEFAULT_MIN_FORCE_RATIO = 0.05


def _time_seconds(timestamps_ms: np.ndarray, n: int) -> np.ndarray:
    time = np.asarray(timestamps_ms, dtype=float) / 1000.0
    if not n or time.shape != (n,) or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("Expected finite, strictly increasing timestamps_ms, one per pose")
    return time


def _validate_model(model: mujoco.MjModel) -> float:
    gravity = model.opt.gravity
    if not np.isfinite(gravity).all() or gravity[2] >= 0 or np.any(gravity[:2] != 0):
        raise ValueError("Expected gravity along negative world Z")
    root = model.body("base_link").id
    mass = float(model.body_subtreemass[root])
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("Invalid Melman mass")
    # Fixed reference frames such as base_link may have zero mass and inertia.
    for i in range(root, model.nbody):
        if model.body_rootid[i] != root:
            continue
        m, inertia = model.body_mass[i], model.body_inertia[i]
        if not np.isfinite(m) or m < 0 or not np.isfinite(inertia).all() or not np.isfinite(model.body_ipos[i]).all():
            raise ValueError(f"Invalid mass or inertia for {model.body(i).name}")
        if m == 0 and not inertia.any():
            continue
        if m == 0 or (inertia <= 0).any() or 2 * inertia.max() > inertia.sum() + 1e-12:
            raise ValueError(f"Invalid principal moments of inertia for {model.body(i).name}")
    return mass


def compute_generalized_velocities(model: mujoco.MjModel, qpos: np.ndarray, timestamps_ms: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Central differences in the tangent space at pose i, including the free base."""
    n = len(qpos)
    time = _time_seconds(timestamps_ms, n)
    if qpos.shape != (n, model.nq) or valid.shape != (n,) or valid.dtype != np.bool_:
        raise ValueError("Expected qpos (N, nq) and boolean valid (N,)")
    positions = np.array(qpos, dtype=float, copy=True)
    norms = np.linalg.norm(positions[:, 3:7], axis=1)
    usable = valid & np.isfinite(positions).all(axis=1) & np.isfinite(norms) & (norms >= 1e-8)
    positions[usable, 3:7] /= norms[usable, None]
    qvel = np.full((n, model.nv), np.nan)
    previous = np.empty(model.nv)
    following = np.empty(model.nv)
    for i in np.flatnonzero(usable[:-2] & usable[1:-1] & usable[2:]) + 1:
        before = time[i] - time[i - 1]
        after = time[i + 1] - time[i]
        mujoco.mj_differentiatePos(model, previous, before, positions[i], positions[i - 1])
        mujoco.mj_differentiatePos(model, following, after, positions[i], positions[i + 1])
        qvel[i] = (before * following - after * previous) / (before + after)
    return qvel


def compute_centroidal_momentum(model: mujoco.MjModel, qpos: np.ndarray, qvel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World CoM velocity (m/s) and angular momentum about the CoM (kg m²/s)."""
    n = len(qpos)
    if qpos.shape != (n, model.nq) or qvel.shape != (n, model.nv):
        raise ValueError("Expected aligned qpos and qvel arrays")
    data = mujoco.MjData(model)
    root = model.body("base_link").id
    velocity = np.full((n, 3), np.nan)
    momentum = np.full((n, 3), np.nan)
    usable = np.isfinite(qvel).all(axis=1) & np.isfinite(qpos).all(axis=1)
    for i in np.flatnonzero(usable):
        data.qpos[:] = qpos[i]
        if np.linalg.norm(data.qpos[3:7]) < 1e-8:
            continue
        mujoco.mj_normalizeQuat(model, data.qpos)
        data.qvel[:] = qvel[i]
        mujoco.mj_forward(model, data)
        mujoco.mj_subtreeVel(model, data)
        velocity[i] = data.subtree_linvel[root]
        momentum[i] = data.subtree_angmom[root]
    return velocity, momentum


def compute_derivative(values: np.ndarray, timestamps_ms: np.ndarray, window_length: int = DEFAULT_WINDOW_LENGTH) -> np.ndarray:
    """Local quadratic slope at each central timestamp. Never interpolate over missing data."""
    time = _time_seconds(timestamps_ms, len(values))
    if isinstance(window_length, (bool, np.bool_)) or not isinstance(window_length, (int, np.integer)) or window_length < 3 or window_length % 2 == 0:
        raise ValueError("Window length must be odd and at least 3")
    radius = window_length // 2
    derivative = np.full(values.shape, np.nan)
    for i in range(radius, len(time) - radius):
        window = slice(i - radius, i + radius + 1)
        if np.isfinite(values[window]).all():
            dt = time[window] - time[i]
            derivative[i] = np.polynomial.polynomial.polyfit(dt, values[window], 2)[1]
    return derivative


def compute_ground_reaction_force(model: mujoco.MjModel, com_acceleration: np.ndarray) -> np.ndarray:
    """Required net ground force in newtons, assuming no other external loads."""
    if com_acceleration.ndim != 2 or com_acceleration.shape[1] != 3:
        raise ValueError("Expected acceleration (N, 3)")
    mass = model.body_subtreemass[model.body("base_link").id]
    return mass * (com_acceleration - model.opt.gravity)


def compute_zmp(com: np.ndarray, ground_force: np.ndarray, angular_momentum_rate: np.ndarray, min_force: float) -> np.ndarray:
    """Required point on world Z=0, undefined at low or negative vertical force."""
    if com.shape != (len(com), 3) or ground_force.shape != com.shape or angular_momentum_rate.shape != com.shape:
        raise ValueError("Expected aligned (N, 3) centroidal quantities")
    if not np.isfinite(min_force) or min_force < 0:
        raise ValueError("Expected a finite non-negative minimum force")
    zmp = np.full((len(com), 2), np.nan)
    valid = np.isfinite(com).all(axis=1) & np.isfinite(ground_force).all(axis=1)
    valid &= np.isfinite(angular_momentum_rate).all(axis=1) & (ground_force[:, 2] > min_force)
    c, force, rate = com[valid], ground_force[valid], angular_momentum_rate[valid]
    zmp[valid, 0] = c[:, 0] - (c[:, 2] * force[:, 0] + rate[:, 1]) / force[:, 2]
    zmp[valid, 1] = c[:, 1] - (c[:, 2] * force[:, 1] - rate[:, 0]) / force[:, 2]
    return zmp


def compute_dynamic_stability_margin(zmp: np.ndarray, support_polygon: np.ndarray, polygon_size: np.ndarray, assessable: np.ndarray) -> np.ndarray:
    n = len(zmp)
    if zmp.shape != (n, 2) or support_polygon.ndim != 3 or support_polygon.shape[::2] != (n, 2):
        raise ValueError("Expected ZMP (N, 2) and support polygons (N, vertices, 2)")
    if polygon_size.shape != (n,) or assessable.shape != (n,) or assessable.dtype != np.bool_:
        raise ValueError("Expected one polygon size and boolean assessability flag per frame")
    if not np.issubdtype(polygon_size.dtype, np.integer) or np.any((polygon_size < 0) | (polygon_size > support_polygon.shape[1])):
        raise ValueError("Invalid polygon sizes")
    margins = np.full(len(zmp), np.nan)
    for i in np.flatnonzero(assessable & np.isfinite(zmp).all(axis=1)):
        hull = compute_support_polygon(support_polygon[i, :polygon_size[i]])
        margins[i] = compute_stability_margin(np.array([*zmp[i], 0.0]), hull)
    return margins


def analyze_dynamic_stability(model: mujoco.MjModel, trajectory: dict, static_results: dict, window_length: int = DEFAULT_WINDOW_LENGTH, min_force_ratio: float = DEFAULT_MIN_FORCE_RATIO) -> dict:
    """Evaluate the same frames and polygons as the static replay, without stepping time."""
    mass = _validate_model(model)
    if not np.isfinite(min_force_ratio) or min_force_ratio < 0:
        raise ValueError("Expected a finite non-negative minimum force ratio")
    gravity = -model.opt.gravity[2]
    min_force = min_force_ratio * mass * gravity
    timestamps = trajectory["timestamps_ms"]
    if not np.array_equal(timestamps, static_results["timestamps_ms"]):
        raise ValueError("Static results and trajectory timestamps disagree")
    status = static_results["status"]
    valid = trajectory["valid"] & (status != "INVALID")
    qpos = np.column_stack((trajectory["base_position"], trajectory["base_quat"], trajectory["q_ref"]))
    qvel = compute_generalized_velocities(model, qpos, timestamps, valid)
    velocity, momentum = compute_centroidal_momentum(model, qpos, qvel)
    slopes = compute_derivative(np.column_stack((velocity, momentum)), timestamps, window_length)
    acceleration, rate = slopes[:, :3], slopes[:, 3:]
    force = compute_ground_reaction_force(model, acceleration)
    com = static_results["com"]
    zmp = compute_zmp(com, force, rate, min_force)

    # A slope uses window_length velocities, each needing two adjacent poses.
    # Flag windows straddling a geometric lift-off or landing rather than mixing phases.
    airborne = valid & (static_results["contact_points"][..., 2].min(axis=(1, 2)) > static_results["tolerance"])
    span = window_length + 2
    transition = np.zeros(len(status), dtype=bool)
    if len(status) >= span:
        windows = np.lib.stride_tricks.sliding_window_view(airborne, span)
        radius = span // 2
        transition[radius:-radius] = windows.any(axis=1) & ~windows.all(axis=1)
    zmp[airborne | (status == "FLIGHT")] = np.nan

    # In free flight, gravity alone accelerates the CoM and produces no moment about it.
    # Only assess windows entirely in flight, far enough from impact and push-off.
    flight = (status == "FLIGHT") & ~transition & np.isfinite(slopes).all(axis=1)
    flight_force_error = np.full(len(status), np.nan)
    flight_moment_error = np.full(len(status), np.nan)
    flight_force_error[flight] = np.linalg.norm(force[flight], axis=1)
    flight_moment_error[flight] = np.linalg.norm(rate[flight], axis=1)
    supported = static_results["assessable"]
    measurable = supported & ~transition
    margin = compute_dynamic_stability_margin(zmp, static_results["support_polygon"], static_results["polygon_size"], measurable)
    dynamic_status = status.astype("U24")
    dynamic_status[supported] = "INVALID"
    known = supported & np.isfinite(force).all(axis=1)
    dynamic_status[known & transition] = "TRANSITION"
    dynamic_status[known & ~transition & (force[:, 2] <= min_force)] = "INVALID_FORCE"
    dynamic_status[margin >= 0] = "INSIDE"
    dynamic_status[margin < 0] = "OUTSIDE"

    # Constant-height, zero angular-momentum-rate approximation for comparison only.
    lipm = com[:, :2] - com[:, 2:3] * acceleration[:, :2] / gravity
    lipm[~np.isfinite(zmp).all(axis=1)] = np.nan
    return {
        "qvel": qvel, "com_velocity": velocity, "com_acceleration": acceleration,
        "angular_momentum": momentum, "angular_momentum_rate": rate, "required_ground_force": force,
        "zmp": zmp, "zmp_lipm": lipm, "dynamic_margin": margin, "dynamic_status": dynamic_status,
        "dynamic_assessable": np.isfinite(margin), "transition_window": transition, "airborne": airborne,
        "flight_assessable": flight, "flight_force_error": flight_force_error, "flight_moment_error": flight_moment_error,
        "window_length": np.asarray(window_length), "robot_mass": np.asarray(mass), "min_force": np.asarray(min_force),
    }

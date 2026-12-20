"""Static balance diagnostics on a horizontal floor at world Z=0, in metres."""

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from melman.pose.skeleton.melman_mapping import compute_foot_contact_points


DEFAULT_TOLERANCE = 0.005


def compute_center_of_mass(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Return world CoM of Melman alone after mj_forward or mj_comPos."""
    return data.subtree_com[model.body("base_link").id].copy()


def compute_support_mask(contact_points: np.ndarray, tolerance: float = DEFAULT_TOLERANCE) -> np.ndarray:
    """Only world heights select support corners, independently of the source motion."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and non-negative")
    if contact_points.shape != (2, 4, 3) or not np.isfinite(contact_points).all():
        raise ValueError("Expected finite contact_points of shape (2, 4, 3)")
    return np.abs(contact_points[:, :, 2]) <= tolerance


def compute_support_points(contact_points: np.ndarray, tolerance: float = DEFAULT_TOLERANCE) -> np.ndarray:
    """Return world XY corners within the floor tolerance."""
    return contact_points[compute_support_mask(contact_points, tolerance), :2]


def compute_support_polygon(support_points: np.ndarray) -> ConvexHull | None:
    """Point and line contacts cannot define a positive-area support polygon."""
    if support_points.ndim != 2 or support_points.shape[1] != 2 or not np.isfinite(support_points).all():
        raise ValueError("Expected finite support_points of shape (N, 2)")
    if len(support_points) < 3:
        return None
    try:
        # Qhull ignores duplicates and retains indices into the original sole corners.
        return ConvexHull(support_points)
    except QhullError:
        return None


def _limiting_edge(com_xy: np.ndarray, hull: ConvexHull) -> tuple[float, int, np.ndarray]:
    # Qhull equations use outward unit normals in the order of hull.simplices.
    normals = hull.equations[:, :2]
    distances = -(normals @ com_xy + hull.equations[:, 2])
    i = int(np.argmin(distances))
    return float(distances[i]), i, -normals[i]


def compute_margin_geometry(com_xy: np.ndarray, support_xy: np.ndarray) -> tuple[float, np.ndarray, int, int, float] | None:
    """Signed margin, inward normal, endpoint indices and unbounded line projection."""
    if com_xy.shape != (2,) or not np.isfinite(com_xy).all():
        raise ValueError("Expected a finite XY center of mass")
    hull = compute_support_polygon(support_xy)
    if hull is None:
        return None
    margin, i, normal = _limiting_edge(com_xy, hull)
    a, b = hull.simplices[i]
    edge = support_xy[b] - support_xy[a]
    t = float((com_xy - support_xy[a]) @ edge / (edge @ edge))
    return margin, normal, int(a), int(b), t


def compute_stability_margin(com: np.ndarray, hull: ConvexHull | None) -> float:
    """Minimum inward distance to the edge lines. Negative means a violated half-plane."""
    if com.shape != (3,) or not np.isfinite(com).all():
        raise ValueError("Expected finite center of mass of shape (3,)")
    if hull is None:
        return np.nan
    return _limiting_edge(com[:2], hull)[0]


def analyze_static_stability(model: mujoco.MjModel, data: mujoco.MjData, foot_contact: np.ndarray | None = None, tolerance: float = DEFAULT_TOLERANCE) -> dict:
    """Use geometric support only. ExMR can confirm flight but cannot add support."""
    corners = compute_foot_contact_points(data)
    mask = compute_support_mask(corners, tolerance)
    return evaluate_support(compute_center_of_mass(model, data), corners, mask, foot_contact, tolerance)


def evaluate_support(com: np.ndarray, corners: np.ndarray, mask: np.ndarray, foot_contact: np.ndarray | None, tolerance: float) -> dict:
    """Measure a selected set of sole corners and flag unreliable margins."""
    if foot_contact is not None and (foot_contact.shape != (2,) or foot_contact.dtype != np.bool_):
        raise ValueError("Expected boolean foot_contact of shape (2,)")
    points = corners[mask, :2]
    hull = compute_support_polygon(points)
    margin = compute_stability_margin(com, hull)
    heights = corners[:, :, 2]
    penetration = max(0.0, float(-heights.min()))

    if penetration > tolerance:
        status = "EXCESSIVE_PENETRATION"
    elif not len(points):
        flight = foot_contact is not None and not foot_contact.any() and np.all(heights > tolerance)
        status = "FLIGHT" if flight else "NO_SUPPORT"
    elif hull is None:
        status = "DEGENERATE"
    else:
        status = "OUTSIDE" if margin < 0 else "INSIDE"

    return {
        "com": com,
        "com_projection": com[:2].copy(),
        "contact_points": corners,
        "support_points": points,
        "support_mask": mask,
        "support_polygon": hull.points[hull.vertices] if hull is not None else np.empty((0, 2)),
        "support_area": float(hull.volume) if hull is not None else 0.0,
        "stability_margin": margin,
        "max_penetration": penetration,
        "status": status,
    }

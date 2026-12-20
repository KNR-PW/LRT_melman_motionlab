"""Screen overlays for the MuJoCo front camera and a fixed world XY map."""

import cv2 as cv
import numpy as np


INK = (25, 20, 16)
TEXT = (244, 240, 233)
MUTED = (175, 162, 146)
GRID = (60, 49, 39)
GOLD = (61, 208, 255)
CYAN = (240, 195, 78)
GREEN = (152, 224, 73)
RED = (99, 99, 255)
PINK = (221, 130, 255)
STATUS = {
    "TRANSITION": "Lift-off / landing",
    "INVALID_FORCE": "Low vertical force",
    "INSIDE": "Inside support",
    "OUTSIDE": "Outside support",
    "EXCESSIVE_PENETRATION": "Excess penetration",
    "NO_SUPPORT": "No support detected",
    "DEGENERATE": "Point or line support",
    "FLIGHT": "Flight",
    "INVALID": "Invalid pose",
}


def project_world(points: np.ndarray, cameras, width: int, height: int) -> np.ndarray | None:
    """Project through the centered, perspective MuJoCo camera used for mono playback."""
    left, right = cameras
    origin = (left.pos + right.pos) / 2
    axes = np.stack((np.cross(left.forward, left.up), -left.up, left.forward))
    view = (points - origin) @ axes.T
    focal = height * left.frustum_near / (left.frustum_top - left.frustum_bottom)
    if np.any(view[:, 2] <= 0):
        return None
    pixels = view[:, :2] * focal / view[:, 2:] + [width / 2, height / 2]
    return np.rint(pixels).astype(np.int32)


def _label(image, text, x, y, color=TEXT, size=0.5, weight=1):
    cv.putText(image, text, (x, y), cv.FONT_HERSHEY_SIMPLEX, size, color, weight, cv.LINE_AA)


def _marker(image, point, color, radius):
    cv.circle(image, point, radius + 2, INK, -1, cv.LINE_AA)
    cv.circle(image, point, radius, color, -1, cv.LINE_AA)


def margin_endpoint(point: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Project onto the limiting edge line of a counterclockwise world polygon."""
    edges = np.roll(polygon, -1, axis=0) - polygon
    inward = np.column_stack((-edges[:, 1], edges[:, 0]))
    inward = inward / np.linalg.norm(inward, axis=1, keepdims=True)
    distances = np.sum((point - polygon) * inward, axis=1)
    j = np.argmin(distances)
    return point - distances[j] * inward[j]


def _support(image, polygon, contacts, color, opacity):
    if len(polygon) >= 3:
        tint = image.copy()
        cv.fillConvexPoly(tint, polygon, color, cv.LINE_AA)
        cv.addWeighted(tint, opacity, image, 1 - opacity, 0, dst=image)
        cv.polylines(image, [polygon], True, color, 2, cv.LINE_AA)
    elif len(contacts) >= 2:
        cv.polylines(image, [cv.convexHull(contacts)], False, color, 2, cv.LINE_AA)
    for point in contacts:
        _marker(image, point, CYAN, 4)


class StabilityOverlay:
    def __init__(self, results: dict):
        self.results = results
        # World +X points up and +Y points left. Use one scale for the entire clip.
        xy = np.vstack((results["contact_points"][..., :2].reshape(-1, 2), results["com"][:, :2]))
        xy = xy[np.isfinite(xy).all(axis=1)]
        if not len(xy):
            xy = np.zeros((1, 2))
        low, high = xy.min(axis=0), xy.max(axis=0)
        self.center = (low + high) / 2
        self.scale = 306 / max(0.24, (high - low).max())
        self.background = self._background()


    def top_pixels(self, points: np.ndarray) -> np.ndarray:
        return np.rint([200, 336] - (points - self.center)[..., ::-1] * self.scale).astype(np.int32)


    def _background(self) -> np.ndarray:
        panel = np.full((720, 400, 3), INK, np.uint8)
        _label(panel, "BALANCE", 22, 32, TEXT, 0.62, 2)
        _label(panel, "CoM margin", 22, 63, GOLD, 0.48)
        _label(panel, "ZMP margin", 207, 63, PINK, 0.48)
        cv.line(panel, (192, 49), (192, 105), GRID)
        _label(panel, "TOP VIEW", 22, 142, MUTED, 0.45)
        _label(panel, "+X up    +Y left", 257, 142, MUTED, 0.45)
        cv.rectangle(panel, (20, 156), (380, 516), (36, 29, 22), -1)
        step = 0.05 if self.scale >= 500 else 0.1
        for i in range(-int(180 / (step * self.scale)), int(180 / (step * self.scale)) + 1):
            offset = round(i * step * self.scale)
            cv.line(panel, (200 + offset, 156), (200 + offset, 516), GRID)
            cv.line(panel, (20, 336 + offset), (380, 336 + offset), GRID)
        cv.rectangle(panel, (20, 156), (380, 516), GRID)
        _label(panel, f"Grid {step * 1000:.0f} mm", 22, 542, MUTED, 0.45)
        _label(panel, f"Floor tolerance {self.results['tolerance'].item() * 1000:g} mm", 204, 542, MUTED, 0.45)
        _marker(panel, (29, 573), GOLD, 5)
        _label(panel, "CoM", 43, 579)
        cv.drawMarker(panel, (110, 573), PINK, cv.MARKER_DIAMOND, 15, 2, cv.LINE_AA)
        _label(panel, "ZMP", 125, 579)
        _marker(panel, (191, 573), CYAN, 4)
        _label(panel, "Contact", 201, 579)
        cv.line(panel, (282, 573), (297, 573), GREEN, 2, cv.LINE_AA)
        _label(panel, "Support", 303, 579)
        cv.line(panel, (22, 598), (378, 598), GRID)
        _label(panel, "SPACE  pause     A / D  step     ESC  exit", 22, 696, MUTED, 0.46)
        return panel


    def draw(self, robot: np.ndarray, cameras, i: int) -> np.ndarray:
        """Draw through the robot mesh so the internal CoM stays visible."""
        panel = self.background.copy()
        r = self.results
        status = r["status"][i]
        color = {"INSIDE": GREEN, "OUTSIDE": RED}.get(status, MUTED)
        margin = f"{r['stability_margin'][i] * 1000:+.1f}" if r["assessable"][i] else "--"
        dynamic = r.get("dynamic_status", r["status"])[i]
        show_zmp = "dynamic_assessable" in r and r["dynamic_assessable"][i]
        zcolor = {"INSIDE": GREEN, "OUTSIDE": RED}.get(dynamic, MUTED)
        label = "Window unavailable" if dynamic == "INVALID" and status != "INVALID" else STATUS[dynamic]
        _label(panel, label, 185, 31, zcolor, 0.51)
        _label(panel, f"{margin} mm", 21, 97, color, 0.69, 2)
        zmargin = f"{1000 * r['dynamic_margin'][i]:+.1f}" if show_zmp else "--"
        _label(panel, f"{zmargin} mm", 206, 97, zcolor, 0.69, 2)
        _label(panel, f"Frame {i} / {len(r['status']) - 1}", 22, 622, TEXT, 0.49)
        _label(panel, f"{r['timestamps_ms'][i] / 1000:.2f} s", 297, 622, TEXT, 0.49)
        if "required_ground_force" in r:
            force = r["required_ground_force"][i]
            if np.isfinite(force).all():
                _label(panel, f"Required Fz {force[2]:+.1f} N", 22, 673, TEXT, 0.46)
                if r["flight_assessable"][i]:
                    _label(panel, f"Flight error {r['flight_force_error'][i]:.1f} N", 200, 673, PINK, 0.45)
                else:
                    cv.line(panel, (210, 668), (376, 668), GRID, 6)
                    ratio = force[2] / (9.81 * r["robot_mass"])
                    cv.line(panel, (210, 668), (210 + round(83 * np.clip(ratio, 0, 2)), 668), CYAN if ratio > 0 else RED, 5)
                    cv.line(panel, (293, 661), (293, 675), TEXT, 1)
        if status != "INVALID":
            com = r["com"][i]
            corners = r["contact_points"][i, :, :, :2]
            contacts = corners[r["support_mask"][i]]
            polygon = r["support_polygon"][i, :r["polygon_size"][i]]
            boundary = GREEN if r["assessable"][i] else MUTED
            soles = self.top_pixels(corners)
            for foot in soles:
                cv.polylines(panel, [foot[[0, 1, 3, 2]]], True, MUTED, 2, cv.LINE_AA)
            _support(panel, self.top_pixels(polygon), self.top_pixels(contacts), boundary, 0.2)
            center = self.top_pixels(com[:2])
            if r["assessable"][i]:
                end = self.top_pixels(margin_endpoint(com[:2], polygon))
                cv.line(panel, center, end, color, 2, cv.LINE_AA)
                _marker(panel, end, color, 3)
            for name, foot in zip(("L", "R"), soles):
                x, y = np.rint(foot.mean(axis=0)).astype(int)
                if np.linalg.norm(center - [x, y]) > 22:
                    _label(panel, name, x - 5, y + 6, INK, 0.48, 3)
                    _label(panel, name, x - 5, y + 6, TEXT, 0.48)
            cv.circle(panel, center, 13, color, 2, cv.LINE_AA)
            _marker(panel, center, GOLD, 7)
            _label(panel, f"Contacts {len(contacts)}/8", 22, 646, MUTED, 0.47)
            _label(panel, f"Penetration {1000 * r['max_penetration'][i]:.1f} mm", 194, 646, MUTED, 0.47)

            xy = np.vstack((com[:2], polygon, contacts))
            world = np.vstack((com, np.column_stack((xy, np.zeros(len(xy))))))
            pixels = project_world(world, cameras, robot.shape[1], robot.shape[0])
            if pixels is not None:
                end = 2 + len(polygon)
                _support(robot, pixels[2:end], pixels[end:], boundary, 0.22)
                start, floor = pixels[:2]
                cv.line(robot, start, floor, INK, 4, cv.LINE_AA)
                cv.line(robot, start, floor, GOLD, 2, cv.LINE_AA)
                _marker(robot, floor, color, 7)
                _marker(robot, start, GOLD, 9)
                _label(robot, "CoM", start[0] + 15, start[1] - 8, INK, 0.55, 4)
                _label(robot, "CoM", start[0] + 15, start[1] - 8, GOLD, 0.55, 1)

            if show_zmp:
                zmp = r["zmp"][i]
                point = self.top_pixels(zmp)
                # Retain a fixed map scale even for very large ZMP excursions.
                visible = np.clip(point, [30, 166], [370, 506])
                if np.array_equal(point, visible):
                    target = self.top_pixels(margin_endpoint(zmp, polygon))
                    cv.line(panel, visible, target, PINK, 1, cv.LINE_AA)
                else:
                    _label(panel, "ZMP off map", 30, 184, PINK, 0.46)
                projected = project_world(np.array([[*zmp, 0.]]), cameras, robot.shape[1], robot.shape[0])
                for image, pixel in [(panel, visible), (robot, projected[0] if projected is not None else None)]:
                    if pixel is not None:
                        cv.drawMarker(image, pixel, INK, cv.MARKER_DIAMOND, 20, 5, cv.LINE_AA)
                        cv.drawMarker(image, pixel, PINK, cv.MARKER_DIAMOND, 20, 2, cv.LINE_AA)

        if robot.shape[0] != panel.shape[0]:
            panel = cv.resize(panel, (round(robot.shape[0] * 400 / 720), robot.shape[0]))
        return panel

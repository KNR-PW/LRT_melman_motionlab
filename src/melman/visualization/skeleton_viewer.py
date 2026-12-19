import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation

from melman.pose.skeleton.exmr_mapping import load_exmr_sequence
from melman.pose.skeleton.skeleton import SKELETON_CONNECTIONS, Skeleton


def compare_tposes(human: Skeleton, robot: Skeleton) -> None:
    """Compare reference geometry at a common scale, centred on each pelvis."""
    fig = plt.figure(figsize=(11, 6), layout="constrained")
    axes = fig.subplots(1, 2, subplot_kw={"projection": "3d"})
    poses = (human, robot)
    radius = 1.1 * max(
        np.max(np.abs(getattr(pose, name) - pose.PELVIS))
        for pose in poses for edge in SKELETON_CONNECTIONS for name in edge
    )
    for ax, pose, label in zip(axes, poses, ("Human", "Melman")):
        span = np.linalg.norm(pose.L_WRIST - pose.R_WRIST)
        ax.set_title(f"{label}  |  wrist span {span:.3f} m")
        for start, end in SKELETON_CONNECTIONS:
            segment = np.stack([getattr(pose, start), getattr(pose, end)]) - pose.PELVIS
            color = {"L": "tab:blue", "R": "tab:orange"}.get(end[0], "0.3")
            ax.plot(*segment.T, color=color, marker="o", markersize=4, linewidth=2)
        limits = (-radius, radius)
        ax.set(xlim=limits, ylim=limits, zlim=limits, xlabel="X [m]", ylabel="Y [m]", zlabel="Z [m]")
        ax.locator_params(axis="x", nbins=3)
        ax.locator_params(axis="y", nbins=5)
        ax.locator_params(axis="z", nbins=5)
        ax.set_box_aspect((1, 1, 1))
        ax.set_proj_type("ortho")
        ax.view_init(elev=8, azim=15)
    plt.show()


def _setup_axes(ax, skeletons: list[Skeleton], ground_z: float | None):
    names = {name for edge in SKELETON_CONNECTIONS for name in edge}
    points = np.array([getattr(pose, name) for pose in skeletons for name in names], dtype=float)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        raise ValueError("No finite skeleton points to display")

    low, high = points.min(axis=0), points.max(axis=0)
    if ground_z is not None:
        low[2] = min(low[2], ground_z)
        high[2] = max(high[2], ground_z)

    center = (low + high) / 2
    radius = max(0.55 * np.max(high - low), 0.1)
    xlim, ylim, zlim = np.stack([center - radius, center + radius], axis=1)
    ax.set(xlim=xlim, ylim=ylim, zlim=zlim, xlabel="X [m]", ylabel="Y [m]", zlabel="Z [m]")
    ax.set_box_aspect((1, 1, 1))

    if ground_z is not None:
        x, y = np.meshgrid(np.linspace(*xlim, 11), np.linspace(*ylim, 11))
        ax.plot_surface(x, y, np.full_like(x, ground_z), color="lightgray", edgecolor="gray", linewidth=0.4, alpha=0.3, shade=False)


def visualize_skeleton(skeleton: Skeleton, ground_z: float | None = None):
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    _setup_axes(ax, [skeleton], ground_z)

    for start, end in SKELETON_CONNECTIONS:
        line = np.stack([getattr(skeleton, start), getattr(skeleton, end)])
        ax.plot(*line.transpose(), marker="o", linewidth=2)

    plt.show()


def animate_skeleton(skeletons: list[Skeleton], timestamps: np.ndarray, ground_z: float | None = None):
    """Play one skeleton per frame, with timestamps in milliseconds."""
    if not skeletons or len(skeletons) != len(timestamps):
        raise ValueError("Expected one timestamp per skeleton and at least one frame.")
    if len(skeletons) == 1:
        visualize_skeleton(skeletons[0], ground_z)
        return

    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")

    _setup_axes(ax, skeletons, ground_z)

    lines = []

    for _ in SKELETON_CONNECTIONS:
        line, = ax.plot([], [], [], marker="o", linewidth=2)
        lines.append(line)

    def update(frame_idx):
        skeleton = skeletons[frame_idx]

        for line, (start, end) in zip(lines, SKELETON_CONNECTIONS):
            points = np.stack([getattr(skeleton, start), getattr(skeleton, end)])
            line.set_data_3d(*points.transpose())

        return lines

    interval_ms = np.mean(np.diff(timestamps))
    ani = animation.FuncAnimation(fig, update, frames=len(skeletons), interval=interval_ms, blit=False)

    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Animate an ExMR skeleton above the ground plane.")
    parser.add_argument("path", type=Path, help="Path to ExMR results.npz")
    args = parser.parse_args()

    timestamps, skeletons, _ = load_exmr_sequence(args.path)
    animate_skeleton(skeletons, timestamps, ground_z=0.0)


if __name__ == "__main__":
    main()

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation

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


def visualize_skeleton(skeleton: Skeleton):
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")

    for start, end in SKELETON_CONNECTIONS:
        line = np.stack([getattr(skeleton, start), getattr(skeleton, end)])
        ax.plot(*line.transpose(), marker="o", linewidth=2)

    ax.set(xlim=(-1, 1), xlabel='X')
    ax.set(ylim=(-1, 1), ylabel='Y')
    ax.set(zlim=(-1, 1), zlabel='Z')

    ax.set_box_aspect((1, 1, 1))

    plt.show()


def animate_skeleton(skeletons: list[Skeleton], timestamps: np.ndarray):
    """Play one skeleton per frame, with timestamps in milliseconds."""
    if not skeletons or len(skeletons) != len(timestamps):
        raise ValueError("Expected one timestamp per skeleton and at least one frame.")
    if len(skeletons) == 1:
        visualize_skeleton(skeletons[0])
        return

    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")

    ax.set(xlim=(-1, 1), xlabel='X')
    ax.set(ylim=(-1, 1), ylabel='Y')
    ax.set(zlim=(-1, 1), zlabel='Z')

    ax.set_box_aspect((1, 1, 1))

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

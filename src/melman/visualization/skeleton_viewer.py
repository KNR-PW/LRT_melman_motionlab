import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation

from melman.pose.skeleton.human_skeleton import SKELETON_CONNECTIONS, HumanSkeleton


def visualize_skeleton(skeleton: HumanSkeleton):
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


def animate_skeleton(skeletons: list[HumanSkeleton], timestamps: np.ndarray):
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
    ani = animation.FuncAnimation(fig, update, frames=len(skeletons), interval=interval_ms, blit=False )

    plt.show()

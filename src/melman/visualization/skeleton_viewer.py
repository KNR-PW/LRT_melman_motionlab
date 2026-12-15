import matplotlib.pyplot as plt
import numpy as np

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
"""Render the first paired feedback trial, holding terminal poses after falls."""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter

from .perturbation import trial


def render(out):
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for strength in (1., .5):
        frames = []
        trial("periodic", strength=strength, frames=frames)
        runs.append(frames)
    fig, axes = plt.subplots(1, 2, subplot_kw={"projection": "3d"}, figsize=(10, 4.2), facecolor="#101d30")
    fig.subplots_adjust(left=.03, right=.97, top=.77, bottom=.17, wspace=.08)
    fig.text(.04, .89, "PROTEUS   /   Balance under load", color="white",
             size=17, weight="bold")
    clock = fig.text(.95, .89, "", color="#a2b9cf", ha="right", size=12)
    fig.text(.04, .065, "Periodic controller    /    Body 01 of 128    /    5× slow motion",
             color="#aac5d9", size=11)
    writer = PillowWriter(fps=10)
    with writer.saving(fig, str(out / "balance.gif"), dpi=110):
        for t in range(len(runs[0])):
            clock.set_text(f"{t*.02:.2f} s")
            for i, ax in enumerate(axes):
                ax.clear()
                ax.set(xlim=(-.86, .86), ylim=(-.55, .55), zlim=(0, 1))
                ax.set_box_aspect((1.72, 1.1, 1), zoom=1.25)
                ax.set_facecolor("#101d30")
                ax.view_init(19, -56)
                ax.axis("off")
                ax.plot_surface(np.array([[-.86, .86]] * 2),
                                np.array([[-.55, -.55], [.55, .55]]),
                                np.zeros((2, 2)), color="#34516a", alpha=.5)
                changed = i == 1 and t >= 10
                color = "#ffae68" if changed else "#52e0c2"
                label = "Left hip at 50%" if changed else "Full strength"
                ax.text2D(.5, .96, label, ha="center", color=color, size=13,
                        transform=ax.transAxes, weight="bold")
                for j, points in enumerate(runs[i][t][0]):
                    c = "white" if j == 0 else color if j < 3 else "#80a9f6"
                    ax.plot(*points.T, color=c, lw=7, solid_capstyle="round",
                            marker="o", ms=9, mec=c, mfc="#101d30", mew=2)
            writer.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    render(Path("results"))

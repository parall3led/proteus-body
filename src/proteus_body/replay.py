"""Render recorded rod endpoints in world coordinates at simulation speed."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.animation import PillowWriter
from matplotlib.figure import Figure


INK = "#193346"
TEAL = "#00877b"
ORANGE = "#cf5526"
PAPER = "#f6f8f5"


class BodyView:
    """Shared live and recorded view. Fixed world ticks reveal foot slip."""

    def __init__(self, ax):
        self.ax = ax
        self.center = 0.
        ax.set_facecolor(PAPER)
        ax.view_init(elev=19, azim=-56)
        ax.set_box_aspect((1.6, 1, 1), zoom=1.1)
        ax.set_ylim(-.5, .5)
        ax.set_zlim(0, 1)
        ax.set_xlabel("Forward (m)", color=INK)
        ax.set_yticks([-.4, 0, .4])
        ax.tick_params(colors=INK, labelsize=8, pad=0)
        ax.zaxis.pane.set_facecolor("#c5ddd5")
        self.status = ax.text2D(.5, .98, "", transform=ax.transAxes,
                                ha="center", va="top", color=INK, family="monospace")
        self.rods = []
        for i, color in enumerate((INK, TEAL, TEAL, ORANGE, ORANGE)):
            rod, = ax.plot([], [], "o-", color=color, lw=11 if i == 0 else 6,
                           ms=8, mec=color, mew=2, mfc=PAPER, zorder=4 if i == 0 else 3)
            self.rods.append(rod)

    def draw(self, segments, seconds, label):
        x = segments[0, :, 0].mean()
        self.center = np.clip(self.center, x - .23, x + .23)
        self.ax.set_xlim(self.center - .8, self.center + .8)
        self.status.set_text(f"{label}   {seconds:.2f} s    {x:+.3f} m")
        for rod, points in zip(self.rods, segments):
            if points.shape[-1] == 2:  # Archived planar trajectories
                points = np.column_stack((points[:, 0], np.zeros(2), points[:, 1]))
            rod.set_data_3d(*points.T)


def render(run):
    with np.load(run / "replay.npz") as data:
        segments = data["segments"]
        swap = int(data["swap"]) if "swap" in data else None
        dt = float(data["dt"])
        label = str(data["policy"])
    fig = Figure(figsize=(7.2, 4.2), facecolor=PAPER)
    ax = fig.add_axes([0, .06, 1, .82], projection="3d")
    fig.text(.06, .92, "PROTEUS BODY    /    " + label.upper(),
                 color=INK, fontweight="bold")
    fig.text(.81, .92, "Left", color=TEAL, weight="bold")
    fig.text(.88, .92, "Right", color=ORANGE, weight="bold")
    view = BodyView(ax)
    stride = max(1, round(.04 / dt))
    def draw(i):
        status = "Torso" if swap is None else ("4.0 kg" if i < swap else "5.6 kg")
        view.draw(segments[i], i * dt, status)
        if swap is not None and i >= swap:
            view.rods[0].set_color("#8446ad")

    writer = PillowWriter(fps=1 / (stride * dt))
    with writer.saving(fig, run / "replay.gif", dpi=100):
        for i in range(0, len(segments), stride):
            draw(i)
            writer.grab_frame()
        if (len(segments) - 1) % stride:
            draw(len(segments) - 1)
            writer.grab_frame()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="main")
    render(Path("results/runs") / parser.parse_args().run_id)

"""Render recorded rod endpoints in world coordinates at simulation speed."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.animation import PillowWriter
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator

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
        ax.set_aspect("equal")
        ax.set_ylim(-.12, 1.14)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MultipleLocator(.5))
        ax.tick_params(colors=INK, length=0)
        ax.spines[:].set_visible(False)
        ax.axhspan(-.12, 0, color="#e0e9e5")
        ax.axhline(0, color="#96ada8")
        ax.grid(axis="x", color="#dae4e0", linewidth=.8)
        ax.set_xlabel("Position (m)", color=INK)
        self.status = ax.text(.99, .96, "", transform=ax.transAxes,
                              ha="right", va="top", color=INK, family="monospace")
        self.rods = []
        for i, color in enumerate((INK, TEAL, TEAL, ORANGE, ORANGE)):
            rod, = ax.plot([], [], "o-", color=color, lw=11 if i == 0 else 6,
                           ms=8, mec=color, mew=2, mfc=PAPER, zorder=4 if i == 0 else 3)
            self.rods.append(rod)

    def draw(self, segments, seconds, label):
        x = segments[0, :, 0].mean()
        self.center = np.clip(self.center, x - .5, x + .5)
        self.ax.set_xlim(self.center - 1.35, self.center + 1.35)
        self.status.set_text(f"{label}   {seconds:.2f} s    {x:+.3f} m")
        for rod, points in zip(self.rods, segments):
            rod.set_data(*points.T)


def render(run):
    with np.load(run / "replay.npz") as data:
        segments = data["segments"]
        swap = int(data["swap"]) if "swap" in data else None
        dt = float(data["dt"])
        label = str(data["policy"])
    fig = Figure(figsize=(7.2, 4.2), facecolor=PAPER)
    ax = fig.add_axes([.04, .15, .92, .75])
    ax.set_title("PROTEUS BODY    /    " + label.upper(), loc="left",
                 color=INK, fontweight="bold", pad=10)
    ax.text(.81, 1.04, "Left", transform=ax.transAxes, color=TEAL, weight="bold")
    ax.text(.91, 1.04, "Right", transform=ax.transAxes, color=ORANGE, weight="bold")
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

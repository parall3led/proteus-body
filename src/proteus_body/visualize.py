"""Plot snapshot summaries from the batched training log."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .replay import INK, TEAL, PAPER, ORANGE


def plot(run):
    data = np.genfromtxt(run / "metrics.csv", names=True, delimiter=",", ndmin=1)
    fig = Figure(figsize=(10, 6), facecolor=PAPER, layout="constrained")
    fig.suptitle(f"Proteus Body   /   {run.name}   •   batch averages per logging window",
                 color=INK, weight="bold")
    fields = [("reward", "Return"), ("distance", "Torso displacement (m)"),
              ("energy", "Sum of squared normalized torques"), ("fall_rate", "Falls")]
    for ax, (key, label) in zip(fig.subplots(2, 2, sharex=True).flat, fields):
        ax.set_title(label, loc="left", fontsize=11, color=INK)
        ax.plot(data["step"], data[key], ".-", color=ORANGE if key == "fall_rate" else TEAL)
        if key == "fall_rate":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(-.03, 1.03)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dae4e0")
        ax.tick_params(colors=INK, length=0)
    fig.supxlabel("Simulation step", color=INK, fontsize=10)
    fig.savefig(run / "curves.png", dpi=140)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="main")
    plot(Path("results/runs") / parser.parse_args().run_id)

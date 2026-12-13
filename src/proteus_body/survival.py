"""Paired control for the extended mass-change experiment."""
import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import HORIZON, MID, NOMINAL, PAYLOAD, rollout


def paired(control, loaded):
    np.testing.assert_array_equal(control[:MID], loaded[:MID])
    eligible = ~control[:MID].any(axis=0)
    result = dict(total=len(eligible), eligible=int(eligible.sum()))
    if not eligible.any():
        return result
    def survives(falls):
        return ~np.logical_or.accumulate(falls[MID:, eligible], axis=0)
    a, b = survives(control), survives(loaded)
    result.update(control=a.mean(axis=1).tolist(), loaded=b.mean(axis=1).tolist(),
                  fell_only_loaded=int((a[-1] & ~b[-1]).sum()),
                  fell_only_control=int((~a[-1] & b[-1]).sum()),
                  fell_both=int((~a[-1] & ~b[-1]).sum()),
                  survived_both=int((a[-1] & b[-1]).sum()))
    return result


def compare(path, seed, batch):
    def trial(multiplier):
        return rollout(path, NOMINAL, seed, batch, multiplier, horizon=2*HORIZON)
    _, baseline, control = trial(1.)
    _, changed, loaded = trial(PAYLOAD)
    np.testing.assert_array_equal(baseline[:MID], changed[:MID])
    return paired(control, loaded)


def plot(results, output):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter
    fig = Figure(figsize=(10, 3.8), layout="constrained", facecolor="#f6f8f5")
    for ax, (name, data) in zip(fig.subplots(1, len(results)), results.items()):
        ax.set_title(name.capitalize(), loc="left", color="#193346", weight="bold")
        for key, color, label in [("control", "#00877b", "Unchanged"),
                                  ("loaded", "#cf5526", "40% heavier")]:
            if data["eligible"]:
                values = [1., *data[key]]
                ax.step(np.arange(len(values))*.02, values, where="post",
                        lw=2.4, color=color, label=label)
        ax.set(xlim=(0, (2*HORIZON-MID)*.02), ylim=(-.03, 1.03))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.axvline((HORIZON-MID)*.02, ls=":", color="#536b78")
        ax.grid(axis="y", alpha=.25)
        ax.spines[:].set_visible(False)
        if data["eligible"]:
            ax.legend(frameon=False, loc="lower left")
    fig.supxlabel("Seconds after payload change")
    fig.supylabel("Still upright")
    fig.savefig(output, dpi=140)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/runs/main"))
    parser.add_argument("--out", type=Path, default=Path("results/survival"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    scores = {name: compare(args.root/subdir, 10007, 128)
              for name, subdir in [("single", ""), ("randomized", "randomized")]}
    (args.out/"pairs.json").write_text(json.dumps(scores, indent=2)+"\n")
    plot(scores, args.out/"survival.png")

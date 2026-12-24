"""How far outside training can the frozen onboard-sensing controllers go?

    python -m proteus_body.stress

Training used level ground, no shoves, one command of delay and one noise level.
Each sweep moves a single condition away from that and leaves the body unchanged.
The levels were picked to span easy to hopeless, so this maps failure points and
is exploratory. The paired unit is the training seed.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .env import Terrain
from .memory import WALK_ONBOARD, Changes, rollout
from .memory_study import STEP, STUDIES, interval
from .sensing import ONBOARD

OUT = Path("results/stress")
STARTS = 128
ARMS = ("memoryless", "memory")
# name: levels, the trained level, axis label
SWEEPS = {
    "shove": ([-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10], 0, "Shove to the torso (N s, + is forward)"),
    "slope": ([-.4, -.3, -.2, -.1, 0, .1, .2, .3, .4], 0, "Ground slope (rise over run)"),
    "bump": ([0, .01, .02, .03, .04, .06, .08], 0, "Bump height (m)"),
    "delay": ([0, 1, 2, 3, 4, 5, 6], ONBOARD.delay, "Sensor delay (20 ms commands)"),
    "noise": ([0, 1, 2, 4, 8, 16], 1, "Sensor noise and bias (× trained level)"),
}
NOISE_FIELDS = ("tilt_noise", "tilt_bias", "gyro_noise", "gyro_bias", "encoder_noise")


def condition(sweep, level, starts):
    """Keyword arguments for `rollout` at one level of one sweep."""
    if sweep == "shove":
        return dict(task=WALK_ONBOARD, shove=float(level))
    if sweep in ("slope", "bump"):
        # Vary where the uneven ground begins so feet meet it at different phases.
        start = .3 + .35 * (np.arange(starts) + .5) / starts
        return dict(task=WALK_ONBOARD, terrain=Terrain(**{sweep: level}, start=start))
    if sweep == "delay":
        return dict(task=replace(WALK_ONBOARD, sensing=replace(ONBOARD, delay=int(level))))
    if sweep == "noise":
        louder = {k: level * getattr(ONBOARD, k) for k in NOISE_FIELDS}
        return dict(task=replace(WALK_ONBOARD, sensing=replace(ONBOARD, **louder)))
    raise ValueError(f"unknown sweep {sweep!r}")


def measure(params, arm, sweep, starts=STARTS, seed=30_000):
    """Falls and travel over the whole trial, one value per level."""
    out = dict(fell=[], travel_m=[])
    for level in SWEEPS[sweep][0]:
        # No body change; the step still sets when a shove lands.
        trial = rollout(params, arm, Changes.fixed(starts, STEP), seed,
                        **condition(sweep, level, starts))
        out["fell"].append(float(trial["fell"].mean()))
        out["travel_m"].append(float(trial["dx"].mean()))
    return out


def summarize(runs):
    """Falls averaged over the untrained levels, memory minus memoryless."""
    out = {}
    for sweep, (levels, trained, _) in SWEEPS.items():
        away = np.array(levels) != trained
        falls = {a: np.array([r["fell"] for r in runs[a][sweep]])[:, away].mean(axis=1) for a in ARMS}
        out[sweep] = interval(falls["memory"] - falls["memoryless"])
    return out


def plot(runs, output):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter
    ink, colors = "#193346", dict(memoryless="#cf5526", memory="#00897b")
    names = dict(memoryless="No memory", memory="Memory")
    fig = Figure(figsize=(11, 6.4), layout="constrained", facecolor="#f6f8f5")
    axes = fig.subplots(2, 3, sharey=True).ravel()
    for ax, (sweep, (levels, trained, label)) in zip(axes, SWEEPS.items()):
        ax.set_facecolor("#f6f8f5")
        x = np.arange(len(levels)) if sweep == "noise" else np.array(levels)
        for arm in ARMS:
            falls = np.array([r["fell"] for r in runs[arm][sweep]])
            ax.plot(x, falls.T, color=colors[arm], lw=.8, alpha=.25)
            ax.plot(x, falls.mean(axis=0), color=colors[arm], lw=2, marker="o", ms=6,
                    mec="#f6f8f5", label=names[arm])
        ax.axvline(x[levels.index(trained)], color=ink, lw=1, ls=":")
        if sweep == "noise":
            ax.set_xticks(x, levels)
        ax.set_xlabel(label)
        ax.set_ylim(-.03, 1.03)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.25)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Fell")
    axes[3].set_ylabel("Fell")
    axes[5].axis("off")
    axes[5].legend(*axes[0].get_legend_handles_labels(), loc="upper left", frameon=False)
    axes[5].text(.03, .55, "Bold: mean of the training seeds.\nFaint: one seed each.\n"
                 "Dotted: the condition used in training.", va="top", color=ink,
                 transform=axes[5].transAxes)
    fig.savefig(output, dpi=130)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    args = parser.parse_args()
    folder = STUDIES["onboard"][2]
    runs = {arm: {sweep: [measure(np.load(folder / f"{arm}-{seed}.npz")["params"], arm, sweep)
                          for seed in args.seeds] for sweep in SWEEPS} for arm in ARMS}
    OUT.mkdir(parents=True, exist_ok=True)
    data = dict(seeds=args.seeds, starts=STARTS, levels={k: v[0] for k, v in SWEEPS.items()},
                extra_falls_with_memory=summarize(runs), runs=runs)
    (OUT / "stress.json").write_text(json.dumps(data, indent=2) + "\n")
    plot(runs, OUT / "stress.png")
    print(json.dumps(data["extra_falls_with_memory"], indent=2))

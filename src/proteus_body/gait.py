"""Film controllers from the memory studies on one matched trial.

    python -m proteus_body.gait --panels walk:memoryless onboard:memoryless onboard:informed

Every panel starts from the same pose, gets the same sensor errors and meets the
same change at the same moment. The film runs at half speed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .memory import HORIZON, N_JOINTS, Changes, rollout
from .memory_study import PAYLOAD, STEP, STRENGTH, STUDIES

SENSING = dict(walk="Perfect sensing", onboard="Onboard sensors")
NAMES = dict(memoryless="no memory", memory="memory", informed="told the change",
             informed_memory="memory, told the change")
INK, PAPER, NEAR, FAR, HOT = "#193346", "#f6f8f5", "#00897b", "#8aa3ae", "#cf5526"


def record(params, arm, task, change, trial, seed=40_000):
    """Segments (T, 5, 2, 2), torso x (T,) and the command where it fell, or None."""
    batch = trial + 1
    changes = Changes.fixed(batch, STEP, payload=PAYLOAD if change == "payload" else 1.,
                            joint=trial % N_JOINTS if change == "weak_joint" else None,
                            strength=STRENGTH)
    frames = rollout(params, arm, changes, seed, trace=True, task=task)["history"]
    alive = np.array([f["alive"][trial] for f in frames])
    fell = None if alive.all() else int(np.argmin(alive))
    return (np.stack([f["segments"][trial] for f in frames]),
            np.array([f["x"][trial] for f in frames]), fell)


def film(runs, change, output, stride=2):
    """runs: list of (title, segments, x, fell). A fallen body holds its last pose."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(7.2, 2.1 * len(runs)), layout="constrained", facecolor=PAPER)
    FigureCanvasAgg(fig)
    axes = np.atleast_1d(fig.subplots(len(runs), 1))
    drawn = []
    for ax, (title, *_ ) in zip(axes, runs):
        ax.set_facecolor(PAPER)
        ax.set_aspect("equal")
        ax.set_ylim(-.12, 1.)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor=INK)
        ax.axhspan(-.12, 0, color="#d9e0dc", lw=0)
        ax.set_xticks(np.arange(-2, 12, .5))
        ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=11)
        note = ax.text(.99, .93, "", transform=ax.transAxes, ha="right", va="top", color=INK)
        # Far leg behind, near leg in front, torso on top.
        lines = {s: ax.plot([], [], lw=w, color=c, solid_capstyle="round", zorder=z)[0]
                 for s, w, c, z in [(1, 6, FAR, 1), (2, 5, FAR, 1), (3, 6, NEAR, 2),
                                    (4, 5, NEAR, 2), (0, 9, INK, 3)]}
        drawn.append((ax, lines, note))
    what = "torso mass doubles" if change == "payload" else "one joint drops to 30% strength"

    def show(t):
        for (ax, lines, note), (_, segments, x, fell) in zip(drawn, runs):
            at = t if fell is None else min(t, fell)
            for s, line in lines.items():
                line.set_data(segments[at, s, :, 0], segments[at, s, :, 1])
            lines[0].set_color(HOT if t >= STEP and change != "unchanged" else INK)
            ax.set_xlim(x[at] - 1.6, x[at] + 1.6)
            state = f"fell at {fell * .02:.2f} s" if fell is not None and t >= fell else \
                what if t >= STEP and change != "unchanged" else ""
            note.set_text(f"{t * .02:.2f} s   {x[at]:.1f} m" + (f"\n{state}" if state else ""))
        return []

    frames = list(range(0, HORIZON, stride)) + [HORIZON - 1] * 12
    FuncAnimation(fig, show, frames=frames).save(output, writer=PillowWriter(fps=25), dpi=80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panels", nargs="+", metavar="STUDY:ARM",
                        default=["walk:memoryless", "onboard:memoryless", "onboard:informed"])
    parser.add_argument("--seed", type=int, default=0, help="training seed")
    parser.add_argument("--trial", type=int, default=0, help="starting pose, and which joint weakens")
    parser.add_argument("--change", choices=["unchanged", "payload", "weak_joint"], default="payload")
    parser.add_argument("--output", type=Path, default=Path("results/onboard/replay.gif"))
    args = parser.parse_args()
    runs = []
    for study, arm in (panel.split(":") for panel in args.panels):
        task, _, folder = STUDIES[study]
        params = np.load(folder / f"{arm}-{args.seed}.npz")["params"]
        runs.append((f"{SENSING[study]}, {NAMES[arm]}",
                     *record(params, arm, task, args.change, args.trial)))
    film(runs, args.change, args.output)
    print(args.output, {title: fell for title, _, _, fell in runs})

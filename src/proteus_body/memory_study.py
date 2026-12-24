"""Train every arm on several seeds, then score frozen controllers in NumPy.

    python -m proteus_body.memory_study train --seeds 0 1 2 3 4 5 6 7 --jobs 2
    python -m proteus_body.memory_study score --seeds 0 1 2 3 4 5 6 7

Add `--study walk` or `--study onboard` to either command. The default, `dragged`,
is the first study: its physics caps falling speed at 0.49 m/s, which hides much of
what velocity and memory are for. `walk` removes that drag, limits the motors and
pays for progress only up to 1 m/s. `onboard` is `walk` with sensors a robot has.

Three questions, fixed before the study seeds were trained:

    1. Is knowing the change worth anything?   informed - memoryless
    2. Does memory help, and only after a change?   memory - memoryless
    3. Does what memory stored about the change matter?   Give each changed trial
       the hidden state of another trial that had the same change, or of one that
       had none. Both donors start from the same foreign pose, so the difference
       is the change alone.

The same three apply to `walk` and `onboard`. `onboard` adds two, also fixed before
its seeds were trained:

    4. Does memory gain more when sensing is limited?
       (memory - memoryless) in `onboard`, less the same difference in `walk`
    5. Once a controller has memory, is being told the change still worth anything?
       informed_memory - memory. A gap is what memory failed to work out.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .memory import (ALL_ARMS, ARMS, DRAGGED, WALK, WALK_ONBOARD, Changes, HORIZON, N_JOINTS,
                     rollout, time_constants, train)

# Name: task, arms, output folder.
STUDIES = {"dragged": (DRAGGED, ARMS, Path("results/memory")),
           "walk": (WALK, ARMS, Path("results/walk")),
           "onboard": (WALK_ONBOARD, ALL_ARMS, Path("results/onboard"))}
# At 0.05 most controllers settled into sprinting until they fell, whatever their
# arm. 0.02 was chosen on seeds 100 to 103, which are not study seeds, by how many
# runs of both arms learned to walk.
LEARNING_RATE = {"dragged": .05, "walk": .02, "onboard": .02}
STARTS = 256
STEP = HORIZON // 2
PAYLOAD, STRENGTH = 2., .3
CONDITIONS = ("unchanged", "payload", "weak_joint")
SHIFT = N_JOINTS       # another starting pose with the same weak joint
METRICS = ("post_reward", "post_dx", "post_energy", "fell", "upright")
# Two-sided 95% Student t, by number of seeds.
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}


def test_trials(starts=STARTS):
    """Each starting pose appears once under every condition."""
    one = Changes.fixed(starts, STEP)
    changes = one.tile(3)
    changes.payload[starts:2*starts] = PAYLOAD
    weak = np.arange(starts)
    changes.strength[2*starts + weak, weak % N_JOINTS] = STRENGTH
    pose = np.tile(weak, 3)
    neighbour = (pose + SHIFT) % starts
    same_change = neighbour + np.repeat(np.arange(3), starts) * starts
    return changes, pose, dict(same_change=same_change, no_change=neighbour)


def by_condition(result):
    return {c: {k: float(result[k][0].reshape(3, -1)[i].mean()) for k in METRICS}
            for i, c in enumerate(CONDITIONS)}


def score(params, arm, seed=20_000, starts=STARTS, task=DRAGGED):
    changes, pose, donors = test_trials(starts)
    def run(donor=None):
        return by_condition(rollout(params, arm, changes, seed, pose, donor, task=task))
    out = dict(own=run())
    if arm in ("memory", "informed_memory"):
        for name, donor in donors.items():
            out[name] = run(donor)
        out["time_constants_s"] = time_constants(params).round(3).tolist()
    return out


def interval(values):
    """Mean and 95% interval over training seeds, the unit that was replicated."""
    values = np.asarray(values, float)
    half = T95[len(values)] * values.std(ddof=1) / np.sqrt(len(values))
    return dict(mean=float(values.mean()), low=float(values.mean() - half),
                high=float(values.mean() + half), seeds=values.round(4).tolist())


def contrasts(scores, metric="post_reward"):
    def values(arm, condition, source="own"):
        return np.array([s[source][condition][metric] for s in scores[arm]])
    def changed(arm, source="own"):
        return (values(arm, "payload", source) + values(arm, "weak_joint", source)) / 2
    gain = {c: values("memory", c) - values("memoryless", c) for c in CONDITIONS}
    gain_changed = changed("memory") - changed("memoryless")
    result = dict(
        knowing_the_change=interval(changed("informed") - changed("memoryless")),
        memory_after_change=interval(gain_changed),
        memory_without_change=interval(gain["unchanged"]),
        memory_extra_after_change=interval(gain_changed - gain["unchanged"]),
        stored_change_matters=interval(changed("memory", "same_change")
                                       - changed("memory", "no_change")))
    if "informed_memory" in scores:
        result["knowing_when_it_has_memory"] = interval(changed("informed_memory")
                                                        - changed("memory"))
    return result


def plot(scores, output):
    """One dot per training seed; bars are the mean over seeds."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter
    ink, teal, orange = "#193346", "#00877b", "#cf5526"
    def after(arm, source, metric):
        return np.array([np.mean([s[source][c][metric] for c in CONDITIONS[1:]])
                         for s in scores[arm]])
    panels = [
        ("Memory does not raise the score", "Reward after the change",
         [("No memory", after("memoryless", "own", "post_reward"), teal),
          ("Memory", after("memory", "own", "post_reward"), teal),
          ("Told the\nchange", after("informed", "own", "post_reward"), teal)]),
        ("But a memory of the wrong body trips it", "Fell",
         [("Own memory", after("memory", "own", "fell"), teal),
          ("Borrowed,\nsame change", after("memory", "same_change", "fell"), teal),
          ("Borrowed,\nno change", after("memory", "no_change", "fell"), orange)])]
    fig = Figure(figsize=(10, 4.2), layout="constrained", facecolor="#f6f8f5")
    for ax, (title, label, groups) in zip(fig.subplots(1, 2), panels):
        ax.set_facecolor("#f6f8f5")
        columns = np.array([values for _, values, _ in groups])
        for seed in columns.T:
            ax.plot(range(len(groups)), seed, color="#536b78", lw=.8, alpha=.35, zorder=1)
        for i, (_, values, color) in enumerate(groups):
            ax.plot(np.full(len(values), i), values, "o", ms=8, color=color, mec="#f6f8f5",
                    mew=1.5, zorder=2)
            ax.hlines(values.mean(), i - .2, i + .2, color=ink, lw=2, zorder=3)
            text = f"{values.mean():.0%}" if label == "Fell" else f"{values.mean():.2f}"
            ax.annotate(text, (i + .23, values.mean()), va="center", color=ink,
                        bbox=dict(fc="#f6f8f5", ec="none", pad=1))
        ax.set_xticks(range(len(groups)), [name for name, _, _ in groups])
        ax.set_xlim(-.4, len(groups) - .4)
        ax.set_ylim(*((-.03, 1.03) if label == "Fell" else (0, 3.1)))
        if label == "Fell":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylabel(label)
        ax.set_title(title, loc="left", color=ink, weight="bold")
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.savefig(output, dpi=140)


QUESTIONS = [("knowing_the_change", "Being told the change\n(no memory)"),
             ("knowing_when_it_has_memory", "Being told the change\n(with memory)"),
             ("memory_after_change", "Memory, body changed"),
             ("memory_without_change", "Memory, body unchanged"),
             ("stored_change_matters", "What memory stored\nabout the change")]


def plot_answers(scores, results, output):
    """Falls by controller, then each planned comparison with its interval."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter
    ink, teal, orange, paper = "#193346", "#00897b", "#cf5526", "#f6f8f5"
    names = dict(memoryless="No\nmemory", memory="Memory", informed="Told, no\nmemory",
                 informed_memory="Told, with\nmemory")
    fig = Figure(figsize=(11, 4.4), layout="constrained", facecolor=paper)
    left, right = fig.subplots(1, 2)
    arms = [a for a in ("memoryless", "memory", "informed", "informed_memory") if a in scores]
    for i, arm in enumerate(arms):
        falls = np.array([np.mean([s["own"][c]["fell"] for c in CONDITIONS[1:]])
                          for s in scores[arm]])
        color = teal if arm.startswith("informed") else orange
        spread = np.linspace(-.12, .12, len(falls))
        left.plot(i + spread, falls, "o", ms=7, color=color, mec=paper, mew=1)
        left.hlines(falls.mean(), i - .22, i + .22, color=ink, lw=2)
        left.annotate(f"{falls.mean():.0%}", (i + .25, falls.mean()), va="center", color=ink)
    left.set_xticks(range(len(arms)), [names[a] for a in arms])
    left.set_xlim(-.4, len(arms) - .4)
    left.set_ylim(-.03, 1.03)
    left.yaxis.set_major_formatter(PercentFormatter(1))
    left.set_title("Fell in trials where the body changed", loc="left", color=ink, weight="bold")
    left.grid(axis="y", alpha=.25)
    rows = [(key, label) for key, label in QUESTIONS if key in results]
    for y, (key, _) in enumerate(reversed(rows)):
        value = results[key]
        right.plot(value["seeds"], np.full(len(value["seeds"]), y - .2), "|", color=ink, alpha=.35)
        right.hlines(y, value["low"], value["high"], color=ink, lw=2)
        right.plot(value["mean"], y, "o", ms=8, color=ink, mec=paper)
    right.axvline(0, color=ink, lw=1, ls=":")
    right.set_yticks(range(len(rows)), [label for _, label in reversed(rows)])
    right.set_ylim(-.6, len(rows) - .4)
    right.set_title("Reward gained after the change, 95% interval", loc="left", color=ink,
                    weight="bold")
    right.grid(axis="x", alpha=.25)
    for ax in (left, right):
        ax.set_facecolor(paper)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor=ink)
    fig.savefig(output, dpi=130)


def job(work):
    """Train one controller, or keep the finished one from an interrupted run."""
    study, arm, seed, generations = work
    task, _, out = STUDIES[study]
    path = out / f"{arm}-{seed}.npz"
    if path.exists():
        with np.load(path) as saved:
            if len(saved["curve"]) == generations:
                return f"{path} already trained"
    params, curve = train(arm, seed, generations, lr=LEARNING_RATE[study], task=task)
    np.savez_compressed(path, params=params, curve=curve)
    return f"{path} {np.mean(curve[-50:]):.3f}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["train", "score"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--generations", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--study", choices=list(STUDIES), default="dragged")
    args = parser.parse_args()
    task, arms, out = STUDIES[args.study]
    out.mkdir(parents=True, exist_ok=True)
    if args.action == "train":
        tasks = [(args.study, arm, seed, args.generations)
                 for seed in args.seeds for arm in arms]
        with ProcessPoolExecutor(args.jobs) as pool:
            for line in pool.map(job, tasks):
                print(line, flush=True)
    else:
        scores = {arm: [score(np.load(out / f"{arm}-{seed}.npz")["params"], arm, task=task)
                        for seed in args.seeds] for arm in arms}
        data = dict(seeds=args.seeds, starts=STARTS, change_step=STEP, payload=PAYLOAD,
                    strength=STRENGTH, contrasts={m: contrasts(scores, m) for m in METRICS},
                    scores=scores)
        if args.study == "onboard":
            reference = json.loads((STUDIES["walk"][2] / "scores.json").read_text())
            assert reference["seeds"] == args.seeds, "score the walk study on the same seeds first"
            data["sensing"] = asdict(task.sensing)
            for metric in METRICS:
                here, ideal = data["contrasts"][metric], reference["contrasts"][metric]
                here["memory_gain_over_perfect_sensing"] = interval(
                    np.subtract(here["memory_after_change"]["seeds"],
                                ideal["memory_after_change"]["seeds"]))
        (out / "scores.json").write_text(json.dumps(data, indent=2) + "\n")
        if args.study == "dragged":
            plot(scores, out / "memory.png")
        else:
            plot_answers(scores, data["contrasts"]["post_reward"], out / "answers.png")
        print(json.dumps(data["contrasts"]["post_reward"], indent=2))

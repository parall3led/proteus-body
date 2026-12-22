"""Train every arm on several seeds, then score frozen controllers in NumPy.

    python -m proteus_body.memory_study train --seeds 0 1 2 3 4 5 6 7 --jobs 2
    python -m proteus_body.memory_study score --seeds 0 1 2 3 4 5 6 7

Three questions, fixed before the study seeds were trained:

    1. Is knowing the change worth anything?   informed - memoryless
    2. Does memory help, and only after a change?   memory - memoryless
    3. Does what memory stored about the change matter?   Give each changed trial
       the hidden state of another trial that had the same change, or of one that
       had none. Both donors start from the same foreign pose, so the difference
       is the change alone.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .memory import ARMS, Changes, HORIZON, N_JOINTS, rollout, time_constants, train

OUT = Path("results/memory")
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


def score(params, arm, seed=20_000, starts=STARTS):
    changes, pose, donors = test_trials(starts)
    out = dict(own=by_condition(rollout(params, arm, changes, seed, pose)))
    if arm == "memory":
        for name, donor in donors.items():
            out[name] = by_condition(rollout(params, arm, changes, seed, pose, donor))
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
    return dict(
        knowing_the_change=interval(changed("informed") - changed("memoryless")),
        memory_after_change=interval(gain_changed),
        memory_without_change=interval(gain["unchanged"]),
        memory_extra_after_change=interval(gain_changed - gain["unchanged"]),
        stored_change_matters=interval(changed("memory", "same_change")
                                       - changed("memory", "no_change")))


def job(task):
    arm, seed, generations = task
    params, curve = train(arm, seed, generations)
    path = OUT / f"{arm}-{seed}.npz"
    np.savez_compressed(path, params=params, curve=curve)
    return f"{path} {np.mean(curve[-50:]):.3f}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["train", "score"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--generations", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "train":
        tasks = [(arm, seed, args.generations) for seed in args.seeds for arm in ARMS]
        with ProcessPoolExecutor(args.jobs) as pool:
            for line in pool.map(job, tasks):
                print(line, flush=True)
    else:
        scores = {arm: [score(np.load(OUT / f"{arm}-{seed}.npz")["params"], arm)
                        for seed in args.seeds] for arm in ARMS}
        data = dict(seeds=args.seeds, starts=STARTS, change_step=STEP, payload=PAYLOAD,
                    strength=STRENGTH, contrasts={m: contrasts(scores, m) for m in METRICS},
                    scores=scores)
        (OUT / "scores.json").write_text(json.dumps(data, indent=2) + "\n")
        print(json.dumps(data["contrasts"]["post_reward"], indent=2))

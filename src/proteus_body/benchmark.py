"""Evaluate frozen checkpoints on identical starts, without search reward shaping."""
import argparse
import json

from .evaluate import HORIZON, NOMINAL, PAYLOAD, rollout
from .train import RUNS


def benchmark(runs, seed=73921, trials=128):
    results = {}
    for name in runs:
        results[name] = {}
        for task, horizon, payload in (("short", HORIZON, 1.),
                                       ("long", 2 * HORIZON, 1.),
                                       ("loaded", 2 * HORIZON, PAYLOAD)):
            summary, _, _ = rollout(RUNS / name, NOMINAL, seed, trials, payload, horizon)
            results[name][task] = summary
    return dict(seed=seed, trials=trials, scores=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", nargs="+")
    cli.add_argument("--seed", type=int, default=73921)
    cli.add_argument("--trials", type=int, default=128)
    print(json.dumps(benchmark(**vars(cli.parse_args())), indent=2))

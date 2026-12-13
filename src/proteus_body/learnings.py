"""Derive a concise transfer comparison and append it to the run log."""
import argparse
import json

from .train import RUNS


def analyze(data):
    a, b = [data["scores"][k] for k in ("single", "randomized")]
    gap = b["held"]["distance"] - a["held"]["distance"]
    effect = "The paired swap comparison has no eligible trials in at least one group."
    if None not in (a["swap"]["delta"], b["swap"]["delta"]):
        delta = b["swap"]["delta"] - a["swap"]["delta"]
        effect = f"The difference in paired swap effect was {100*delta:+.2f} cm."
    return (f"Randomized minus single-body training gave {100*gap:+.2f} cm "
            f"on held-out bodies. {effect} "
            f"With the payload left on through step {2*data['horizon']}, "
            f"{a['extended']['fall_rate']:.1%} of single-body trials and "
            f"{b['extended']['fall_rate']:.1%} of randomized trials fell.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="main")
    run = parser.parse_args().run_id
    data = json.loads((RUNS / run / "eval.json").read_text())
    with (RUNS.parent / "learnings.md").open("a") as log:
        log.write(f"## [{run}](runs/{run}/REPORT.md) · evaluation seed {data['seed']}\n\n")
        log.write(analyze(data) + "\n\n")

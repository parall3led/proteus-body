"""Summarize paired transfer results and render training figures."""
import argparse
import json

from .learnings import analyze
from .train import RUNS
from .visualize import plot
from .replay import render


def report(path):
    data = json.loads((path / "eval.json").read_text())
    config = json.loads((path / "config.json").read_text())
    for folder in (path, path / "periodic", path / "randomized"):
        plot(folder)
        render(folder)
        render(folder / "swap")
    rows = []
    for name, result in data["scores"].items():
        for task in ("nominal", "held", "swap"):
            row = result[task]
            extra = "— | — | —"
            if task == "swap":
                time = row["recovery_steps"]
                timing = "—" if time is None else f"{time:.1f}"
                delta = "—" if row["delta"] is None else f"{100*row['delta']:+.2f}"
                extra = f"{delta} | {row['recovered']}/{row['eligible']} | {timing}"
            rows.append(f"| {name} | {task} | {100*row['distance']:+.2f} | "
                        f"{row['fall_rate']:.1%} | {row['energy']:.2f} | {extra} |")
    table = "\n".join(rows)
    text = f"""# Can the controller recover from added mass?

{analyze(data)}

![First single-body payload trial](swap/replay.gif)

The torso turns purple at 0.72 s. This first evaluation trial runs until
a fall or 2.88 s. Compare the [randomized trial](randomized/swap/replay.gif).

## Paired transfer test

| Controller | Body | Travel (cm) | Falls | Effort | Δ (cm) | Recovered | Steps |
|---|---|---:|---:|---:|---:|---:|---:|
{table}

**Hod Lipson · robotics** pairs each trial with the same initial joint perturbations.
After {data['swap_step']} commands we multiply torso mass and inertia by {data['mass_multiplier']}
without resetting state or signaling the change. Δ compares post-change travel
with the unmodified control. Travel stops at the first fall. Effort sums
squared fractions of torque capacity. A fall means torso height below 35%
of nominal leg length. The extended check leaves the same load on for a
second horizon.

**Francisco Varela · feedback** measures recovery from motion. Among those
standing at the swap, count survivors through step {data['horizon']} that
move at least 8 mm and at least 80% of their last eight pre-swap steps'
distance in an eight-step window. Steps average the first qualifying window's
end among successes only. Eight is the measurement floor (160 ms). An
immediate pass can mean the controller never slowed down appreciably.

**Joshua Tenenbaum · inference** uses {data['trials']} paired starts per
condition, evaluation seed {data['seed']}. Held is the equal-weight mean over
four unseen tuples of segment length (m), torso mass (kg), gravity (m/s²)
and friction, listed in [eval.json](eval.json) with individual results.
One training seed ({config['seed']}) cannot establish a general advantage.

## What the policy does

![Single-body checkpoint](replay.gif)

[Periodic replay](periodic/replay.gif) · [Randomized replay](randomized/replay.gif)

**Maurice Merleau-Ponty · body schema** distinguishes torso travel from
walking. Check the feet against the grid and the declining torso height.
The frozen linear policy has no memory or explicit estimate of its mass.
This experiment measures short-term robustness. To test identification,
predict the payload from recent actions and proprioception and compare
against a frozen estimate on unseen loads.

**Sergey Levine · learning** uses {config['steps']} batched commands with
{config['batch']} rows, updates every {config['update_every']} commands and
deterministic mean actions at evaluation. Randomized training redraws
lengths ±8%, masses ±12%, torque caps ±10%, gravity 9–10.6 and friction
0.65–1.2 per episode. The sinusoidal baseline has no update.

Dissent — Levine starts with requested REINFORCE despite PLAN's PPO preference.
Tenenbaum would add explicit inference before claiming adaptation.

![Single-body training](curves.png)

![Randomized training](randomized/curves.png)
"""
    (path / "REPORT.md").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="main")
    report(RUNS / parser.parse_args().run_id)

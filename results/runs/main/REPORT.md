# Can the controller recover from added mass?

Randomized minus single-body training gave -1.05 cm on held-out bodies and -0.11 cm in paired swap effect. With the payload left on through step 144, 97.7% of single-body trials and 93.8% of randomized trials fell.

![First single-body payload trial](swap/replay.gif)

The torso turns purple at 0.72 s. This first evaluation trial runs until
a fall or 2.88 s. Compare the [randomized trial](randomized/swap/replay.gif).

## Paired transfer test

| Controller | Body | Travel (cm) | Falls | Effort | Δ (cm) | Recovered | Steps |
|---|---|---:|---:|---:|---:|---:|---:|
| periodic | nominal | -8.77 | 100.0% | 62.99 | — | — | — |
| periodic | held | -8.04 | 100.0% | 63.26 | — | — | — |
| periodic | swap | -8.56 | 100.0% | 62.84 | +0.21 | 0/128 | — |
| single | nominal | +20.02 | 0.0% | 3.28 | — | — | — |
| single | held | +17.32 | 1.0% | 3.27 | — | — | — |
| single | swap | +19.55 | 0.0% | 3.28 | -0.47 | 128/128 | 8.0 |
| randomized | nominal | +19.55 | 0.0% | 2.98 | — | — | — |
| randomized | held | +16.27 | 6.8% | 2.94 | — | — | — |
| randomized | swap | +18.97 | 0.0% | 2.98 | -0.58 | 128/128 | 8.0 |

**Hod Lipson · robotics** pairs each trial with the same initial joint perturbations.
After 36 commands we multiply torso mass and inertia by 1.4
without resetting state or signaling the change. Δ compares post-change travel
with the unmodified control. Travel stops at the first fall. Effort sums
squared fractions of torque capacity. A fall means torso height below 35%
of nominal leg length. The extended check leaves the same load on for a
second horizon.

**Francisco Varela · feedback** measures recovery from motion. Among those
standing at the swap, count survivors through step 72 that
move at least 8 mm and at least 80% of their last eight pre-swap steps'
distance in an eight-step window. Steps average the first qualifying window's
end among successes only. Eight is the measurement floor (160 ms). An
immediate pass can mean the controller never slowed down appreciably.

**Joshua Tenenbaum · inference** uses 128 paired starts per
condition, evaluation seed 10007. Held is the equal-weight mean over
four unseen tuples of segment length (m), torso mass (kg), gravity (m/s²)
and friction, listed in [eval.json](eval.json) with individual results.
One training seed (7) cannot establish a general advantage.

## What the policy does

![Single-body checkpoint](replay.gif)

[Periodic replay](periodic/replay.gif) · [Randomized replay](randomized/replay.gif)

**Maurice Merleau-Ponty · body schema** distinguishes torso travel from
walking. Check the feet against the grid and the declining torso height.
The frozen linear policy has no memory or explicit estimate of its mass.
This experiment measures short-term robustness. To test identification,
predict the payload from recent actions and proprioception and compare
against a frozen estimate on unseen loads.

**Sergey Levine · learning** uses 3600 batched commands with
128 rows, updates every 72 commands and
deterministic mean actions at evaluation. Randomized training redraws
lengths ±8%, masses ±12%, torque caps ±10%, gravity 9–10.6 and friction
0.65–1.2 per episode. The sinusoidal baseline has no update.

Dissent — Levine starts with requested REINFORCE despite PLAN's PPO preference.
Tenenbaum would add explicit inference before claiming adaptation.

![Single-body training](curves.png)

![Randomized training](randomized/curves.png)

# Proteus Body · MuJoCo

Can a controller keep moving when its body changes halfway through a rollout?
MuJoCo simulates a free-floating torso, two legs and four motorized hinges.
The torso spans the lateral Y axis. X is forward and Z is up. The hips and
knees swing in the torso's sagittal plane. The body can roll, pitch, yaw
and move sideways. The original 16 policy inputs retain pitch, vertical
motion, joint state and contacts, so roll, yaw and lateral motion remain
hidden. Existing checkpoints load, but their performance can change.

[![MuJoCo studio preview](results/runs/upright/studio.png)](results/runs/upright/studio.webp)

[Watch the MAP-Elites trial at one-third speed](results/runs/upright/studio.webp)

## Quick start

```sh
python -m pip install -r requirements.txt
export PYTHONPATH=src
python -m proteus_body.studio --live
python -m proteus_body.studio --run-id upright
python -m proteus_body.gui --run-id map
```

The interactive MuJoCo viewer loops nominal trials at half speed. Drag to orbit
and scroll to zoom. On macOS use mjpython for the live viewer. The second
command exports a PNG and animated WebP under the run directory. For a
headless GPU or Mesa installation set `MUJOCO_GL=egl` before export.
The studio follows each nominal link's 3D transform. Decorative shells and
motor covers are visual only. The Matplotlib tuner retains physics sliders.

Each batch row has a separate MuJoCo model and state. Reset rebuilds geometry
from morphology. Gravity, friction, strength and payload can change mid-trial.

## Experimental policy search

The controllers share feedback weights across legs and use a 1.7 Hz clock
with opposite phases. Each generation compares candidates on matched poses.
CEM fits a diagonal Gaussian to the top fifth. MAP-Elites stores the best
observed return in each 10 cm travel by 10% survival cell and mutates pairs
of archived policies with Iso+Line variation. Archive scores depend on the
generation's starting poses. Checkpoint selection uses 32 fixed validation
starts, separate from the benchmark.

Both searches charge 0.08 per command lost to early termination. The
`--upright` variant also rewards torso height and alignment with world Z
and doubles the forward reward in the second half. These training bonuses
are excluded from evaluation. Training budgets, initial gains and objectives
vary across runs, so these results compare checkpoints from one training
seed, without isolating the effect of algorithm choice.

```sh
export PYTHONPATH=src
python -m proteus_body.train --run-id baseline-new --steps 1440 --batch 64
python -m proteus_body.search --algorithm cem --run-id cem-new --generations 25
python -m proteus_body.search --algorithm map --run-id map-new --generations 25
python -m proteus_body.search --algorithm map --upright --run-id upright-new --generations 20 --population 16 --starts 4
python -m proteus_body.benchmark rlbase cem2 map upright
python -m proteus_body.gui --run-id upright
```

The benchmark command above uses the checked-in checkpoints. Replace the
four run IDs to score newly trained controllers.

### What improved?

[Benchmark data](results/runs/upright/benchmark.json) covers 128 matched
nominal starts per controller, seed 73921. The long trial lasts 2.88 s.
The loaded variant adds 40% torso mass at 0.72 s.

| Controller | Falls at 1.44 s | Falls at 2.88 s | Loaded falls at 2.88 s | Travel in final 1.44 s, unloaded |
|---|---:|---:|---:|---:|
| REINFORCE | 51.6% | 78.1% | 81.3% | −3.10 cm |
| CEM | 78.1% | 100% | 100% | +1.52 cm |
| MAP-Elites | 4.7% | 4.7% | 4.7% | −0.03 cm |
| MAP-Elites with posture reward | 33.6% | 90.6% | 67.2% | −16.27 cm |

The height-based fall metric misses tipped poses. MAP-Elites often settles
low and barely moves after the first half. The posture reward improved
short-term survival over REINFORCE but regressed over the longer trial.
**No controller finished upright in the unloaded long trial.** Upright
requires no prior fall, at least 80% of nominal leg height and the torso's
local Z axis within 30 degrees of vertical. These runs do not establish walking.

## Historical 2D results

The figures and scores below were recorded with the previous NumPy solver.
Use a fresh run ID for 3D experiments.

![A selected simulated stepping sequence](results/runs/main/demo/replay.gif)

**Stepping demonstration.** This feedback gait was selected by parameter
search on one starting pose for visible foot lift and forward motion.
It is separate from the three benchmark controllers.

## What happened after the mass change?

![Single-body REINFORCE under added load](results/runs/main/swap/replay.gif)

At 0.72 seconds the torso turns purple and gets 40% heavier. Across 128
matched starts, both REINFORCE policies passed the earliest recovery
window. Neither sustained the movement reliably. Extending the loaded
trial to 2.88 seconds produced 97.7% falls after single-body training
and 93.8% after randomized training.

Single-body training moved the torso farther on the four held-out bodies
(17.32 cm versus 16.27 cm). The periodic baseline moved backward 8.04 cm.
The learned controllers slide and sink, so torso travel over 1.44 seconds
overstates walking ability. This run gives no clear winner for adaptation.
Neither policy maintains an estimate of its body.

[Report and comparison table](results/runs/main/REPORT.md) ·
[Raw scores](results/runs/main/eval.json) · [Run log](results/learnings.md) ·
[Research plan](PLAN.md) · [Hardware roadmap](HARDWARE.md)

## Run the benchmark in MuJoCo

After installing the requirements,
run the following commands. GIF export uses Matplotlib's PillowWriter.

```sh
export PYTHONPATH=src
python3 -m proteus_body.evaluate --run-id mujoco --seed 7 --steps 3600 --batch 128 --snapshot-every 72 --trials 128
python3 -m proteus_body.report --run-id mujoco
python3 -m proteus_body.demo --run-id mujoco
python3 -m proteus_body.learnings --run-id mujoco
```

Evaluation runs the fixed periodic baseline once, trains each learned policy
once and freezes the Gaussian means for testing. Add `--reuse` to evaluate
existing checkpoints. Report generation renders the GIFs and curves.
Learnings appends one entry each time. Choose a fresh run ID across the
commands to preserve previous artifacts.

## Train and inspect individual controllers

```sh
export PYTHONPATH=src
python3 -m proteus_body.train --policy periodic --steps 72 --run-id gait
python3 -m proteus_body.train --policy reinforce --randomized --seed 7 --steps 3600 --batch 128 --snapshot-every 72 --update-every 72 --run-id experiment
python3 -m proteus_body.visualize --run-id experiment
python3 -m proteus_body.replay --run-id experiment
python3 -m proteus_body.gui --run-id experiment
```

Omit `--randomized` for the nominal body. A step advances the whole batch
by 20 ms with eight physics substeps. Episodes reset together every 72
commands. Each CSV window sums active rewards, torso travel and normalized
squared torque per row and reports the fraction of rows that fell.
Snapshots refresh the checkpoint. Replay records a fresh nominal rollout.
Use an interactive Matplotlib backend for live sliders, policy switching,
pause and reset. The tuner allows longer trials of up to 400 commands.

## Historical 2D experiment with a weakened hip

How does an articulated walker respond when one hip loses half its strength?
Proteus simulates a torso and two jointed legs in NumPy. Four actuators control
the hips and knees at 50 Hz.

![The same walker at full strength and with a weakened left hip](results/balance.gif)

The first matched pair plays at one fifth speed. At 0.20 seconds the right
panel halves the left hip's torque limit. Both panels hold the final pose
after a fall. Blue marks the right leg.

### Does losing strength make the walker fall?

We replayed 128 randomized bodies with the same initial poses and controllers.
The sham trial leaves the actuator unchanged at the same step. All 128 bodies
per controller reached the intervention. The trial ends at 0.80 seconds.

| Controller | Falls at full strength | Falls at half strength |
|---|---:|---:|
| Passive, zero torque | 0/128 | 0/128 |
| Periodic gait | 80/128 | 42/128 |
| Joint angle feedback | 0/128 | 0/128 |

The weaker hip reduced falls during the periodic gait. Mean post-change
displacement was **−8.1 cm at full strength and −8.5 cm at half strength**.
Neither condition produced forward walking. Feedback held the body upright
over this short window. These fixed controllers measure immediate robustness.
Testing learned adaptation requires a controller with memory and a comparison
with that memory disabled.

[Paired measurements](results/paired.json) include active steps, displacement,
return and effort summed over active steps. Effort is squared normalized torque.
Body lengths, masses and strengths vary by up to 10% around their defaults.

### Run the comparison in MuJoCo

Install the requirements above. Run from the repository root.

```sh
export PYTHONPATH=src
python3 -m proteus_body.perturbation --seed 23 --batch 128 --event 10 --horizon 40 > results/paired.json
python3 -m proteus_body.balance
```

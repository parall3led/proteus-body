# Proteus Body · MuJoCo

Can a controller keep moving when its body changes halfway through a rollout?
MuJoCo simulates a free-floating torso, two legs and four motorized hinges.
The torso spans the lateral Y axis. X is forward and Z is up. The hips and
knees swing in the torso's sagittal plane. The body can roll, pitch, yaw
and move sideways. The original 16 policy inputs retain pitch, vertical
motion, joint state and contacts, so roll, yaw and lateral motion remain
hidden. Existing checkpoints load, but their performance can change.

![3D MuJoCo rollout with the original feedback controller](results/runs/mujoco/demo/replay.gif)

## Quick start

```sh
python -m pip install -r requirements.txt
export PYTHONPATH=src
python -m proteus_body.demo --run-id mujoco
python -m proteus_body.gui --run-id mujoco
```

The demo writes a GIF and XYZ trajectories to `results/runs/mujoco/demo/`.
Drag in the interactive view to rotate the camera. Each batch row has a
separate MuJoCo model and state. Reset rebuilds geometry from morphology.
Gravity, friction, actuator strength and torso payload can change during
a rollout. MuJoCo derives inertia from capsule geometry.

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

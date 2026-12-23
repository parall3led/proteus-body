# Proteus Body

Can a controller keep moving when its body changes halfway through a rollout?
[Memory did not help it](#does-memory-help-after-a-hidden-change), tested over eight seeds.

This 2D NumPy simulator gives a horizontal torso two legs, four torque
commands and 16 proprioceptive and target features. It hides the body parameters.

![Survival after the change with matched unchanged controls](results/survival/survival.png)

**With randomized training, 114 of 128 walkers stayed upright without the
extra load. Only eight did with it.** The dotted line marks the original
trial endpoint. [See the matched trials](#how-many-walkers-would-have-fallen-anyway).

![A selected simulated stepping sequence](results/runs/main/demo/replay.gif)

**Stepping demonstration.** This feedback gait was selected by parameter
search on one starting pose for visible foot lift and forward motion.
It is separate from the three benchmark controllers.

## Does memory help after a hidden change?

**No, not on this task, and the physics is part of the reason.** The default
simulator settings damp all motion so strongly that speed barely matters
([details](#the-default-physics-is-overdamped)). The study is being repeated on
corrected physics. Across eight training seeds, controllers with memory
scored about the same as controllers without it, whether or not the body changed.

![Reward by controller, and falls when memory is swapped](results/memory/memory.png)

Halfway through a 2.88 s trial the torso doubles in mass, or one joint drops to
30% strength. Nothing tells the controller. Three kinds of controller share one
architecture, training budget and set of trials:

| Controller | Reward after the change | Fell |
|---|---:|---:|
| No memory: sees the current instant only | 2.69 | 0.6% |
| Memory: leaky hidden units with learned time constants | 2.67 | 0.8% |
| No memory, but told exactly what changed | 2.47 | 0.9% |

- **Memory minus no memory: −0.02**, 95% interval −0.15 to +0.12.
- **Knowing the change was not worth anything either: −0.22**, interval −0.50 to
  +0.06. One of its eight seeds trained poorly and pulls the mean down. So this
  task cannot show adaptation: feedback on posture and joint state already copes.
- **The memory is still used.** Each trial was replayed with hidden state
  borrowed from another trial. A donor that had the same change caused 18% falls;
  a donor that had no change caused 52%. The controller relies on hidden state
  that matches its body. That is not proof that it identifies the change, since
  the hidden units also carry recent posture.

Two pilot seeds had suggested that memory helped. Eight did not. The three
comparisons were written down before the study seeds were trained, and the pilot
seeds are not included.

**The reward needed a fix first.** With the original fall threshold, 35% of
standing height, pilot controllers sank and shuffled and a heavier torso barely
mattered. Here a torso below 75% counts as a fall.

```sh
pip install -e '.[test]'
python -m proteus_body.memory_study train   # 24 controllers, about 35 min on 2 cores
python -m proteus_body.memory_study score   # rescore the checked-in controllers
```

Training uses a compiled copy of the physics loop (`fastcore.c`, built on first
use, about 12 times faster) when a C compiler is present. Scores always come
from the NumPy simulator. [All scores](results/memory/scores.json).

## What the simulator models

| Part | Model | Where |
|---|---|---|
| Body | Five rigid segments, spring joints with limits | `env.py` |
| Losses | Joint friction only (`undamped`), or drag on all motion (default) | `env.py` |
| Motors | Torque cap, torque-speed line, first-order lag | `env.py`, `sensing.py` |
| Ground | Slopes and bumps, contact along the normal, friction along the surface | `Terrain` |
| Disturbances | Torso shoves, added mass, weak joints | `env.py`, `memory.py` |
| Sensors | IMU tilt and gyro with noise and bias, quantized encoders, foot switch errors, latency. No height, speed or joint rates | `sensing.py` |

The compiled loop in `fastcore.c` covers all of the physics and is compared with
NumPy step by step. Sensor values are plausible round numbers, not measurements
of a specific part.

### The default physics is overdamped

The default settings shed 5% of every velocity each 2.5 ms substep. A falling
body tops out at 0.49 m/s, where free fall reaches 4.9 m/s in half a second, and
a shove dies out in about 50 ms. A stress test exposed it: shoves that should
have thrown the torso at 2.5 m/s knocked almost nothing over.

`env.undamped()` removes that drag. [`tests/test_physics.py`](tests/test_physics.py)
checks it against mechanics with known answers:

- A body in the air falls at *g*, whatever its motors do.
- A shove changes momentum by exactly its impulse, and the change lasts.
- A passive body never gains energy, counting energy stored in springs.
- Joints stretch under 3 cm on landing. The default stiffness gives 8 cm.
- A substep four times smaller moves the torso by less than 5 mm in a second.

**The results on this page all used the default settings**, which stay the
default so that those results still reproduce exactly. Read them as describing a
heavily damped walker. Only the feet touch the ground in either model, so what a
body does after it falls is not realistic.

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

## How many walkers would have fallen anyway?

We replayed each starting pose twice for 2.88 seconds. One trial kept the
original mass throughout. The other added 40% to the torso after 0.72 seconds.
The dotted line marks where the original short trial ended.

| Training | Fell unchanged | Fell loaded | Fell only with load |
|---|---:|---:|---:|
| Single body | 89/128 | 125/128 | 36/128 |
| Randomized | 14/128 | 120/128 | 106/128 |

Randomized training kept more walkers upright under unchanged conditions.
The extra load erased most of that advantage. Every walker that fell in
the control also fell with the load. These results describe two frozen
checkpoints from one training seed. Staying upright alone cannot establish
forward walking or adaptation.

Run `PYTHONPATH=src python3 -m proteus_body.survival` to regenerate the
[paired counts and survival curves](results/survival/pairs.json) using
the existing checkpoints.

## Reproduce the headline run

From the repository root with Python, NumPy and Matplotlib available,
run the following commands. GIF export uses Matplotlib's PillowWriter.

```sh
export PYTHONPATH=src
python3 -m proteus_body.evaluate --run-id main --seed 7 --steps 3600 --batch 128 --snapshot-every 72 --trials 128
python3 -m proteus_body.report --run-id main
python3 -m proteus_body.demo --run-id main
python3 -m proteus_body.learnings --run-id main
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

## Separate experiment with a weakened hip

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

### Reproduce the comparison

Use Python with NumPy, Matplotlib and Pillow. Run from the repository root.

```sh
export PYTHONPATH=src
python3 -m proteus_body.perturbation --seed 23 --batch 128 --event 10 --horizon 40 > results/paired.json
python3 -m proteus_body.balance
```

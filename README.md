# Proteus Body

Can a walking controller cope when its body changes mid-stride and nobody tells
it? This is a 2D two-legged walker, simulated in NumPy with an optional C core,
built to find out.

![The same weakened joint under three conditions](results/onboard/replay.gif)

Halfway through, one joint drops to 30% strength. All three walkers start from
the same pose. This trial was picked because it shows the typical difference; the
counts below cover every trial.

**What 56 trained controllers showed:**

- **Sensing decides more than anything else.** After the same changes, 1% of
  walkers fell with perfect sensing and 30% fell with onboard sensors, which
  here includes 20 ms of delay and motor lag.
- **With onboard sensors, knowing the change helps.** Being told what changed cut
  falls from 30% to 20%.
- **Memory did not work it out.** Controllers with memory did no better than
  controllers without it, so that gap is still open.
- **Delay is the cliff.** One extra 20 ms of sensor delay took falls from 1% to
  97%. Four times the sensor noise took them to 3%.

## Can memory replace being told?

Four kinds of controller share one architecture, training budget and set of
trials, over eight training seeds. Halfway through a 2.88 s trial the torso
doubles in mass or one joint drops to 30% strength. Onboard sensors here means
IMU tilt and rate, joint encoders and foot switches, with noise, bias, 20 ms of
delay and motor lag. Torso height, speed and joint rates are not measured.

| Controller | Fell, unchanged | Fell, changed | Reward after the change |
|---|---:|---:|---:|
| No memory | 1% | 30% | 4.16 |
| Memory | 12% | 42% | 3.49 |
| No memory, told the change | 0% | 20% | 4.79 |
| Memory, told the change | 0% | 22% | 4.94 |

![Falls by controller, and the planned comparisons](results/onboard/answers.png)

| Planned comparison, reward after the change | Mean | 95% interval |
|---|---:|---:|
| Told, without memory | +0.63 | +0.07 to +1.19 |
| Told, with memory | +1.45 | +0.42 to +2.49 |
| Memory | −0.68 | −1.71 to +0.36 |
| Memory's gain here less its gain with perfect sensing | −0.76 | −1.85 to +0.33 |
| Hidden state from a trial with the same change, not from one without | −0.09 | −0.17 to −0.00 |

- **The task can now detect adaptation.** Knowing the change pays off, which was
  not true in the [first study](#first-memory-study).
- **No sign that memory holds anything useful about the change.** Swapping in hidden state from
  an unchanged body was no worse than from a body with the same change.
- **One memory run never learned to walk.** It fell 98% of the time and is
  included. Without that seed the memory effect is −0.32 (−1.02 to +0.39), and
  "told, without memory" narrowly includes zero (−0.03 to +1.30).
- **With perfect sensing nothing separates the controllers.** Memory is worth
  +0.08 (−0.09 to +0.26) and being told −0.02 (−0.39 to +0.35).

The memory here is six leaky units trained by evolution strategies. A larger
recurrent network, or one trained to estimate the change directly, might close
the gap. That is the next experiment.

**How the design was fixed.** The comparisons were committed before each study was
trained. Two earlier attempts were stopped and not used: one when the
[overdamped physics](#the-default-physics-is-overdamped) came to light, one when
most controllers in every arm learned to sprint until they fell. The learning
rate was then retuned on separate seeds, judged by the memory and no-memory
controllers together. The intervals are not corrected for making several comparisons.

[Onboard scores](results/onboard/scores.json) ·
[Perfect-sensing scores](results/walk/scores.json) ·
[Study code](src/proteus_body/memory_study.py)

## Where do they break?

The trained controllers were frozen and pushed outside their training conditions,
one condition at a time, with no body change.

![Falls under shoves, slopes, bumps, delay and noise](results/stress/stress.png)

- **Delay:** trained at 20 ms. At 40 ms 97% fell. At zero delay 42% fell, so they
  are tuned to the delay rather than just tolerant of it.
- **Noise:** 3% fell at four times the trained noise and bias, 14% at eight times.
- **Ground:** 45% fell on 3 cm bumps, and 45 to 49% on slopes of 0.2 up or down.
- **Shoves:** 21% fell after 6 N s forward, 11% after 6 N s backward.

Figures are for controllers without memory. For a robot built on these policies,
measuring and matching latency would come before buying better sensors. The levels
were chosen to span easy to hopeless, so this is a map and not a test.

## What the simulator models

| Part | Model | Where |
|---|---|---|
| Body | Five rigid segments, spring joints with limits | `env.py` |
| Losses | Joint friction only (`undamped`), or drag on all motion (default) | `env.py` |
| Motors | Torque cap, torque-speed line, first-order lag | `env.py`, `sensing.py` |
| Ground | Slopes and bumps, contact along the normal, friction along the surface | `Terrain` |
| Disturbances | Torso shoves, added mass, weak joints | `env.py`, `memory.py` |
| Sensors | IMU tilt and gyro with noise and bias, quantized encoders, foot switch errors, latency. No height, speed or joint rates | `sensing.py` |

The compiled core in `fastcore.c` covers all of this and is compared with NumPy
step by step, and trial by trial for training. Sensor values are plausible round numbers, not measurements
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

The studies above use `undamped()`. The [earlier results](#earlier-results-on-the-overdamped-physics)
used the default settings, which stay the default so that those results still
reproduce exactly. Only the feet touch the ground in either model, so what a body
does after it falls is not realistic.

## Run it

```sh
pip install -e '.[test]'
python -m pytest
python -m proteus_body.memory_study score --study walk      # rescore the saved controllers
python -m proteus_body.memory_study score --study onboard
python -m proteus_body.stress
python -m proteus_body.gait --seed 5 --trial 7 --change weak_joint
```

Move the saved `.npz` files away and replace `score` with `train` to train from
scratch, about 75 minutes for all 56 on two cores. Training uses the compiled core when a C compiler is present. Scores always come from the NumPy
simulator.

## Earlier results on the overdamped physics

Everything below used the default settings, where [drag hides much of what speed
and memory are for](#the-default-physics-is-overdamped). It describes a heavily
damped walker.

### Survival after an added load

![Survival after the change with matched unchanged controls](results/survival/survival.png)

**With randomized training, 114 of 128 walkers stayed upright without the
extra load. Only eight did with it.** The dotted line marks the original
trial endpoint. [See the matched trials](#how-many-walkers-would-have-fallen-anyway).

![A selected simulated stepping sequence](results/runs/main/demo/replay.gif)

**Stepping demonstration.** This feedback gait was selected by parameter
search on one starting pose for visible foot lift and forward motion.
It is separate from the three benchmark controllers.

### First memory study

**No benefit from memory, on a task that could not have shown one.** Across eight
training seeds, controllers with memory scored about the same as controllers
without it, whether or not the body changed.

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

Run `python -m proteus_body.memory_study score` to rescore the saved controllers.
[All scores](results/memory/scores.json).

### What happened after the mass change?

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

### How many walkers would have fallen anyway?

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

### Reproduce the mass change run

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

### Train and inspect individual controllers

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

### Separate experiment with a weakened hip

How does an articulated walker respond when one hip loses half its strength?
Proteus simulates a torso and two jointed legs in NumPy. Four actuators control
the hips and knees at 50 Hz.

![The same walker at full strength and with a weakened left hip](results/balance.gif)

The first matched pair plays at one fifth speed. At 0.20 seconds the right
panel halves the left hip's torque limit. Both panels hold the final pose
after a fall. Blue marks the right leg.

#### Does losing strength make the walker fall?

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

#### Reproduce the comparison

Use Python with NumPy, Matplotlib and Pillow. Run from the repository root.

```sh
export PYTHONPATH=src
python3 -m proteus_body.perturbation --seed 23 --batch 128 --event 10 --horizon 40 > results/paired.json
python3 -m proteus_body.balance
```

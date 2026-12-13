# Proteus Body

How does an articulated walker respond when one hip loses half its strength?
Proteus simulates a torso and two jointed legs in NumPy. Four actuators control
the hips and knees at 50 Hz.

![The same walker at full strength and with a weakened left hip](results/balance.gif)

The first matched pair plays at one fifth speed. At 0.20 seconds the right
panel halves the left hip's torque limit. Both panels hold the final pose
after a fall. Blue marks the right leg.

## Does losing strength make the walker fall?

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

## Reproduce the comparison

Use Python with NumPy, Matplotlib and Pillow. Run from the repository root.

```sh
export PYTHONPATH=src
python3 -m proteus_body.perturbation --seed 23 --batch 128 --event 10 --horizon 40
python3 -m proteus_body.balance
```

## Train and inspect a controller

```sh
python3 -m proteus_body.train --policy reinforce --randomized --run-id experiment
python3 -m proteus_body.visualize --run-id experiment
python3 -m proteus_body.replay --run-id experiment
python3 -m proteus_body.gui --run-id experiment
```

The paired experiment uses fixed controllers independently of the trained
checkpoint. See [the research plan](PLAN.md) for longer-term experiments.

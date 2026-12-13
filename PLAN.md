# Curiosity Adaptive Body

## Big question

Can one learned controller discover how to move, recognize when its body or surroundings have changed, and adapt without starting over?

The project begins as locomotion in a tiny physics environment. Its long-range direction is a controller that transfers across bodies and conditions, with experiments that distinguish learning a movement skill from learning how to adapt.

## First experiment

Use a simple 2D articulated body with a torso and a small number of joints. The agent observes joint positions, velocities, contact signals, and a target direction. It chooses bounded joint torques. Reward forward progress while charging for energy and instability.

Train on one body and a few surfaces first. Then change one parameter at a time, such as leg length, mass, gravity, or friction. Compare a policy trained only on the original body, a policy trained across varied bodies, and a policy given a short adaptation period. The first milestone is a replay showing both movement and recovery after a controlled change.

## Architecture

```text
Body parameters and physics
          ↓
Proprioception and contact observations
          ↓
Controller ──→ bounded joint actions
          ↓
Physics transition and reward
          ↓
Episode metrics and replay
          ↓
Training, adaptation, and held-out body evaluation
```

Keep body definitions, physics, observations, reward, and policy interfaces separate. Start with an existing lightweight physics engine such as MuJoCo if available, with a small Python training harness. Save body parameters with each episode. Add a visual replay early because gait failures are easier to diagnose visually than from reward alone.

## Growth path

1. **Single body** — stable simulator, bounded actions, basic locomotion reward, random seeds, and replay.
2. **Body variation** — randomize mass, limb lengths, friction, and actuator strength during training; hold out combinations for evaluation.
3. **Adaptation tests** — change body parameters mid-episode and measure recovery time, energy, and distance.
4. **Memory and system identification** — allow recurrent policies or an explicit body estimate, then test which helps identify changes.
5. **New morphologies** — parameterize joint graphs and test transfer across bodies with different structures.
6. **Hardware bridge** — first use logged data or a small safe test platform. Keep simulator and hardware action limits explicit, and validate transfer progressively.
7. **General controller** — investigate policies conditioned on body descriptions or learned dynamics models, then evaluate on bodies never seen in training.

## Research questions

- Does broad training produce robust movement or merely a compromise gait?
- Can the controller detect a body change from its own action and resulting motion?
- Does an explicit estimate of body parameters help more than recurrent memory?
- How quickly can a policy recover after an unannounced change?
- Which skills transfer across bodies, and which must be relearned?

## Evaluation principles

Measure distance, energy, falls, and recovery time across many seeds. Keep held-out bodies and terrain combinations out of training. Compare against a policy trained on one body and a policy trained with domain randomization. Report failure cases and replay them. Use simulation first; any physical deployment needs conservative action bounds and a staged test setup.

## Suggested repository shape

```text
src/curiosity_body/
  morphology.py
  env.py
  observations.py
  rewards.py
  policies.py
  train.py
  evaluate.py
  replay.py
configs/
tests/
results/
```

Begin with PPO and a compact policy. Keep algorithms swappable. Once the core experiment is reliable, compare recurrent policies and model-based adaptation. The central result is transfer and recovery, rather than a single impressive gait.

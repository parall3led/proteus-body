# Proteus Body

A pure-NumPy 2D articulated-body environment for studying how a learned
controller can **discover locomotion and adapt when its body changes
mid-episode**. The physics, body parameterization, observations, reward,
and a hand-tuned periodic baseline are in place. The RL learner, training
loop, evaluation, replay, and interactive tuner are the next layer — see
"Status" below for the honest state of the repo.

> Research direction and architecture are in [`PLAN.md`](./PLAN.md).

## Status

This repo was started as part of a three-project cohort
(`primordia-ecosystem`, `argos-sensing`, `proteus-body`). The ecosystem
project is the reference template and is complete at
<https://github.com/parall3led/primordia-ecosystem>. Argos and Proteus were
started in the same session; the sensing project reached a reproducible
headline run, Proteus got through the physics layer before hitting a wall.

**What's committed:**

| Layer | File | State |
|---|---|---|
| Body parameterization | `morphology.py` | Done — `MorphologyConfig`, `BodyBatch` with randomizable limb lengths/masses/joint limits |
| 2D physics | `env.py` | Done — `BodyEnv` with semi-implicit Euler, ground contact, joint torques, fall detection |
| Proprioception | `observations.py` | Done — `build_obs(env)` returns joint pos/vel/contacts/target direction |
| Reward | `rewards.py` | Done — forward progress − energy − instability |
| Baseline policy | `policies.py` | Done — `PeriodicGaitAgent` open-loop sinusoid |
| REINFORCE learner | `policies.py` | **TODO** — the plan calls for a pure-NumPy continuous-action REINFORCE with moving-avg baseline, mirroring `primordia_ecosystem.agents.REINFORCEAgent` but with a `tanh`-squashed Gaussian head on continuous joint torques |
| Train loop | `train.py` | **TODO** — batched rollout + CSV/JSONL logging + checkpoint |
| Held-out eval | `evaluate.py` | **TODO** — held-out body params + mid-episode adaptation test (swap body params halfway, measure recovery) |
| Viz + replay | `visualize.py`, `replay.py` | **TODO** — curves.png + stick-figure GIF |
| GUI tuner | `gui.py` | **TODO** — matplotlib sliders for gravity / friction / actuator strength |
| Report | `report.py` | **TODO** — self-contained REPORT.md with embedded figures |
| Learnings log | `learnings.py` | **TODO** — analyzer + append-only cross-run log |

The component APIs on `main` don't fully line up yet (the training loop is
the glue that would surface mismatches). That glue is the next commit; the
pieces themselves are there.

## Design intent (the plan, in miniature)

See [`PLAN.md`](./PLAN.md) for the full plan. Short version:

- 2D articulated body — torso + 2 legs (hip × 2, knee × 2) → 4 actuated joints.
- Observations: joint pos, vel, contact, target direction.
- Reward: `dx_torso − α · ‖τ‖² − β · fall`.
- Baselines: periodic open-loop gait is the floor; a REINFORCE policy must
  beat it to be interesting.
- Domain randomization: train across limb lengths / masses / gravity /
  friction; evaluate on held-out body combinations.
- **Headline test — adaptation.** Mid-episode, swap body params (shorten one
  leg or halve friction). Measure fall rate, recovery time, distance delta
  vs. no-change baseline. Compare: single-body-trained vs. domain-randomized
  vs. periodic baseline.

## Repository shape

```
src/proteus_body/
  morphology.py   body params + randomization; BodyBatch
  env.py          2D batched physics with ground contact
  observations.py proprioception + target direction
  rewards.py      forward progress − energy − instability
  policies.py     BaseAgent + PeriodicGaitAgent (REINFORCE TODO)
  train.py        TODO
  evaluate.py     TODO
  visualize.py    TODO
  replay.py       TODO
  gui.py          TODO
  report.py       TODO
  learnings.py    TODO
PLAN.md           the spec
```

## Sibling projects

- **[primordia-ecosystem](https://github.com/parall3led/primordia-ecosystem)** —
  reference template for this cohort. Vectorized evolution + REINFORCE
  sharing one env, with the headline run reaching generation 29.
- **[argos-sensing](https://github.com/parall3led/argos-sensing)** — the
  other sibling; partially observed 2D nav with an EKF belief tracker and
  three interchangeable policies. Has a reproducible headline run.

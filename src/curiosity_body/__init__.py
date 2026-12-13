"""Curiosity Adaptive Body — tiny 2D articulated locomotion.

Public submodules:
    morphology    body parameters (limbs, masses, joint limits, actuator strength)
    env           vectorized 2D semi-implicit Euler physics with ground contact
    observations  proprioception + target direction
    rewards       forward progress minus energy minus falls
    policies      periodic open-loop gait baseline + continuous-action REINFORCE
    train         CLI: batched rollouts, CSV/JSONL logging, snapshots
    evaluate      CLI: held-out bodies + mid-episode adaptation test
    replay        CLI: stick-figure animated GIF of a rollout
    gui           CLI: matplotlib tuner with physics sliders
    visualize     CLI: curves.png from metrics.csv
    report        CLI: self-contained REPORT.md with embedded figures
    learnings     analyzer + results/learnings.md writer

The source of truth for defaults is the dataclasses in each module. `configs/`
is reference only.
"""

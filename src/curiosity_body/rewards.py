"""Placeholder reward module — fleshed out in a follow-up commit.

env.py calls `compute_reward`, so we provide a minimal forward-progress reward
and a fall detector here. The next commit replaces this with the full reward
spec from PLAN.md: forward - alpha*energy - beta*falls + small stay-up bonus.
"""
from __future__ import annotations

import numpy as np


def compute_reward(env, prev_x, torques):
    dx = env.pos[:, 0, 0] - prev_x
    fell = env.pos[:, 0, 1] < env.cfg.fall_height_frac * env.body.nominal_hip_height()
    active = ~env.done
    reward = np.where(active, dx, 0.0).astype(np.float32)
    info = {"dx": dx.astype(np.float32),
            "energy": np.zeros_like(dx, dtype=np.float32),
            "fell": fell,
            "active": active}
    return reward, info

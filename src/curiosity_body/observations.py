"""Placeholder observation module — fleshed out in a follow-up commit.

env.py imports `build_obs` so it needs to exist. For now we return a minimal
3-dim observation: torso height, torso theta, torso omega. The next commit
replaces this with the full 15-dim proprioceptive vector.
"""
from __future__ import annotations

import numpy as np


OBS_DIM = 3


def build_obs(env) -> np.ndarray:
    return np.stack([
        env.pos[:, 0, 1],
        env.theta[:, 0],
        env.omega[:, 0],
    ], axis=-1).astype(np.float32)

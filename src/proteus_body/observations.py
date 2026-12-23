"""Proprioceptive observations + target direction.

Observation vector per env (shape (B, OBS_DIM)):
     0  torso_height         torso center above the ground below it
     1  torso_theta          torso orientation (0 = horizontal)
     2  torso_omega          torso angular velocity
     3  torso_vx             torso linear x velocity
     4  torso_vy             torso linear y velocity
     5  left_hip_rel_angle   theta[thigh_L] - theta[torso]
     6  left_knee_rel_angle  theta[shin_L]  - theta[thigh_L]
     7  right_hip_rel_angle  theta[thigh_R] - theta[torso]
     8  right_knee_rel_angle theta[shin_R]  - theta[thigh_R]
     9  left_hip_rel_vel     omega[thigh_L] - omega[torso]
    10  left_knee_rel_vel    omega[shin_L]  - omega[thigh_L]
    11  right_hip_rel_vel    omega[thigh_R] - omega[torso]
    12  right_knee_rel_vel   omega[shin_R]  - omega[thigh_R]
    13  contact_left         1.0 if left foot in contact, else 0
    14  contact_right        1.0 if right foot in contact, else 0
    15  target_direction     constant +1.0 (move +x); kept as an obs so future
                             goal-conditioned experiments can flip the sign
                             without changing the policy architecture

Total obs_dim = 16.

Keeping target direction in the observation (even when constant) is a small
cost today and saves a schema break when we flip the sign at eval time in a
future experiment.
"""
from __future__ import annotations

import numpy as np


OBS_DIM = 16


def build_obs(env) -> np.ndarray:
    th = env.theta
    om = env.omega
    l_hip = th[:, 1] - th[:, 0]
    l_knee = th[:, 2] - th[:, 1]
    r_hip = th[:, 3] - th[:, 0]
    r_knee = th[:, 4] - th[:, 3]
    l_hip_v = om[:, 1] - om[:, 0]
    l_knee_v = om[:, 2] - om[:, 1]
    r_hip_v = om[:, 3] - om[:, 0]
    r_knee_v = om[:, 4] - om[:, 3]

    target_dir = getattr(env, "target_dir", None)
    if target_dir is None:
        target_dir = np.ones(env.B, dtype=np.float32)

    return np.stack([
        env.torso_height(),
        env.theta[:, 0],
        env.omega[:, 0],
        env.vel[:, 0, 0],
        env.vel[:, 0, 1],
        l_hip, l_knee,
        r_hip, r_knee,
        l_hip_v, l_knee_v,
        r_hip_v, r_knee_v,
        env.contact_left,
        env.contact_right,
        target_dir,
    ], axis=-1).astype(np.float32)

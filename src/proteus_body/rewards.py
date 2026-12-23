"""Reward: forward progress - alpha * energy - beta * fall_penalty + bonus.

Per PLAN.md: "forward progress while charging for energy and instability".

Signal breakdown per env per step:
    dx          = torso x displacement this step (meters)
    energy      = sum over joints of (tau / tau_cap)^2 — unitless, bounded [0, 4]
    stay_up     = small constant bonus while the body is upright (avoids a
                  degenerate policy that immediately flops to collect the fall
                  penalty once and then takes no more negative reward)
    fall        = torso dropped below fall_height_frac * nominal_hip_height

Reward formula:
    r = forward_weight * dx
        - energy_weight * energy
        + stay_up_bonus
        - fall_penalty       (only on the step the body falls)

After the episode's done flag is set, reward is zero so the batched loop can
keep ticking already-finished envs without polluting the training signal.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    forward_weight: float = 4.0
    energy_weight: float = 0.001
    fall_penalty: float = 2.0
    stay_up_bonus: float = 0.02
    # Metres per command that earn reward. None pays for any speed.
    max_paid_dx: float | None = None


def compute_reward(env, prev_x: np.ndarray, torques: np.ndarray):
    rcfg = getattr(env, "reward_cfg", None) or RewardConfig()
    cfg = env.cfg
    cur_x = env.pos[:, 0, 0]
    dx = cur_x - prev_x
    tau_norm = torques / np.maximum(env.body.torque_cap, 1e-6)
    energy = (tau_norm * tau_norm).sum(axis=1)

    nominal_h = env.body.nominal_hip_height()
    fell = env.torso_height() < cfg.fall_height_frac * nominal_h
    active = ~env.done

    paid = dx if rcfg.max_paid_dx is None else np.minimum(dx, rcfg.max_paid_dx)
    reward = (
        rcfg.forward_weight * paid
        - rcfg.energy_weight * energy
        + rcfg.stay_up_bonus
    )
    reward = np.where(fell & active, reward - rcfg.fall_penalty, reward)
    reward = np.where(active, reward, 0.0).astype(np.float32)
    info = {
        "dx": dx.astype(np.float32),
        "energy": energy.astype(np.float32),
        "fell": fell,
        "active": active,
    }
    return reward, info

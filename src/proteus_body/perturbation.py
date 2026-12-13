"""Paired actuator perturbations with an unchanged sham and passive control."""
from __future__ import annotations

import argparse
import json

import numpy as np

from .env import BodyEnv, EnvConfig
from .morphology import BodyBatch, MorphologyConfig
from .observations import build_obs
from .policies import PeriodicGaitAgent, PeriodicGaitConfig, scale_normalized_torques


def trial(policy, *, seed=23, batch=128, event=10, horizon=40, strength=0.5, frames=None):
    """Return per-body measurements, retaining falls in the post-event cohort."""
    if not (0 < event < horizon and batch > 0 and 0 <= strength <= 1):
        raise ValueError("Require positive batch, interior event and strength in [0, 1]")
    if policy not in ("passive", "periodic", "feedback"):
        raise ValueError("Unknown policy")
    rng = np.random.default_rng(seed)
    cfg = EnvConfig(episode_steps=horizon)
    body = BodyBatch.from_config(MorphologyConfig(rand_mass=.1, rand_length=.1,
                                                  rand_strength=.1), batch, rng)
    env = BodyEnv(cfg, body, rng)
    gait = PeriodicGaitAgent(PeriodicGaitConfig(dt=cfg.dt * cfg.substeps))
    obs = build_obs(env)
    totals = {key: np.zeros(batch) for key in
              ("pre_dx", "post_dx", "effort", "reward", "active_steps")}
    fell = np.zeros(batch, dtype=bool)
    if frames is not None:
        frames.append(env.segment_endpoints())
    for step in range(horizon):
        if step == event:
            totals["eligible"] = ~env.done.copy()
            body.torque_cap[:, 0] *= strength
        action = gait.act(obs, rng) if policy == "periodic" else np.zeros_like(body.torque_cap)
        if policy == "feedback":
            target = np.array([-np.pi/2, 0, -np.pi/2, 0], dtype=np.float32)
            action = np.clip(.3 * (target - obs[:, 5:9]) - .01 * obs[:, 9:13], -1, 1)
        next_obs, reward, done, info = env.step(scale_normalized_torques(action, body))
        if frames is not None:
            pose = env.segment_endpoints()
            pose[~info["active"]] = frames[-1][~info["active"]]
            frames.append(pose)
        gait.observe(obs, action, reward, done)
        obs = next_obs
        active = info["active"]
        fell |= active & info["fell"]
        totals["pre_dx" if step < event else "post_dx"][active] += info["dx"][active]
        if step >= event:
            totals["effort"][active] += info["energy"][active]
            totals["reward"][active] += reward[active]
            totals["active_steps"] += active
    totals["fell"] = fell
    return totals


def compare(policy, **kwargs):
    sham = trial(policy, strength=1., **kwargs)
    reduced = trial(policy, strength=.5, **kwargs)
    mask = sham["eligible"]
    if not (np.array_equal(mask, reduced["eligible"]) and
            np.array_equal(sham["pre_dx"], reduced["pre_dx"])):
        raise RuntimeError("Unmatched pre-event trajectories")
    result = {"pairs": len(mask), "eligible": int(mask.sum())}
    if mask.any():
        for key in ("post_dx", "effort", "reward", "active_steps", "fell"):
            a, b = sham[key][mask].astype(float), reduced[key][mask].astype(float)
            result[key] = {"sham": float(a.mean()), "half_strength": float(b.mean()),
                           "paired_delta": float((b - a).mean())}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in dict(seed=23, batch=128, event=10, horizon=40).items():
        parser.add_argument("--" + name, type=int, default=default)
    options = vars(parser.parse_args())
    print(json.dumps({"config": options, **{p: compare(p, **options)
                      for p in ("passive", "periodic", "feedback")}}, indent=2))

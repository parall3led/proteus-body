"""Synchronous batched rollouts. One step is one command per batch row."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .env import BodyEnv, EnvConfig
from .morphology import BodyBatch, MorphologyConfig
from .observations import build_obs
from .policies import (PeriodicGaitAgent, REINFORCEAgent, load_agent,
                       save_agent, scale_normalized_torques)

RUNS = Path("results/runs")
HORIZON = 72


def world(rng, batch, randomized=False):
    cfg = EnvConfig(episode_steps=HORIZON)
    morph = MorphologyConfig()
    if randomized:
        morph = MorphologyConfig(rand_length=.08, rand_mass=.12, rand_strength=.1)
        cfg.gravity = rng.uniform(9, 10.6, batch).astype(np.float32)
        cfg.friction = rng.uniform(.65, 1.2, batch).astype(np.float32)
    return BodyEnv(cfg, BodyBatch.from_config(morph, batch, rng), rng)


def advance(env, agent, obs, rng):
    actions = agent.act(obs, rng)
    new, reward, done, info = env.step(scale_normalized_torques(actions, env.body))
    agent.observe(obs, actions, reward, done)
    return new, reward, info


def record(path, seed):
    agent = load_agent(path / "policy.npz")
    rng = np.random.default_rng(seed)
    env = world(rng, 1)
    obs = build_obs(env)
    frames = [env.segment_endpoints()[0]]
    while not env.done[0]:
        obs, _, _ = advance(env, agent, obs, rng)
        frames.append(env.segment_endpoints()[0])
    np.savez_compressed(path / "replay.npz", segments=frames,
                        dt=env.cfg.dt * env.cfg.substeps, policy=agent.name)


def run(run_id, policy="reinforce", seed=7, steps=3600, batch=128,
        snapshot_every=72, randomized=False, update_every=72):
    config = locals().copy()
    if min(batch, steps, snapshot_every, update_every) < 1:
        raise ValueError("counts must be positive")
    path = RUNS / run_id
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    rng = np.random.default_rng(seed)
    agent = PeriodicGaitAgent() if policy == "periodic" else REINFORCEAgent()
    with (path / "metrics.csv").open("w") as metrics, (path / "events.jsonl").open("w") as events:
        writer = csv.writer(metrics, lineterminator="\n")
        writer.writerow(["step", "reward", "distance", "energy", "fall_rate"])
        totals = np.zeros(3)
        falls = np.zeros(batch, bool)
        for step in range(1, steps + 1):
            if (step - 1) % HORIZON == 0:
                env = world(rng, batch, randomized)
                obs = build_obs(env)
                agent.reset()
                events.write(json.dumps(dict(event="reset", step=step)) + "\n")
            obs, reward, info = advance(env, agent, obs, rng)
            active = info["active"]
            totals += [reward.mean(), (info["dx"] * active).mean(),
                       (info["energy"] * active).mean()]
            falls |= info["fell"] & active
            if step % update_every == 0 or step == steps:
                agent.update()
                if policy == "reinforce":
                    events.write(json.dumps(dict(event="update", step=step,
                                                 baseline=float(agent.baseline))) + "\n")
            if step % snapshot_every == 0 or step == steps:
                writer.writerow([step, *totals, falls.mean()])
                totals.fill(0)
                falls.fill(False)
                save_agent(agent, path / "policy.npz")
                events.write(json.dumps(dict(event="snapshot", step=step)) + "\n")
    record(path, seed)
    return path


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="main")
    for key, value in dict(seed=7, steps=3600, batch=128, snapshot_every=72,
                           update_every=72).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=value)
    return p


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--policy", choices=["periodic", "reinforce"], default="reinforce")
    cli.add_argument("--randomized", action="store_true")
    run(**vars(cli.parse_args()))

"""A selected stepping example for inspecting contacts, outside the benchmark."""
import argparse
import numpy as np

from .train import RUNS, world, build_obs
from .replay import render


def demo(root):
    # Fixed sinusoid + feedback coefficients from a seed-7 parameter search.
    # Selected for torso height, forward displacement, foot reach and lift.
    rng = np.random.default_rng(7)
    env = world(rng, 1)
    obs = build_obs(env)
    frames = [env.segment_endpoints()[0]]
    for t in range(env.cfg.episode_steps):
        phase = t * .02 * 2 * np.pi * 4.547947114773538 + 2.307438884473267
        h = .6988768995653499 * np.sin(phase)
        k = .8864277374242098 * np.sin(phase + 4.215806340774812)
        u = np.array([[h, k, -h, -k]]) + [-.2872437378500451, -.10792010473950994] * 2
        u -= .26649078100001333 * (obs[:, 5:9] + [1.57, 0, 1.57, 0]) - .013191834527496069 * obs[:, 9:13]
        obs, _, done, _ = env.step(env.body.torque_cap * u)
        frames.append(env.segment_endpoints()[0])
        if done[0]:
            break
    path = root / "demo"
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / "replay.npz", segments=frames, dt=.02, policy="Stepping demo")
    render(path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--run-id", default="main")
    demo(RUNS / cli.parse_args().run_id)

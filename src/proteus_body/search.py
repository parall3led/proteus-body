"""Train mirrored feedback with the cross-entropy method or MAP-Elites on episode returns."""
import argparse
import json

import numpy as np

from .policies import SearchAgent, save_agent
from .train import HORIZON, RUNS, advance, build_obs, record, world


def evaluate_population(weights, seed, starts, horizon=HORIZON, upright=False):
    """Use identical starting poses across candidates to reduce ranking noise."""
    rng = np.random.default_rng(seed)
    n = len(weights)
    env = world(rng, n * starts)
    env.cfg.episode_steps = horizon
    for i in range(starts, env.B):
        env.data[i].qpos[:] = env.data[i % starts].qpos
        env._sync(i)
    agent = SearchAgent(np.repeat(weights, starts, axis=0))
    obs = build_obs(env)
    returns = np.zeros(env.B)
    for step in range(horizon):
        obs, reward, info = advance(env, agent, obs, rng)
        returns += reward - .08 * (info["fell"] & info["active"]) * (horizon - env.t)
        if upright:
            # Reject low, tipped equilibria even if the legacy fall detector
            # misses them. Reward forward travel in the second half.
            up = np.array([d.xmat[1, 8] for d in env.data])
            posture = np.clip((obs[:, 0] - .35) / .23, 0, 1) * np.maximum(0, up)
            returns += info["active"] * (.12 * posture + (step >= horizon // 2) * 4 * info["dx"])
        if env.done.all():
            break
    def average(values):
        return values.reshape(n, starts).mean(axis=1)

    return average(returns), average(env.dx_from_start()), average(env.t / horizon)


class Archive:
    """MAP-Elites cells indexed by 10 cm travel and 10% survival intervals."""

    def __init__(self):
        self.cells = {}

    def insert(self, candidates, scores, distances, survival):
        for policy, reward, distance, fraction in zip(candidates, scores, distances, survival):
            cell = (int(np.floor(distance * 10)), min(9, int(fraction * 10)))
            if cell not in self.cells or reward > self.cells[cell][0]:
                self.cells[cell] = (reward, policy.copy())

    def sample(self, rng, population):
        # Iso+Line variation combines local exploration with directions
        # connecting two occupied cells. Keep an unmutated champion.
        parents = np.stack([p for _, p in self.cells.values()])
        a, b = parents[rng.integers(len(parents), size=(2, population))]
        children = a + rng.normal(0, .3, (population, 1, 1)) * (b - a)
        children += rng.normal(size=a.shape) * rng.uniform(.01, .12, (population, 1, 1))
        children[0] = max(self.cells.values(), key=lambda entry: entry[0])[1]
        return children


def train(run_id, generations=20, population=24, starts=6, seed=7, algorithm="cem", upright=False):
    config = locals().copy()
    if min(generations, starts) < 1 or population < 4:
        raise ValueError("Need positive generations and starts, and at least four candidates")
    path = RUNS / run_id
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config, indent=2))
    rng = np.random.default_rng(seed)
    mean = np.zeros((11, 2))
    std = np.full_like(mean, .32)
    best = -np.inf
    archive = Archive()
    if algorithm == "map":
        std.fill(.08)
        # Start with compliant legs by partially cancelling the PD prior.
        mean[4:6] = np.eye(2) * 1.25
        mean[6:8] = np.eye(2) * .65
    elif algorithm != "cem":
        raise ValueError("Unknown algorithm")
    with (path / "search.jsonl").open("w") as log:
        for generation in range(generations):
            if archive.cells:
                candidates = archive.sample(rng, population)
            else:
                candidates = rng.normal(mean, std, (population, *mean.shape))
                candidates[0] = mean
            scores, distances, survival = evaluate_population(
                candidates, seed + generation * 101, starts, upright=upright)
            elite = candidates[scores.argsort()[-max(2, population // 5):]]
            if algorithm == "map":
                archive.insert(candidates, scores, distances, survival)
                shortlist = elite[-2:]
            else:
                mean = elite.mean(axis=0)
                std = np.maximum(.02, .6 * std + .4 * elite.std(axis=0))
                shortlist = np.stack([mean, elite[-1]])
            validation, _, _ = evaluate_population(shortlist, seed + 100000, 32, upright=upright)
            if validation.max() > best:
                best = float(validation.max())
                save_agent(SearchAgent(shortlist[validation.argmax()], algorithm), path / "policy.npz")
            print(json.dumps(dict(generation=generation, mean_return=float(scores.mean()),
                                  occupied_cells=len(archive.cells), best_validation=best)), file=log, flush=True)
    if archive.cells:
        np.savez(path / "archive.npz", cells=list(archive.cells),
                 weights=[p for _, p in archive.cells.values()],
                 scores=[r for r, _ in archive.cells.values()])
    record(path, seed)
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-id", required=True)
    cli.add_argument("--upright", action="store_true")
    cli.add_argument("--algorithm", choices=["map", "cem"], default="cem")
    for name, default in dict(generations=20, population=24, starts=6, seed=7).items():
        cli.add_argument("--" + name, type=int, default=default)
    train(**vars(cli.parse_args()))

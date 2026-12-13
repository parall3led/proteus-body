"""Train once per regime and compare paired, frozen controllers."""
import json
import numpy as np

from .train import RUNS, HORIZON, advance, parser, run, world
from .observations import build_obs
from .policies import load_agent

# Common leg segment length, torso mass, gravity and friction.
NOMINAL = (.3, 4., 9.8, 1.)
HELD = [(.27, 4.6, 9., .75), (.33, 3.4, 10., 1.1),
        (.28, 3.6, 11., .55), (.32, 4.4, 8.5, 1.3)]
MID = HORIZON // 2
WINDOW = 8
PAYLOAD = 1.4


def rollout(path, params, seed, trials, payload=1., horizon=HORIZON, frames=None):
    rng = np.random.default_rng(seed)
    env = world(rng, trials)
    env.cfg.episode_steps = horizon
    body = env.body
    length, mass, env.cfg.gravity, env.cfg.friction = params
    for part in ("thigh", "shin"):
        getattr(body, part + "_length").fill(length)
        inertia = getattr(body, part + "_inertia")
        inertia[:] = body._rod_inertia(getattr(body, part + "_mass"), length)
    body.torso_mass.fill(mass)
    body.torso_inertia[:] = body._rod_inertia(body.torso_mass, body.torso_length)
    obs = env.reset()
    agent = load_agent(path / "policy.npz")
    dx, energy, falls = [], [], []
    if frames is not None:
        frames.append(env.segment_endpoints()[0])
    for t in range(horizon):
        if t == MID:
            body.torso_mass *= payload
            body.torso_inertia *= payload
        obs, _, info = advance(env, agent, obs, rng)
        if frames is not None and info["active"][0]:
            frames.append(env.segment_endpoints()[0])
        dx.append(info["dx"] * info["active"])
        energy.append(info["energy"] * info["active"])
        falls.append(info["fell"] & info["active"])
    up = np.array([d.xmat[1, 8] for d in env.data])
    upright = (up >= np.cos(np.pi / 6)) & (env.torso_height() >= .8 * body.nominal_hip_height())
    upright &= ~np.any(falls, axis=0)
    summary = dict(distance=float(np.sum(dx, axis=0).mean()),
                   final_upright_rate=float(upright.mean()),
                   second_half_distance=float(np.sum(dx[horizon // 2:], axis=0).mean()),
                   fall_rate=float(np.any(falls, axis=0).mean()),
                   energy=float(np.sum(energy, axis=0).mean()))
    return summary, np.asarray(dx), np.asarray(falls)


def recovery(control, changed, falls):
    """Count only sustained survivors. Exclude falls before the swap."""
    eligible = ~falls[:MID].any(axis=0)
    post = falls[MID:].any(axis=0)
    target = np.maximum(.008, .8 * control[MID-WINDOW:MID].sum(axis=0))
    times = np.full(len(target), np.inf)
    for end in range(MID + WINDOW, HORIZON + 1):
        progress = changed[end-WINDOW:end].sum(axis=0)
        ok = eligible & ~post & (progress >= target)
        times[ok] = np.minimum(times[ok], end - MID)
    finite = times[np.isfinite(times)]
    delta = (changed[MID:] - control[MID:]).sum(axis=0)
    return dict(eligible=int(eligible.sum()), recovered=len(finite),
                recovery_steps=float(finite.mean()) if len(finite) else None,
                delta=float(delta[eligible].mean()) if eligible.any() else None,
                post_fall_rate=float(post[eligible].mean()) if eligible.any() else None)


def compare(path, seed, trials):
    single, control, _ = rollout(path, NOMINAL, seed, trials)
    swap, changed, falls = rollout(path, NOMINAL, seed, trials, PAYLOAD)
    np.testing.assert_array_equal(control[:MID], changed[:MID])
    swap.update(recovery(control, changed, falls))
    held = [rollout(path, body, seed, trials)[0] for body in HELD]
    mean = {k: float(np.mean([row[k] for row in held])) for k in single}
    frames = []
    extended, _, _ = rollout(path, NOMINAL, seed, trials, PAYLOAD, 2 * HORIZON, frames)
    (path / "swap").mkdir(exist_ok=True)
    np.savez_compressed(path / "swap/replay.npz", segments=frames, dt=.02,
                        policy="Load test", swap=MID)
    return dict(extended=extended, nominal=single, held=mean, bodies=held, swap=swap)


def evaluate(run_id, reuse=False, trials=128, **kwargs):
    root = RUNS / run_id
    seed = kwargs["seed"] + 10000
    scores = {}
    for name, suffix in [("periodic", "/periodic"), ("single", ""), ("randomized", "/randomized")]:
        if not reuse:
            options = kwargs.copy()
            if name == "periodic":
                options.update(policy="periodic", steps=HORIZON)
            run(run_id + suffix, randomized=name == "randomized", **options)
        scores[name] = compare(RUNS / (run_id + suffix), seed, trials)
    data = dict(seed=seed, trials=trials, horizon=HORIZON, swap_step=MID,
                mass_multiplier=PAYLOAD, nominal=NOMINAL, held=HELD, scores=scores)
    (root / "eval.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--reuse", action="store_true")
    cli.add_argument("--trials", type=int, default=128)
    evaluate(**vars(cli.parse_args()))

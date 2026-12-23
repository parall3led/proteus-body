"""Does memory help a controller cope with a body change it is never told about?

Three controllers share one architecture, optimizer, budget and set of training
trials. They differ only in what they can know:

    memoryless  hidden units see the current observation only
    memory      the same units are leaky integrators with learned time constants
    informed    memoryless, but told exactly what changed (an upper reference)

A fourth, `informed_memory`, has both. It is used with limited sensors, where
memory can also help by filling in what is not measured.

If `informed` does not beat `memoryless`, knowing the body is worth nothing on
this task and the memory comparison cannot say anything about adaptation.

Every controller gets the same gait clock, so memory cannot win merely by
supplying a rhythm. The change comes at a random time in training.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .env import BodyEnv, EnvConfig, Terrain, undamped
from . import fastcore
from .fastcore import FastBodyEnv, library
from .morphology import BodyBatch, MorphologyConfig, N_JOINTS
from .observations import OBS_DIM, build_obs
from .policies import scale_normalized_torques
from .rewards import RewardConfig
from .sensing import IDEAL, ONBOARD, Motors, SensorConfig, Sensors

ARMS = ("memoryless", "memory", "informed")
ALL_ARMS = (*ARMS, "informed_memory")
HORIZON = 144
HIDDEN = 6
FALL_HEIGHT = .75   # stricter than the env default (.35), which rewards sinking and sliding
CLOCK_HZ = 1.7
N_CHANGE = 1 + N_JOINTS          # log payload multiplier, strength lost per joint
N_IN = OBS_DIM + 2 + N_CHANGE    # observation, clock, change (zero unless informed)
SHAPES = dict(direct=(N_JOINTS, N_IN), readout=(N_JOINTS, HIDDEN),
              encode=(HIDDEN, N_IN), leak=(HIDDEN,))
N_PARAMS = sum(int(np.prod(s)) for s in SHAPES.values())


@dataclass(frozen=True)
class Task:
    """What the controller senses, how the world moves, and what it is paid for."""
    sensing: SensorConfig = IDEAL
    physics: Callable = EnvConfig
    reward: RewardConfig = RewardConfig()


# The first study: exact state, the default drag, paid for any speed.
DRAGGED = Task()
# No drag, limited motors, and progress paid only up to 1 m/s.
PACED = RewardConfig(max_paid_dx=.02)
WALK = Task(IDEAL, undamped, PACED)
WALK_ONBOARD = Task(ONBOARD, undamped, PACED)


@dataclass
class Changes:
    """One hidden change per row, applied at the start of command `step`."""
    step: np.ndarray       # (B,)
    payload: np.ndarray    # (B,) torso mass multiplier
    strength: np.ndarray   # (B, 4) torque cap multiplier

    @classmethod
    def fixed(cls, batch, step, payload=1., joint=None, strength=1.):
        caps = np.ones((batch, N_JOINTS), np.float32)
        if joint is not None:
            caps[:, joint] = strength
        return cls(np.full(batch, step), np.full(batch, payload, np.float32), caps)

    @classmethod
    def sample(cls, batch, rng):
        """A third unchanged, a third loaded, a third with one weak joint."""
        kind = rng.integers(3, size=batch)
        payload = np.where(kind == 1, rng.uniform(1.5, 2.6, batch), 1.)
        caps = np.ones((batch, N_JOINTS), np.float32)
        weak = np.flatnonzero(kind == 2)
        caps[weak, rng.integers(N_JOINTS, size=len(weak))] = rng.uniform(.15, .5, len(weak))
        return cls(rng.integers(HORIZON // 4, HORIZON // 2 + 1, batch),
                   payload.astype(np.float32), caps)

    def tile(self, n):
        return Changes(np.tile(self.step, n), np.tile(self.payload, n),
                       np.tile(self.strength, (n, 1)))

    def features(self):
        return np.column_stack([np.log(self.payload), 1 - self.strength])


def unpack(flat):
    """Split (P, N_PARAMS) into named arrays with a leading P axis."""
    flat = np.atleast_2d(flat)
    out, at = {}, 0
    for name, shape in SHAPES.items():
        size = int(np.prod(shape))
        out[name] = flat[:, at:at + size].reshape(len(flat), *shape)
        at += size
    return out


def initial_params(rng):
    """Joint-angle feedback that stands, plus small random hidden units."""
    p = {k: np.zeros((1, *s)) for k, s in SHAPES.items()}
    for j in range(N_JOINTS):
        p["direct"][0, j, 5 + j] = -.3
        p["direct"][0, j, 9 + j] = -.2
    p["encode"][0] = .3 * rng.standard_normal(SHAPES["encode"])
    p["leak"][0] = -2.       # about 0.16 s; ignored by the memoryless arms
    return np.concatenate([p[k].ravel() for k in SHAPES])


def leak_rates(raw):
    return 1 / (1 + np.exp(-raw))


def time_constants(params, dt=.02):
    """Seconds for each hidden unit to forget 63% of its state."""
    return -dt / np.log1p(-leak_rates(unpack(params)["leak"][0]))


def inputs(obs, step, changes, informed):
    x = np.zeros((len(obs), N_IN))
    x[:, :OBS_DIM] = obs
    x[:, 0] = 5 * (obs[:, 0] - .6)
    x[:, [5, 7]] += np.pi / 2
    x[:, 2] /= 10
    x[:, 9:13] /= 20
    phase = 2 * np.pi * CLOCK_HZ * .02 * step
    x[:, OBS_DIM:OBS_DIM + 2] = np.sin(phase), np.cos(phase)
    if informed:
        x[:, -N_CHANGE:] = changes.features() * (step >= changes.step)[:, None]
    return x


def rollout(params, arm, changes, seed, starts=None, donor=None,
            trace=False, fast=False, task=DRAGGED,
            terrain=None, shove=0.):
    """Run each of P controllers on the same S trials. Results are (P, S) arrays.

    changes: S rows. starts: optional (S,) indices; trials with the same index
    get the same starting pose. donor: optional (S,) indices; from its change
    onward, trial i reads the hidden state of trial donor[i] instead of its own.
    terrain: a Terrain whose fields are numbers or (S,) arrays. shove: torso impulse
    in N s, a number or (S,), delivered at each trial's change step.
    """
    if arm not in ALL_ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    p = unpack(params)
    P, S = len(p["leak"]), len(changes.step)
    alpha = leak_rates(p["leak"])[:, None] if arm in ("memory", "informed_memory") else 1.
    every = changes.tile(P)
    rng = np.random.default_rng(seed)
    body = BodyBatch.from_config(MorphologyConfig(), P * S, rng)
    cfg = task.physics(episode_steps=HORIZON, fall_height_frac=FALL_HEIGHT)
    if terrain is not None:
        cfg.terrain = Terrain(**{k: np.tile(np.broadcast_to(v, S), P)
                                 for k, v in vars(terrain).items()})
    shove = np.tile(np.broadcast_to(shove, S), P)
    env = (FastBodyEnv if fast else BodyEnv)(cfg, body, rng)
    env.reward_cfg = task.reward
    pick = np.tile(np.arange(S) if starts is None else starts, P)
    for name in ("pos", "theta"):
        state = getattr(env, name)
        state[:] = state[:S][pick]
    told = arm.startswith("informed")
    # Noise follows the starting pose, so matched trials share sensor errors.
    sensors = Sensors(task.sensing, pick, [seed, 1])
    motors = Motors(task.sensing, P * S, env.cfg.dt * env.cfg.substeps)
    obs = sensors.read(build_obs(env))
    hidden = np.zeros((P, S, HIDDEN))
    totals = {k: np.zeros(P * S) for k in ("reward", "post_reward", "dx", "post_dx", "post_energy")}
    fell = np.zeros(P * S, bool)
    early = np.zeros(P * S, bool)
    history = []
    for t in range(HORIZON):
        now = every.step == t
        if now.any():
            body.torso_mass[now] *= every.payload[now]
            body.torso_inertia[now] *= every.payload[now]
            body.torque_cap[now] *= every.strength[now]
            env.shove(shove * now)
        x = inputs(obs, t, every, told).reshape(P, S, N_IN)
        drive = np.tanh(x @ p["encode"].transpose(0, 2, 1))
        hidden = hidden + alpha * (drive - hidden)
        seen = hidden
        if donor is not None:
            swap = t >= changes.step
            seen = np.where(swap[:, None], hidden[:, donor], hidden)
        action = np.tanh(x @ p["direct"].transpose(0, 2, 1)
                         + seen @ p["readout"].transpose(0, 2, 1)).reshape(-1, N_JOINTS)
        truth, reward, _, info = env.step(motors.drive(scale_normalized_torques(action, body)))
        obs = sensors.read(truth)
        active, post = info["active"], t >= every.step
        totals["reward"] += reward
        totals["post_reward"] += reward * post
        totals["dx"] += info["dx"] * active
        totals["post_dx"] += info["dx"] * (active & post)
        totals["post_energy"] += info["energy"] * (active & post)
        fell |= info["fell"] & active
        early |= info["fell"] & active & ~post
        if trace:
            history.append(dict(segments=env.segment_endpoints(), alive=~fell,
                                x=env.pos[:, 0, 0].copy(),
                                hidden=hidden.copy(), reward=reward))
    tilt = np.abs((env.theta[:, 0] + np.pi) % (2 * np.pi) - np.pi)
    upright = ~fell & (tilt < np.pi / 6) & (env.torso_height() > .8 * body.nominal_hip_height())
    out = {k: v.reshape(P, S) for k, v in dict(totals, fell=fell, early=early,
                                               upright=upright).items()}
    if trace:
        out["history"] = history
    return out


def fast_rewards(params, arm, changes, seed, task):
    """`rollout(...)["reward"]` from the compiled core. Needs a C compiler."""
    p = unpack(params)
    P, S = len(p["leak"]), len(changes.step)
    leak = leak_rates(p["leak"]) if arm in ("memory", "informed_memory") else np.ones_like(p["leak"])
    weights = np.concatenate([p[k].reshape(P, -1) for k in ("direct", "readout", "encode")]
                             + [leak], axis=1)
    rng = np.random.default_rng(seed)
    body = BodyBatch.from_config(MorphologyConfig(), S, rng)
    env = BodyEnv(task.physics(episode_steps=HORIZON, fall_height_frac=FALL_HEIGHT), body, rng)
    sense, pay = task.sensing, task.reward
    dt = env.cfg.dt * env.cfg.substeps
    setup = fastcore.Rollout(
        S, P, HORIZON, env.cfg.substeps, sense.delay, arm.startswith("informed"),
        sense.body_state, sense.joint_rates, Motors(sense, 1, dt).blend, sense.encoder_step,
        FALL_HEIGHT, 2 * np.pi * CLOCK_HZ * .02, pay.forward_weight, pay.energy_weight,
        pay.fall_penalty, pay.stay_up_bonus,
        np.inf if pay.max_paid_dx is None else pay.max_paid_dx)
    noise = Sensors(sense, np.arange(S), [seed, 1]).errors(HORIZON)
    return fastcore.training_rewards(setup, env, weights, changes, noise)


def train(arm, seed, generations=1000, pairs=32, starts=32, sigma=.05, lr=.05,
          task=DRAGGED):
    """Antithetic evolution strategies with rank weights and Adam.

    The trial and noise streams depend only on `seed`, so the arms start from
    the same parameters and meet the same bodies, changes and perturbations.
    """
    rng = np.random.default_rng(seed)
    theta = initial_params(rng)
    fast = library() is not None
    m, v, curve = np.zeros_like(theta), np.zeros_like(theta), []
    for g in range(1, generations + 1):
        noise = rng.standard_normal((pairs, N_PARAMS))
        changes = Changes.sample(starts, rng)
        trial_seed = int(rng.integers(2**32))
        pop = theta + sigma * np.concatenate([noise, -noise])
        score = (fast_rewards(pop, arm, changes, trial_seed, task) if fast else
                 rollout(pop, arm, changes, trial_seed, task=task)["reward"]).mean(axis=1)
        rank = np.argsort(np.argsort(score)) / (len(score) - 1) - .5
        grad = (rank[:pairs] - rank[pairs:]) @ noise / (pairs * sigma)
        m += .1 * (grad - m)
        v += .001 * (grad**2 - v)
        theta = theta + lr * (m / (1 - .9**g)) / (np.sqrt(v / (1 - .999**g)) + 1e-8)
        curve.append(float(score.mean()))
    return theta, curve

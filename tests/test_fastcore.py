"""The compiled loop must stay a copy of the NumPy physics."""
import numpy as np
import pytest

from proteus_body.env import BodyEnv, EnvConfig, Terrain, undamped
from proteus_body.fastcore import FastBodyEnv, library
from proteus_body.memory import (ALL_ARMS, DRAGGED, N_PARAMS, WALK, WALK_ONBOARD, Changes,
                                 fast_rewards, initial_params, rollout)
from proteus_body.morphology import BodyBatch, MorphologyConfig

STATE = ("pos", "vel", "theta", "omega", "contact_left", "contact_right")


@pytest.mark.skipif(library() is None, reason="needs a C compiler")
@pytest.mark.parametrize("physics", [EnvConfig, undamped])
@pytest.mark.parametrize("uneven", [False, True])
def test_compiled_step_matches_numpy_from_the_same_state(uneven, physics):
    """Compare single steps: contact makes long rollouts diverge from rounding alone."""
    B, envs = 61, []     # not a multiple of the lane width
    for kind in (BodyEnv, FastBodyEnv):
        rng = np.random.default_rng(3)
        body = BodyBatch.from_config(
            MorphologyConfig(rand_length=.1, rand_mass=.2, rand_strength=.2), B, rng)
        land = Terrain(slope=rng.uniform(-.3, .3, B), bump=rng.uniform(0, .05, B),
                       start=rng.uniform(-.5, .3, B)) if uneven else None
        cfg = physics(terrain=land, gravity=rng.uniform(8, 11, B).astype(np.float32),
                        friction=rng.uniform(.5, 1.3, B).astype(np.float32))
        envs.append(kind(cfg, body, rng))
    reference, fast = envs
    rng = np.random.default_rng(4)
    limits = contacts = 0
    for _ in range(100):
        for name in STATE:
            getattr(fast, name)[:] = getattr(reference, name)
        torque = (rng.uniform(-1, 1, (B, 4)) * 22).astype(np.float32)
        # Some commands exceed the caps and some joints outrun their motors.
        a, b = reference.step(torque), fast.step(torque)
        for name in STATE[:4]:
            off = np.abs(getattr(fast, name) - getattr(reference, name))
            # Stiff undamped joints amplify float32 rounding in a few rows: nudging
            # NumPy's own positions by one float32 step moves omega by up to 0.4.
            assert np.median(off) < 1e-4
            assert (off > .02).mean() <= (.03 if physics is undamped else 0)
        assert np.mean(reference.contact_left != fast.contact_left) <= 1 / B
        np.testing.assert_allclose(b[1], a[1], atol=5e-3)
        contacts += reference.contact_left.sum()
        knee = reference.theta[:, 2] - reference.theta[:, 1]
        limits += (knee < reference.body.knee_limit_lo).sum()
    assert contacts > 100 and limits > 10    # both branches were exercised


@pytest.mark.skipif(library() is None, reason="needs a C compiler")
@pytest.mark.parametrize("arm", ALL_ARMS)
@pytest.mark.parametrize("task", [DRAGGED, WALK, WALK_ONBOARD], ids=["dragged", "walk", "onboard"])
def test_compiled_training_trials_match_the_python_rollout(task, arm):
    """Same poses, sensor errors, changes and controller give the same rewards."""
    rng = np.random.default_rng(1)
    params = initial_params(rng) + .05 * rng.standard_normal(N_PARAMS)
    # Early changes, so they land before these untrained walkers fall.
    changes = Changes.sample(45, rng)
    changes.step[:] = rng.integers(0, 15, 45)
    expected = rollout(params, arm, changes, 5, task=task)["reward"][0]
    got = fast_rewards(params, arm, changes, 5, task)[0]
    # A few trials part ways after contact amplifies float32 rounding.
    assert np.median(np.abs(got - expected)) < 1e-3
    assert (np.abs(got - expected) > .1).mean() < .1
    assert np.ptp(expected) > .1


@pytest.mark.skipif(library() is None, reason="needs a C compiler")
def test_compiled_trials_keep_candidates_apart():
    rng = np.random.default_rng(2)
    params = initial_params(rng) + .1 * rng.standard_normal((3, N_PARAMS))
    changes = Changes.sample(20, rng)
    both = fast_rewards(params, "memory", changes, 5, WALK_ONBOARD)
    for i in range(3):
        np.testing.assert_array_equal(both[i], fast_rewards(params[i], "memory", changes, 5, WALK_ONBOARD)[0])

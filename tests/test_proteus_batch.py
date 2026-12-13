"""Regression tests for vectorized body dynamics and episode boundaries."""
import numpy as np

from proteus_body.env import BodyEnv, EnvConfig
from proteus_body.morphology import BodyBatch, MorphologyConfig


def make_env():
    rng = np.random.default_rng(42)
    body = BodyBatch.from_config(MorphologyConfig(), 4, rng)
    return BodyEnv(EnvConfig(episode_steps=3), body, rng)


def test_clipping_matches_per_body_limits():
    env, reference = make_env(), make_env()
    limits = env.body.torque_cap.copy()
    limits[::2] *= -1
    obs, reward, _, info = env.step(10 * limits)
    expected_obs, expected_reward, _, expected_info = reference.step(limits)
    np.testing.assert_allclose(env.last_torque, limits)
    np.testing.assert_allclose(obs, expected_obs)
    np.testing.assert_allclose(reward, expected_reward)
    np.testing.assert_allclose(info["energy"], expected_info["energy"])


def test_finished_rows_stay_silent_until_reset():
    env = make_env()
    env.done[1] = True
    action = np.zeros_like(env.last_torque)
    for step in range(3):
        obs, reward, done, info = env.step(action)
        if step == 0:
            np.testing.assert_array_equal(info["active"], [True, False, True, True])
        assert done[1] and reward[1] == 0
        assert np.isfinite(obs).all()
    assert done.all()
    _, reward, _, info = env.step(action)
    assert not info["active"].any()
    assert (reward == 0).all()
    env.reset()
    assert not env.done.any()
    assert (env.t == 0).all()
    assert done.all()  # Previous step results must survive reset.

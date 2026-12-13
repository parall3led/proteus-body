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


def test_free_root_and_3d_kinematics():
    env = make_env()
    assert env.models[0].nv == 10  # six free velocities plus four hinges
    points = env.segment_endpoints()
    assert points.shape == (4, 5, 2, 3)
    np.testing.assert_allclose(points[:, 0, 0], points[:, 1, 0])
    np.testing.assert_allclose(points[:, 0, 1], points[:, 3, 0])
    np.testing.assert_allclose(np.linalg.norm(points[:, 0, 0] - points[:, 0, 1], axis=1),
                               env.body.torso_length)
    env.data[0].qvel[1] = 1
    obs, *_ = env.step(np.zeros((4, 4)))
    assert env.pos[0, 0, 1] > .015
    np.testing.assert_allclose(obs[:, 0], env.pos[:, 0, 2])


def test_contact_and_payload_preserve_rollout():
    env = make_env()
    env.cfg.episode_steps = 30
    action = np.zeros((4, 4))
    for _ in range(5):
        env.step(action)
    assert env.contact_left.any() and env.contact_right.any()
    before = env.data[0].time
    inertia = env.models[0].body_inertia[1].copy()
    env.body.torso_mass[0] *= 1.5
    env.step(action)
    assert env.data[0].time > before
    np.testing.assert_allclose(env.models[0].body_inertia[1], inertia * 1.5)
    assert env.models[0].body_mass[1] == 6
    assert env.models[1].body_mass[1] == 4

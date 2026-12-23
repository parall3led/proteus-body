import numpy as np
import pytest

from proteus_body.env import BodyEnv, EnvConfig, Terrain
from proteus_body.morphology import BodyBatch, MorphologyConfig


def make(terrain=None, batch=1, **cfg):
    rng = np.random.default_rng(0)
    body = BodyBatch.from_config(MorphologyConfig(), batch, rng)
    return BodyEnv(EnvConfig(terrain=terrain, **cfg), body, rng)


def test_grade_is_the_derivative_of_height_and_the_start_is_flat():
    env = make(Terrain(slope=.1, bump=.03))
    x = np.linspace(-.5, 2, 5001, dtype=np.float64)
    height, grade = (v.astype(float) for v in env.ground(x))
    assert (height[x <= .3] == 0).all() and (grade[x <= .3] == 0).all()
    slope = np.gradient(height, x)
    smooth = np.abs(x - .3) > .002      # the slope begins at a corner
    np.testing.assert_allclose(slope[smooth], grade[smooth], atol=2e-3)


def test_flat_terrain_is_identical_to_no_terrain():
    a, b = make(batch=8), make(Terrain(), batch=8)
    torque = np.random.default_rng(1).uniform(-9, 9, (60, 8, 4))
    for command in torque:
        a.step(command), b.step(command)
    np.testing.assert_array_equal(a.pos, b.pos)


def test_contact_force_on_a_slope_has_no_friction_without_slip():
    """A foot at rest in the ground is pushed along the normal only."""
    env = make(Terrain(slope=.5, start=-10), ground_damping=0.)
    foot_x = env.segment_endpoints()[0, 2, 1, 0]
    env.pos[..., 1] += env.ground(np.array([foot_x]))[0] - env.segment_endpoints()[0, 2, 1, 1] - .01
    env.vel[:], env.omega[:] = 0, 0
    forces, moments = np.zeros((1, 5, 2)), np.zeros((1, 5))
    env._apply_ground_contact(forces, moments)
    fx, fy = forces[0, 2]
    assert fy > 0 and fx / fy == pytest.approx(-.5, rel=1e-5)
    # 1 cm of vertical overlap is less than 1 cm along the normal.
    assert np.hypot(fx, fy) == pytest.approx(6000 * .01 / np.sqrt(1.25), rel=1e-3)


def test_height_and_falls_are_measured_from_the_local_ground():
    env = make(Terrain(slope=1., start=0.))
    before = env.torso_height()[0]
    env.pos[..., 0] += 1
    env.pos[..., 1] += 1
    assert env.torso_height()[0] == pytest.approx(before, abs=1e-5)


def test_shove_adds_the_stated_momentum():
    env = make(batch=3)
    env.shove([0., 2., -2.])
    np.testing.assert_allclose(env.vel[:, 0, 0] * env.body.torso_mass, [0, 2, -2], rtol=1e-6)
    assert (env.vel[:, 1:] == 0).all()

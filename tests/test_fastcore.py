"""The compiled loop must stay a copy of the NumPy physics."""
import numpy as np
import pytest

from proteus_body.env import BodyEnv, EnvConfig, Terrain
from proteus_body.fastcore import FastBodyEnv, library
from proteus_body.morphology import BodyBatch, MorphologyConfig

STATE = ("pos", "vel", "theta", "omega", "contact_left", "contact_right")


@pytest.mark.skipif(library() is None, reason="needs a C compiler")
@pytest.mark.parametrize("uneven", [False, True])
def test_compiled_step_matches_numpy_from_the_same_state(uneven):
    """Compare single steps: contact makes long rollouts diverge from rounding alone."""
    B, envs = 61, []     # not a multiple of the lane width
    for kind in (BodyEnv, FastBodyEnv):
        rng = np.random.default_rng(3)
        body = BodyBatch.from_config(
            MorphologyConfig(rand_length=.1, rand_mass=.2, rand_strength=.2), B, rng)
        land = Terrain(slope=rng.uniform(-.3, .3, B), bump=rng.uniform(0, .05, B),
                       start=rng.uniform(-.5, .3, B)) if uneven else None
        cfg = EnvConfig(terrain=land, gravity=rng.uniform(8, 11, B).astype(np.float32),
                        friction=rng.uniform(.5, 1.3, B).astype(np.float32))
        envs.append(kind(cfg, body, rng))
    reference, fast = envs
    rng = np.random.default_rng(4)
    limits = contacts = 0
    for _ in range(100):
        for name in STATE:
            getattr(fast, name)[:] = getattr(reference, name)
        torque = (rng.uniform(-1, 1, (B, 4)) * 22).astype(np.float32)
        a, b = reference.step(torque), fast.step(torque)
        for name in STATE[:4]:
            np.testing.assert_allclose(getattr(fast, name), getattr(reference, name),
                                       rtol=2e-3, atol=2e-3)
        assert np.mean(reference.contact_left != fast.contact_left) <= 1 / B
        np.testing.assert_allclose(b[1], a[1], atol=2e-3)
        contacts += reference.contact_left.sum()
        knee = reference.theta[:, 2] - reference.theta[:, 1]
        limits += (knee < reference.body.knee_limit_lo).sum()
    assert contacts > 100 and limits > 10    # both branches were exercised

import numpy as np

from proteus_body.evaluate import recovery, HORIZON, MID
from proteus_body.policies import REINFORCEAgent, load_agent, save_agent


def test_policy_updates_and_round_trips(tmp_path):
    agent = REINFORCEAgent()
    rng = np.random.default_rng(42)
    obs = np.ones((8, 16), np.float32)
    actions = agent.act(obs, rng)
    assert np.all(np.abs(actions) <= 1)
    agent.observe(obs, actions, np.ones(8), np.ones(8, bool))
    before = agent.weights.copy()
    agent.update()
    assert agent.baseline > 0 and not agent.buffer
    assert (before[:, :4] != agent.weights[:, :4]).any()
    assert (before[:, 4:] != agent.weights[:, 4:]).any()
    path = tmp_path / "agent.npz"
    save_agent(agent, path)
    agent.deterministic = True
    np.testing.assert_array_equal(load_agent(path).act(obs, rng), agent.act(obs, rng))


def test_recovery_excludes_early_falls_and_rejects_late_falls():
    control = np.full((HORIZON, 4), .01)
    changed = control.copy()
    changed[MID:, 3] = 0
    falls = np.zeros_like(control, dtype=bool)
    falls[MID - 1, 0] = falls[-1, 1] = True
    result = recovery(control, changed, falls)
    assert result["eligible"] == 3
    assert result["recovered"] == 1
    assert result["recovery_steps"] == 8
    assert result["post_fall_rate"] == 1 / 3
    np.testing.assert_allclose(result["delta"], -.12)

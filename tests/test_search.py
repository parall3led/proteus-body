import numpy as np

from proteus_body.policies import SearchAgent, load_agent, save_agent
from proteus_body.search import Archive, evaluate_population


def test_matched_starts_and_archive():
    candidates = np.zeros((2, 11, 2))
    results = evaluate_population(candidates, seed=13, starts=3, horizon=8)
    for metric in results:
        assert metric[0] == metric[1]
    archive = Archive()
    candidates[1] = 1
    archive.insert(candidates, [2, 1], [.11, .15], [1, .95])
    assert len(archive.cells) == 1
    children = archive.sample(np.random.default_rng(1), 5)
    np.testing.assert_array_equal(children[0], candidates[0])
    assert children.shape == (5, 11, 2)


def test_search_checkpoint_and_phase_reset(tmp_path):
    rng = np.random.default_rng(0)
    agent = SearchAgent(rng.normal(size=(11, 2)), "map")
    obs = rng.normal(size=(6, 16))
    first = agent.act(obs, rng)
    assert not np.array_equal(first, agent.act(obs, rng))
    agent.reset()
    np.testing.assert_array_equal(first, agent.act(obs, rng))
    path = tmp_path / "policy.npz"
    save_agent(agent, path)
    loaded = load_agent(path)
    assert loaded.name == "map"
    np.testing.assert_array_equal(first, loaded.act(obs, rng))


def test_posture_training_bonus_and_benchmark(tmp_path):
    from proteus_body.evaluate import NOMINAL, rollout

    weights = np.zeros((1, 11, 2))
    standard = evaluate_population(weights, 7, 2, horizon=4)
    shaped = evaluate_population(weights, 7, 2, horizon=4, upright=True)
    assert shaped[0][0] > standard[0][0]
    np.testing.assert_array_equal(standard[1:], shaped[1:])
    save_agent(SearchAgent(weights[0]), tmp_path / "policy.npz")
    summary, dx, _ = rollout(tmp_path, NOMINAL, 7, 2, horizon=4)
    assert summary["final_upright_rate"] == 1
    np.testing.assert_allclose(summary["second_half_distance"], dx[2:].sum(axis=0).mean())

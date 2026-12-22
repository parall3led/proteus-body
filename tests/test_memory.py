import numpy as np
import pytest

from proteus_body.memory import (ARMS, Changes, HORIZON, N_PARAMS, initial_params, rollout,
                                 time_constants, train, unpack)
from proteus_body.memory_study import CONDITIONS, STEP, contrasts, score, test_trials as trials

PARAMS = initial_params(np.random.default_rng(1)) + .1 * np.random.default_rng(2).standard_normal(N_PARAMS)


def test_informed_controller_learns_nothing_before_the_change():
    """The only difference between the arms' inputs is the change itself."""
    changes = Changes.fixed(6, STEP, payload=2.)
    runs = {arm: rollout(PARAMS, arm, changes, 5, trace=True)["history"]
            for arm in ("memoryless", "informed")}
    same = [np.array_equal(a["segments"], b["segments"]) for a, b in zip(*runs.values())]
    assert all(same[:STEP]) and not any(same[STEP:])


def test_memory_with_instant_leak_is_the_memoryless_controller():
    fast = PARAMS.copy()
    fast[-6:] = 50.
    changes = Changes.fixed(4, STEP, joint=0, strength=.3)
    a, b = (rollout(fast, arm, changes, 5) for arm in ("memoryless", "memory"))
    np.testing.assert_allclose(a["reward"], b["reward"], rtol=1e-6)


def test_matched_trials_agree_until_the_change_and_donors_act_only_after_it():
    changes, pose, donors = trials(8)
    base = rollout(PARAMS, "memory", changes, 5, pose, trace=True)["history"]
    for t in (0, STEP - 1):
        blocks = base[t]["segments"].reshape(3, 8, -1)
        np.testing.assert_array_equal(blocks[0], blocks[1])
        np.testing.assert_array_equal(blocks[0], blocks[2])
    assert (base[STEP]["segments"][:8] != base[STEP]["segments"][8:16]).any()
    for donor in donors.values():
        assert (pose[donor] != pose).all()
        moved = rollout(PARAMS, "memory", changes, 5, pose, donor, trace=True)["history"]
        np.testing.assert_array_equal(moved[STEP-1]["segments"], base[STEP-1]["segments"])
        assert (moved[STEP]["segments"] != base[STEP]["segments"]).any()
    np.testing.assert_array_equal(changes.strength[donors["same_change"]], changes.strength)
    assert (changes.payload[donors["no_change"]] == 1).all()


def test_each_controller_in_a_batch_scores_as_it_would_alone():
    other = PARAMS[::-1].copy()
    changes = Changes.sample(5, np.random.default_rng(3))
    both = rollout(np.stack([PARAMS, other]), "memory", changes, 7)["reward"]
    np.testing.assert_allclose(both[1], rollout(other, "memory", changes, 7)["reward"][0], rtol=1e-5)


def test_training_is_repeatable_and_improves():
    a, curve = train("memory", 3, generations=12, pairs=8, starts=8)
    b, _ = train("memory", 3, generations=12, pairs=8, starts=8)
    np.testing.assert_array_equal(a, b)
    assert np.mean(curve[-3:]) > np.mean(curve[:3])


def test_time_constants_and_sampled_changes():
    flat = np.zeros(N_PARAMS)
    flat[-6:] = np.log((1 - np.exp(-.02)) / np.exp(-.02))     # decays by exp(-dt / 1 s)
    np.testing.assert_allclose(time_constants(flat), 1.)
    drawn = Changes.sample(3000, np.random.default_rng(0))
    loaded, weak = drawn.payload > 1, (drawn.strength < 1).any(axis=1)
    assert not (loaded & weak).any()
    assert .3 < loaded.mean() < .37 and .3 < weak.mean() < .37
    assert drawn.step.min() >= HORIZON // 4 and drawn.step.max() <= HORIZON // 2


def test_contrasts_take_differences_within_a_seed():
    def fake(value):
        return {c: dict(post_reward=value) for c in CONDITIONS}
    scores = {arm: [dict(own=fake(level + s), same_change=fake(s + .5), no_change=fake(s))
                    for s in (0., 10.)] for arm, level in zip(ARMS, (0., 2., 1.))}
    result = contrasts(scores)
    assert result["memory_after_change"]["mean"] == 2
    assert result["memory_after_change"]["low"] == result["memory_after_change"]["high"] == 2
    assert result["knowing_the_change"]["mean"] == 1
    assert result["memory_extra_after_change"]["mean"] == 0
    assert result["stored_change_matters"]["mean"] == .5


def test_score_covers_every_condition():
    out = score(PARAMS, "memory", starts=8)
    assert set(out["own"]) == set(out["no_change"]) == set(CONDITIONS)
    with pytest.raises(ValueError):
        rollout(PARAMS, "psychic", Changes.fixed(1, STEP), 0)

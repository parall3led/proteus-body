import numpy as np
import pytest

from proteus_body.gait import film, record
from proteus_body.memory import N_PARAMS, WALK_ONBOARD, Changes, initial_params, rollout
from proteus_body.memory_study import STEP
from proteus_body.stress import ARMS, SWEEPS, condition, measure, summarize

PARAMS = initial_params(np.random.default_rng(0)) + .1 * np.random.default_rng(1).standard_normal(N_PARAMS)


@pytest.mark.parametrize("sweep", list(SWEEPS))
def test_each_sweep_passes_through_the_training_condition(sweep):
    """At the trained level a sweep is the task itself; elsewhere it is not."""
    levels, trained, _ = SWEEPS[sweep]
    changes = Changes.fixed(6, STEP)
    base = rollout(PARAMS, "memory", changes, 3, task=WALK_ONBOARD)["dx"]
    same = rollout(PARAMS, "memory", changes, 3, **condition(sweep, trained, 6))["dx"]
    far = rollout(PARAMS, "memory", changes, 3, **condition(sweep, levels[-1], 6))["dx"]
    np.testing.assert_array_equal(base, same)
    # These short-lived walkers may fall before reaching uneven ground.
    assert sweep in ("slope", "bump", "shove") or (base != far).any()


def test_a_shove_lands_at_the_change_step():
    changes = Changes.fixed(4, 10)
    calm, hit = (rollout(PARAMS, "memory", changes, 3, trace=True, shove=s, task=WALK_ONBOARD)["history"]
                 for s in (0., 5.))
    same = [np.array_equal(a["segments"], b["segments"]) for a, b in zip(calm, hit)]
    assert all(same[:10]) and not any(same[10:14])


def test_summary_is_the_paired_difference_away_from_training():
    def seeds(*fall_rates):
        return {s: [dict(fell=[0. if x == trained else rate for x in levels]) for rate in fall_rates]
                for s, (levels, trained, _) in SWEEPS.items()}
    runs = dict(zip(ARMS, (seeds(.5, .7), seeds(.4, .6))))
    for value in summarize(runs).values():
        assert value["mean"] == pytest.approx(-.1)


def test_measure_and_film_run(tmp_path):
    out = measure(PARAMS, "memory", "delay", starts=4)
    assert len(out["fell"]) == len(SWEEPS["delay"][0])
    run = record(PARAMS, "memory", WALK_ONBOARD, "payload", 1)
    film([("Memory", *run)], "payload", tmp_path / "x.gif", stride=36)
    assert (tmp_path / "x.gif").stat().st_size > 1000

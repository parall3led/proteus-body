from proteus_body.perturbation import compare


def test_passive_control_is_insensitive_to_actuator_strength():
    result = compare("passive", batch=8)
    assert result["eligible"] == 8
    assert result["effort"]["sham"] == 0
    assert result["post_dx"]["paired_delta"] == 0


def test_perturbation_changes_gait_and_excludes_early_falls():
    result = compare("periodic", batch=16)
    assert result["post_dx"]["paired_delta"] != 0
    assert result["active_steps"]["sham"] <= 30
    assert compare("periodic", batch=16, event=39)["eligible"] < 16

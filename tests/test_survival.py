import numpy as np
import pytest
from proteus_body.survival import MID, paired


def test_paired_outcomes_exclude_early_falls_and_keep_late_falls():
    a = np.zeros((MID+3, 5), bool)
    a[0, 0] = True
    b = a.copy()
    a[MID, 1:3] = True
    b[-1, 2:4] = True
    result = paired(a, b)
    assert result["eligible"] == 4
    assert result["control"] == [.5, .5, .5]
    assert result["loaded"] == [1., 1., .5]
    for field in ("fell_only_loaded", "fell_only_control", "fell_both", "survived_both"):
        assert result[field] == 1
    b[0, 0] = False
    with pytest.raises(AssertionError):
        paired(a, b)


def test_no_survivors_before_payload():
    falls = np.ones((MID+1, 2), bool)
    assert paired(falls, falls) == {"total": 2, "eligible": 0}

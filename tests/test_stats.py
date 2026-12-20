import numpy as np
import pytest

from aiscience.analysis.stats import cliffs_delta, holm, mann_whitney_p


def test_holm_matches_hand_computed_example():
    # sorted: 0.01*4, 0.02*3, 0.03*2, 0.04*1 -> 0.04, 0.06, 0.06, 0.06 (never decreasing)
    assert holm([0.04, 0.01, 0.03, 0.02]) == pytest.approx([0.06, 0.04, 0.06, 0.06])


def test_holm_caps_at_one_and_ignores_nan():
    out = holm([0.9, float("nan"), 0.8])
    assert out[0] == out[2] == 1.0
    assert np.isnan(out[1])


def test_mann_whitney_separates_shifted_groups_only():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 100), rng.normal(0, 1, 100)
    assert mann_whitney_p(a + 1, b) < 0.001
    assert mann_whitney_p(b, b) > 0.9


def test_mann_whitney_agrees_with_cliffs_delta():
    from scipy.stats import mannwhitneyu

    a, b = [1, 2, 2, 5], [2, 3, 0]
    u = mannwhitneyu(a, b).statistic
    assert cliffs_delta(a, b) == pytest.approx(2 * u / (len(a) * len(b)) - 1)

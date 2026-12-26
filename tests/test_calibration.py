import numpy as np
import pandas as pd
import pytest

from aiscience.analysis.calibration import (
    bootstrap,
    fit_score_model,
    fit_standardiser,
    grouped_folds,
    rates,
    score,
    score_mixture_alpha,
    standardise,
    youden_threshold,
)


def test_standardise_uses_each_domains_own_baseline():
    ref = pd.DataFrame({"domain": ["a", "a", "b", "b"], "x": [0.0, 2.0, 10.0, 30.0]})
    stats = fit_standardiser(ref, ["x"])
    df = pd.DataFrame({"domain": ["a", "b"], "x": [1.0, 20.0]})
    z = standardise(df, ["x"], stats)
    assert z["x"].tolist() == pytest.approx([0.0, 0.0])  # both at their domain's mean
    df2 = pd.DataFrame({"domain": ["a"], "x": [1.0 + np.sqrt(2)]})
    assert standardise(df2, ["x"], stats)["x"].iloc[0] == pytest.approx(1.0)  # one sd


def test_standardise_treats_missing_and_constant_metrics_as_typical():
    ref = pd.DataFrame({"domain": ["a", "a"], "x": [1.0, 1.0], "y": [0.0, 2.0]})
    stats = fit_standardiser(ref, ["x", "y"])
    df = pd.DataFrame({"domain": ["a"], "x": [5.0], "y": [np.nan]})
    assert standardise(df, ["x", "y"], stats).iloc[0].tolist() == [0.0, 0.0]


def test_score_model_learns_the_direction_of_a_metric():
    z = pd.DataFrame({"m": [-1.0, -0.5, 0.0, 1.0, 1.5, 2.0]})
    model = fit_score_model(z, np.array([0, 0, 0, 1, 1, 1]))
    s = score(model, z)
    assert model.coef_[0, 0] > 0 and s[-1] > s[0]


def test_grouped_folds_keep_versions_of_one_abstract_together():
    groups = ["p1", "p1", "p2", "p2", "p3", "p4", "p4"]
    folds = grouped_folds(groups, k=2, seed=1)
    for g in set(groups):
        assert len({f for f, gg in zip(folds, groups, strict=True) if gg == g}) == 1
    assert set(folds) == {0, 1}


def test_youden_threshold_and_rates_on_separated_scores():
    human, ai = np.array([0.0, 1.0, 2.0]), np.array([3.0, 4.0, 5.0])
    t = youden_threshold(human, ai)
    assert rates(human, ai, t) == (1.0, 1.0)


def test_score_mixture_alpha_recovers_a_known_share():
    rng = np.random.default_rng(0)
    human, ai = rng.normal(0, 1, 2000), rng.normal(3, 1, 2000)
    target = np.concatenate([rng.normal(0, 1, 700), rng.normal(3, 1, 300)])
    assert score_mixture_alpha(target, human, ai) == pytest.approx(0.30, abs=0.04)
    assert score_mixture_alpha(rng.normal(0, 1, 500), human, ai) < 0.04


def test_bootstrap_ci_brackets_the_estimate():
    values = np.arange(100, dtype=float)
    lo, hi = bootstrap(values, np.mean, n_boot=300)
    assert lo < values.mean() < hi

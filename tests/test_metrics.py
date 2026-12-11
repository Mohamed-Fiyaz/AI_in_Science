import math

import numpy as np
import pytest

from aiscience.metrics import linguistic, semantic, statistical, text_features
from aiscience.metrics.statistical import tokenize


def test_tokenize_drops_digits_and_punctuation():
    assert tokenize("BERT-based models (2020) don't fail.") == [
        "bert-based",
        "models",
        "don't",
        "fail",
    ]


def test_tokenize_normalises_unicode_hyphens():
    assert tokenize("Q\u2011learning and Q-learning") == ["q-learning", "and", "q-learning"]


def test_marker_rate_counts_stem_matches_per_thousand():
    tokens = tokenize("We delve into this intricate and pivotal problem")
    assert statistical.marker_rate(tokens) == pytest.approx(1000 * 3 / 8)
    assert statistical.marker_rate(tokenize("We study a hard problem")) == 0
    assert math.isnan(statistical.marker_rate([]))


def test_marker_rate_ignores_hyphenation():
    plain = statistical.marker_rate(tokenize("an unlabeled data enhanced learner"))
    hyphen = statistical.marker_rate(tokenize("an unlabeled-data-enhanced learner"))
    assert plain > 0 and hyphen > 0


def test_mattr_bounds_and_short_text_fallback():
    assert statistical.mattr(["a", "b", "c", "d"]) == 1.0
    assert statistical.mattr(["a"] * 10) == pytest.approx(0.1)
    repetitive = ["the", "model"] * 50
    assert statistical.mattr(repetitive, window=10) == pytest.approx(0.2)
    assert statistical.mattr([f"t{i}" for i in range(100)], window=10) == pytest.approx(1.0)


def test_mtld_higher_for_more_diverse_text():
    repetitive = ["a", "b"] * 60
    diverse = [f"w{chr(97 + i % 26)}{i // 26}" for i in range(120)]
    assert statistical.mtld(diverse) > statistical.mtld(repetitive)


def test_js_divergence_identity_and_disjoint():
    assert statistical.js_divergence(["a b c"], ["a b c"]) == pytest.approx(0.0)
    assert statistical.js_divergence(["a b"], ["c d"]) == pytest.approx(1.0)


def test_passive_voice_detected():
    passive = linguistic.doc_features(linguistic.get_nlp()("The model was trained by the team."))
    active = linguistic.doc_features(linguistic.get_nlp()("The team trained the model."))
    assert passive["passive_rate"] == 1.0
    assert active["passive_rate"] == 0.0


def test_sentence_stats_and_hedges():
    doc = linguistic.get_nlp()("Results may vary. This clearly works well in practice.")
    f = linguistic.doc_features(doc)
    assert f["n_sentences"] == 2
    assert f["sent_len_mean"] == pytest.approx(4.5)
    assert f["hedge_rate"] > 0 and f["booster_rate"] > 0


def test_text_features_shape():
    df = text_features(["We propose a method. It works.", "Cells were cultured overnight."])
    assert len(df) == 2
    assert {"marker_rate", "mattr", "passive_rate", "flesch_kincaid_grade"} <= set(df.columns)


def _unit(rows):
    a = np.asarray(rows, dtype=float)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def test_dispersion_zero_for_identical_and_positive_otherwise():
    assert semantic.dispersion(_unit([[1, 0], [1, 0]])) == pytest.approx(0.0)
    assert semantic.dispersion(_unit([[1, 0], [0, 1]])) == pytest.approx(1.0)


def test_ai_direction_projection_orders_points():
    human = _unit([[1, 0], [1, 0.1]])
    ai = _unit([[0, 1], [0.1, 1]])
    proj = semantic.ai_direction_projection(_unit([[1, 0], [0.7, 0.7], [0, 1]]), human, ai)
    assert proj[0] < proj[1] < proj[2]


def test_rowwise_similarity():
    a = _unit([[1, 0], [0, 1]])
    assert semantic.rowwise_similarity(a, a) == pytest.approx([1.0, 1.0])


def test_cliffs_delta_and_bootstrap():
    from aiscience.analysis.stats import bootstrap_ci, cliffs_delta

    assert cliffs_delta([3, 4], [1, 2]) == 1.0
    assert cliffs_delta([1, 2], [1, 2]) == 0.0
    lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert lo <= 3.0 <= hi


def test_cliffs_delta_ci_brackets_the_estimate():
    from aiscience.analysis.stats import cliffs_delta, cliffs_delta_ci

    rng = np.random.default_rng(1)
    a, b = rng.normal(1, 1, 30), rng.normal(0, 1, 30)
    lo, hi = cliffs_delta_ci(a, b)
    assert -1 <= lo <= cliffs_delta(a, b) <= hi <= 1
    assert cliffs_delta_ci([1], [2]) != cliffs_delta_ci([1], [2])  # nan for n < 2

"""Metrics added for the full study (semantic, Biber, excess words, change, prevalence)."""

import numpy as np
import pandas as pd
import pytest

from aiscience.analysis.prevalence import (
    estimate_alpha,
    log_likelihoods,
    occurrence_probs,
    rogan_gladen,
)
from aiscience.metrics import change, semantic, statistical
from aiscience.metrics.linguistic import linguistic_features


def unit(*rows):
    m = np.array(rows, dtype=float)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


# ------------------------------------------------------------------ semantic


def test_split_sentences():
    text = "We study X. It works (mostly). Short. Results hold in 3 settings."
    assert semantic.split_sentences(text) == [
        "We study X.", "It works (mostly).", "Results hold in 3 settings.",
    ]  # fmt: skip


def test_local_coherence_and_spread():
    same = unit([1, 0], [1, 0], [1, 0])
    jumpy = unit([1, 0], [0, 1], [1, 0])
    assert semantic.local_coherence(same) == pytest.approx((1.0, 0.0))
    assert semantic.local_coherence(jumpy)[0] == pytest.approx(0.0)
    assert semantic.semantic_spread(same) == pytest.approx(0.0)
    assert semantic.semantic_spread(jumpy) > 0
    assert np.isnan(semantic.local_coherence(unit([1, 0]))[0])


def test_sentence_features_uses_one_row_per_text():
    def fake_embed(sents):
        return unit(*[[1.0, len(s) % 3] for s in sents])

    df = semantic.sentence_features(["One two three. Four five six.", "Only one here."], fake_embed)
    assert list(df.columns) == ["coherence", "coherence_std", "spread"]
    assert len(df) == 2 and np.isnan(df.loc[1, "coherence"])


def test_vendi_score_counts_distinct_texts():
    assert semantic.vendi_score(unit([1, 0, 0], [0, 1, 0], [0, 0, 1])) == pytest.approx(3.0)
    assert semantic.vendi_score(unit([1, 0], [1, 0], [1, 0])) == pytest.approx(1.0)
    two_clusters = unit([1, 0], [1, 0], [0, 1], [0, 1])
    assert semantic.vendi_score(two_clusters) == pytest.approx(2.0)


def test_knn_similarity():
    emb = unit([1, 0], [1, 0.1], [0, 1])
    sims = semantic.knn_similarity(emb, k=1)
    assert sims[0] == pytest.approx(sims[1]) and sims[2] < sims[0]


# ---------------------------------------------------------------- linguistic


def test_biber_features():
    df = linguistic_features(
        [
            "The model was trained on the data. Results were reported.",  # agentless passives
            "The model was trained by the authors.",  # passive with agent
            "We collected data, leaving the test set untouched.",  # participle clause
            "We use cats and dogs. It is almost done.",  # phrasal coordination, downtoner
        ]
    )
    assert df.loc[0, "agentless_passive_rate"] == 1.0
    assert df.loc[1, "agentless_passive_rate"] == 0.0
    assert df.loc[2, "participle_clause_rate"] > 0
    assert df.loc[3, "phrasal_coord_rate"] > 0 and df.loc[3, "downtoner_rate"] > 0


# --------------------------------------------------------------- statistical


def test_is_are_rate():
    assert statistical.is_are_rate(["it", "is", "and", "they", "are"]) == pytest.approx(400.0)


def test_excess_frequency_flags_a_new_word():
    years = {
        2021: ["the model works"] * 10,
        2022: ["the model works"] * 10,
        2024: ["the model works"] * 5 + ["we delve into the model"] * 5,
    }
    freq = statistical.document_frequencies(years)
    ex = statistical.excess_frequency(freq, 2024)
    assert ex.index[0] == "delve"
    assert ex.loc["delve", "delta"] > 0.3 and ex.loc["model", "delta"] == pytest.approx(0)


# -------------------------------------------------------------------- change


def test_edit_ratio_and_number_recall():
    assert change.edit_ratio("abc", "abc") == 0
    assert change.edit_ratio("abcd", "abXd") == pytest.approx(0.5)  # 1 deleted + 1 added / 4
    assert change.number_recall("n = 120, 95% CI 0.12", "n = 120, CI 0.12") == pytest.approx(2 / 3)
    assert np.isnan(change.number_recall("no numbers", "none"))


# ---------------------------------------------------------------- prevalence


def test_estimate_alpha_recovers_the_mixture_share():
    rng = np.random.default_rng(0)
    p = np.full(50, 0.2)
    q = p.copy()
    q[:10] = 0.7  # AI texts use ten words much more often
    n, true_alpha = 4000, 0.3
    is_ai = rng.random(n) < true_alpha
    x = rng.random((n, 50)) < np.where(is_ai[:, None], q, p)
    alpha = estimate_alpha(log_likelihoods(x, p), log_likelihoods(x, q))
    assert alpha == pytest.approx(true_alpha, abs=0.03)
    human_only = rng.random((2000, 50)) < p
    assert estimate_alpha(log_likelihoods(human_only, p), log_likelihoods(human_only, q)) < 0.02


def test_occurrence_probs_are_smoothed():
    x = np.array([[True, False], [True, False]])
    assert occurrence_probs(x).tolist() == [0.75, 0.25]


def test_rogan_gladen():
    # 10 % flagged, 5 % false positives, 80 % sensitivity -> about 6.7 % true prevalence
    assert rogan_gladen(0.10, 0.80, 0.95) == pytest.approx(0.05 / 0.75)
    assert rogan_gladen(0.01, 0.80, 0.95) == 0.0  # below the false-positive rate
    assert np.isnan(rogan_gladen(0.5, 0.5, 0.5))


def test_new_columns_in_text_features():
    from aiscience.metrics import text_features

    df = text_features(["It is a test. They are short sentences, leaving room."])
    assert {"is_are_rate", "participle_clause_rate", "downtoner_rate"} <= set(df.columns)
    assert isinstance(df, pd.DataFrame)

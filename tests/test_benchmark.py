"""Benchmark analysis: combining outputs, the derived word list, the direction check."""

import math

import pandas as pd
import pytest

from aiscience.analysis.benchmark import (
    combine_outputs,
    derive_markers,
    direction_agreement,
    drop_non_answers,
)
from aiscience.analysis.stats import wilcoxon_p
from aiscience.metrics.statistical import named_stems, tokenize, word_rate


def test_named_stems_finds_only_the_stems_a_text_mentions():
    prompt = "Do not use words such as delve, notably or data-enhanced; keep it clear."
    assert named_stems(prompt, ("delv", "notabl", "enhanc", "realm")) == (
        "delv",
        "notabl",
        "enhanc",
    )


def test_word_rate_matches_whole_words_only():
    tokens = tokenize("Furthermore the user used it; furthermore uses.")
    assert word_rate(tokens, {"furthermore", "use"}) == pytest.approx(1000 * 2 / len(tokens))


def test_wilcoxon_handles_no_change_and_missing_values():
    assert wilcoxon_p([1, 2, 3], [1, 2, 3]) == 1.0
    assert math.isnan(wilcoxon_p([float("nan")], [1.0]))
    assert wilcoxon_p(range(10, 30), range(20)) < 0.001


def test_combine_outputs_keeps_the_newest_success():
    rows = [
        {"orig_id": "a", "condition": "rewrite", "model": "m", "text": "old",
         "timestamp": "2026-01-01", "error": None},
        {"orig_id": "a", "condition": "rewrite", "model": "m", "text": "new",
         "timestamp": "2026-01-02", "error": None},
        {"orig_id": "a", "condition": "rewrite", "model": "m", "text": None,
         "timestamp": "2026-01-03", "error": "timeout"},
        {"orig_id": "b", "condition": "rewrite", "model": "m", "text": "  ",
         "timestamp": "2026-01-01", "error": None},
    ]  # fmt: skip
    out = combine_outputs([pd.DataFrame(rows[:2]), pd.DataFrame(rows[2:])])
    assert out[["orig_id", "text"]].values.tolist() == [["a", "new"]]


def test_derive_markers_needs_several_models_and_skips_prompt_words():
    human = ["the model works well here"] * 10
    # every model adds "furthermore"; only model a adds "tapestry"; all add "polished"
    ai = {m: ["furthermore the model works well polished"] * 10 for m in "abc"}
    ai["a"] = [t + " tapestry" for t in ai["a"]]
    words = derive_markers(human, ai, exclude={"polished"})["word"].tolist()
    assert words == ["furthermore"]


def test_direction_agreement_counts_models_with_the_same_sign():
    assert direction_agreement(pd.Series([0.2, -0.1, 0.4, float("nan")]), 0.3) == (2, 3)


def test_drop_non_answers_sets_aside_comments_instead_of_texts():
    originals = {"a": " ".join(["word"] * 100)}
    out = pd.DataFrame(
        {"orig_id": ["a", "a", "a"], "text": ["No errors.", " ".join(["w"] * 35), "x " * 100]}
    )
    kept, dropped = drop_non_answers(out, originals)
    assert dropped["text"].tolist() == ["No errors."]
    assert len(kept) == 2

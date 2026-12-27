"""Combining benchmark outputs and deriving an AI word list from them.

The benchmark (RQ2) writes one JSONL file per model run. :func:`combine_outputs` merges
them into one clean table; :func:`derive_markers` finds the words that the AI versions
use far more often than the human originals, as a data-driven complement to the fixed
marker list (docs/metrics.md §1).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from aiscience.metrics.statistical import tokenize


def combine_outputs(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """One successful output per (abstract, condition, model), the most recent one.

    Failed calls (an ``error`` or an empty text) are dropped: the runner retries them,
    so a later record may hold the success. The same output can appear in more than
    one file (e.g. a test run and the full run); the newest timestamp wins.
    """
    df = pd.concat(list(frames), ignore_index=True)
    ok = df["text"].notna() & df["text"].astype(str).str.strip().ne("")
    if "error" in df:
        ok &= df["error"].isna()
    keys = ["orig_id", "condition", "model"]
    return (
        df[ok]
        .sort_values("timestamp")
        .drop_duplicates(keys, keep="last")
        .sort_values(keys)
        .reset_index(drop=True)
    )


def drop_non_answers(
    outputs: pd.DataFrame, originals: Mapping[str, str], min_ratio: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split outputs into real versions of the abstract and non-answers.

    A model sometimes replies with a comment instead of the text (e.g. "No errors."
    for a proofread). Such a reply is not a version of the abstract, and its metrics
    would be meaningless, so outputs shorter than ``min_ratio`` times their original
    (in words) are set aside. The shortest real versions in the benchmark are about a
    third of the original's length. Returns ``(kept, dropped)``.
    """
    n_words = outputs["text"].str.split().str.len()
    n_orig = outputs["orig_id"].map(lambda i: len(originals[i].split()))
    bad = n_words < min_ratio * n_orig
    return outputs[~bad].reset_index(drop=True), outputs[bad].reset_index(drop=True)


def _doc_freq(texts: Sequence[str], min_len: int) -> tuple[Counter, int]:
    """In how many texts each word occurs (alphabetic words of ``min_len``+ letters)."""
    counts = Counter(
        w for t in texts for w in set(tokenize(t)) if len(w) >= min_len and w.isalpha()
    )
    return counts, len(texts)


def derive_markers(
    human: Sequence[str],
    ai_by_model: Mapping[str, Sequence[str]],
    exclude: Iterable[str] = (),
    min_share: float = 0.05,
    min_ratio: float = 2.0,
    model_ratio: float = 1.5,
    min_models: int = 3,
    min_len: int = 4,
) -> pd.DataFrame:
    """Words the AI versions use much more often than the human originals.

    The AI texts are rewrites and new versions of the *same* abstracts, so topic words
    occur in both and cancel out; what remains is wording. For each word the share of
    texts containing it is smoothed as (a + 1) / (n + 1) (Kobak et al. 2025). A word
    is kept if, pooled over all models, it occurs in at least ``min_share`` of the AI
    texts and ``min_ratio`` times as often as in the originals, and if at least
    ``min_models`` models (all, if fewer) each use it ``model_ratio`` times as often.
    The last rule drops one model's quirks. Words in ``exclude`` (e.g. words of the
    prompts, which models echo) are dropped.

    Returns one row per kept word, sorted by ratio, with the pooled shares, the ratio
    and the number of models that favour it.
    """
    h_counts, n_h = _doc_freq(human, min_len)
    per_model = {m: _doc_freq(texts, min_len) for m, texts in ai_by_model.items()}
    pooled = Counter()
    for counts, _ in per_model.values():
        pooled.update(counts)
    n_ai = sum(n for _, n in per_model.values())
    need = min(min_models, len(per_model))
    exclude = {w.lower() for w in exclude}

    def share(counts: Counter, n: int, w: str) -> float:
        return (counts[w] + 1) / (n + 1)

    rows = []
    for w in pooled:
        if w in exclude:
            continue
        p_ai, p_h = share(pooled, n_ai, w), share(h_counts, n_h, w)
        if p_ai < min_share or p_ai / p_h < min_ratio:
            continue
        favour = sum(share(c, n, w) / p_h >= model_ratio for c, n in per_model.values())
        if favour >= need:
            rows.append(
                {"word": w, "share_human": p_h, "share_ai": p_ai,
                 "ratio": p_ai / p_h, "n_models": favour}
            )  # fmt: skip
    cols = ["word", "share_human", "share_ai", "ratio", "n_models"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["ratio", "word"], ascending=[False, True]).reset_index(drop=True)


def direction_agreement(changes: pd.Series, reference: float) -> tuple[int, int]:
    """How many models move a metric in the same direction as ``reference``.

    ``changes`` holds one mean change (output minus original) per model; ``reference``
    is the sign-carrying effect seen in the real papers (RQ1). Returns (agree, total).
    """
    valid = changes.dropna()
    return int((np.sign(valid) == np.sign(reference)).sum()), len(valid)

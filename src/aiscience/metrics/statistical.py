"""Statistical (lexical-distribution) metrics. See docs/metrics.md §1."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

_TOKEN_RE = re.compile(r"[a-z]+(?:['-][a-z]+)*")

#: Frozen v0 list of LLM-associated word stems (prefix match on lower-cased tokens).
#: Compiled from words reported as over-represented in post-ChatGPT scientific
#: text (Kobak et al. 2025; Liang et al. 2024; Geng & Trotta 2025). Do not edit
#: without bumping MARKER_LIST_VERSION: results must stay comparable across runs.
MARKER_LIST_VERSION = "v0"
MARKER_STEMS = (
    "delv", "showcas", "underscor", "intricat", "pivotal", "notabl",
    "meticulous", "commendabl", "groundbreaking", "seamless", "multifaceted",
    "nuanc", "realm", "tapestr", "unveil", "elucidat", "garner", "bolster",
    "foster", "leverag", "harness", "paramount", "noteworth", "invaluable",
    "intriguing", "comprehensive", "crucial", "enhanc", "streamlin", "holistic",
    "endeavo", "unparalleled", "unprecedented", "versatil", "transformative",
    "insightful",
)  # fmt: skip
# Deliberately excluded: topic words that are common in CS/biomed regardless of AI
# use, e.g. "navigat" (robot navigation) and "landscape" (loss/fitness landscape).


# Unicode hyphens/apostrophes some LLMs emit (e.g. U+2011 in "Q\u2011learning") -> ASCII,
# so typography does not change token counts.
_NORMALISE = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2019": "'"})


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens (letters, inner hyphens/apostrophes; digits dropped)."""
    return _TOKEN_RE.findall(text.lower().translate(_NORMALISE))


def marker_rate(tokens: list[str], stems: Iterable[str] = MARKER_STEMS) -> float:
    """Occurrences of marker-word stems per 1,000 tokens.

    Each part of a hyphenated compound is matched on its own, so that hyphenating
    "data enhanced" to "data-enhanced" (a typical proofreading edit) keeps the hit.
    """
    if not tokens:
        return float("nan")
    stems = tuple(stems)
    hits = sum(1 for t in tokens for part in t.split("-") if part.startswith(stems))
    return 1000.0 * hits / len(tokens)


def mattr(tokens: list[str], window: int = 50) -> float:
    """Moving-average type-token ratio (Covington & McFall 2010).

    Falls back to plain TTR for texts shorter than the window.
    """
    if not tokens:
        return float("nan")
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    counts = Counter(tokens[:window])
    total = len(counts)
    for i in range(window, len(tokens)):
        new, old = tokens[i], tokens[i - window]
        counts[new] += 1
        counts[old] -= 1
        if counts[old] == 0:
            del counts[old]
        total += len(counts)
    return total / (len(tokens) - window + 1) / window


def _mtld_pass(tokens: list[str], threshold: float) -> float:
    factors, types, count = 0.0, set(), 0
    for tok in tokens:
        types.add(tok)
        count += 1
        if len(types) / count <= threshold:
            factors += 1
            types, count = set(), 0
    if count:  # partial factor for the remainder
        ttr = len(types) / count
        factors += (1 - ttr) / (1 - threshold)
    return len(tokens) / factors if factors else float(len(tokens))


def mtld(tokens: list[str], threshold: float = 0.72) -> float:
    """Measure of Textual Lexical Diversity (McCarthy & Jarvis 2010), bidirectional mean."""
    if not tokens:
        return float("nan")
    return (_mtld_pass(tokens, threshold) + _mtld_pass(tokens[::-1], threshold)) / 2


def js_divergence(texts_a: Iterable[str], texts_b: Iterable[str]) -> float:
    """Jensen–Shannon divergence (base 2, in [0, 1]) between two groups' unigram distributions."""
    ca = Counter(t for text in texts_a for t in tokenize(text))
    cb = Counter(t for text in texts_b for t in tokenize(text))
    vocab = sorted(ca.keys() | cb.keys())
    if not vocab:
        return float("nan")
    p = np.array([ca[w] for w in vocab], dtype=float)
    q = np.array([cb[w] for w in vocab], dtype=float)
    return float(jensenshannon(p / p.sum(), q / q.sum(), base=2) ** 2)


def named_stems(text: str, stems: Iterable[str] = MARKER_STEMS) -> tuple[str, ...]:
    """The stems that some word of ``text`` matches (e.g. the words a prompt names).

    Splits a marker list into the stems a prompt told the model to avoid and the rest,
    so a drop in the named stems is not mistaken for evidence (it was requested).
    """
    parts = {part for tok in tokenize(text) for part in tok.split("-")}
    return tuple(s for s in stems if any(p.startswith(s) for p in parts))


def word_rate(tokens: list[str], words: Iterable[str]) -> float:
    """Occurrences of the given whole words per 1,000 tokens (exact match, no prefixes).

    For data-derived word lists, whose entries are word forms rather than stems.
    """
    if not tokens:
        return float("nan")
    words = set(words)
    return 1000.0 * sum(t in words for t in tokens) / len(tokens)


def is_are_rate(tokens: list[str]) -> float:
    """Occurrences of "is" and "are" per 1,000 tokens.

    Geng & Trotta (2024, 2025): LLM-edited text uses fewer plain copulas, and this
    common-word signal kept falling in arXiv abstracts after authors began avoiding
    the publicised marker words, so it is harder to game than a marker list.
    """
    if not tokens:
        return float("nan")
    return 1000.0 * sum(t in ("is", "are") for t in tokens) / len(tokens)


def document_frequencies(texts_by_year: dict[int, Sequence[str]], min_len: int = 4) -> pd.DataFrame:
    """Share of texts per year that contain each word: a words x years table.

    Binary occurrence per text, smoothed as (a + 1) / (b + 1), as in Kobak et al.
    (2025). Only words of at least ``min_len`` letters are kept.
    """
    counts = {}
    for year, texts in texts_by_year.items():
        c = Counter(w for t in texts for w in set(tokenize(t)) if len(w) >= min_len and w.isalpha())
        counts[year] = (c, len(texts))
    vocab = sorted(set().union(*(c.keys() for c, _ in counts.values())))
    return pd.DataFrame(
        {y: [(c[w] + 1) / (b + 1) for w in vocab] for y, (c, b) in counts.items()}, index=vocab
    )


def excess_frequency(freq: pd.DataFrame, year: int) -> pd.DataFrame:
    """Excess word usage in ``year`` (Kobak et al. 2025, "excess vocabulary").

    The counterfactual frequency extrapolates the trend from two base years
    (``year`` - 3 and ``year`` - 2) linearly, never downwards:
    q = p[-2] + 2 * max(p[-2] - p[-3], 0). Excess gap delta = p - q highlights common
    words, excess ratio r = p / q rare ones. For a year after 2024 use the last
    pre-ChatGPT years as base instead (see ``base`` columns of the result).
    """
    b3, b2 = (year - 3, year - 2) if year <= 2024 else (2021, 2022)
    gap = year - b2
    p, p2, p3 = freq[year], freq[b2], freq[b3]
    q = p2 + gap * np.maximum(p2 - p3, 0)
    return (
        pd.DataFrame({"p": p, "q": q, "delta": p - q, "ratio": p / q})
        .assign(base=f"{b3}-{b2}")
        .sort_values("delta", ascending=False)
    )


def statistical_features(text: str) -> dict[str, float]:
    """All per-text statistical metrics."""
    tokens = tokenize(text)
    return {
        "n_tokens": len(tokens),
        "marker_rate": marker_rate(tokens),
        "is_are_rate": is_are_rate(tokens),
        "mattr": mattr(tokens),
        "mtld": mtld(tokens),
    }

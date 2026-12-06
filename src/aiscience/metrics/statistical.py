"""Statistical (lexical-distribution) metrics. See docs/metrics.md §1."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

import numpy as np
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
    """Occurrences of marker-word stems per 1,000 tokens."""
    if not tokens:
        return float("nan")
    stems = tuple(stems)
    hits = sum(1 for t in tokens if t.startswith(stems))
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


def statistical_features(text: str) -> dict[str, float]:
    """All per-text statistical metrics."""
    tokens = tokenize(text)
    return {
        "n_tokens": len(tokens),
        "marker_rate": marker_rate(tokens),
        "mattr": mattr(tokens),
        "mtld": mtld(tokens),
    }

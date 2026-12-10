"""From metrics to an estimate of how much text is AI-assisted (links RQ2 to RQ1).

Two methods from the literature, both corpus-level (they estimate a share of
texts, never label a single paper):

- :func:`estimate_alpha`: the distributional estimator of Liang et al. (2024).
  A target corpus is modelled as a mixture (1 - alpha) * P_human + alpha * P_AI of
  word-occurrence distributions learnt from human texts (pre-ChatGPT) and AI texts
  (the benchmark); alpha is found by maximum likelihood.
- :func:`rogan_gladen`: corrects an apparent rate for a detector's known error
  rates (Rogan & Gladen 1978), as Elazar & Antoniak (2026) do with the false
  positives measured on pre-ChatGPT papers.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from scipy.optimize import minimize_scalar

from ..metrics.statistical import tokenize


def occurrence_matrix(texts: Sequence[str], vocab: Sequence[str]) -> np.ndarray:
    """Binary texts x vocab matrix: 1 if the word occurs in the text."""
    index = {w: j for j, w in enumerate(vocab)}
    x = np.zeros((len(texts), len(vocab)), dtype=bool)
    for i, text in enumerate(texts):
        for w in set(tokenize(text)):
            if (j := index.get(w)) is not None:
                x[i, j] = True
    return x


def occurrence_probs(x: np.ndarray, smoothing: float = 1.0) -> np.ndarray:
    """Per-word probability of occurring in a text, with add-``smoothing`` smoothing."""
    return (x.sum(axis=0) + smoothing) / (len(x) + 2 * smoothing)


def log_likelihoods(x: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Log-likelihood of each text (row of ``x``) under independent word occurrences."""
    return x @ np.log(probs) + (~x) @ np.log1p(-probs)


def estimate_alpha(loglik_human: np.ndarray, loglik_ai: np.ndarray) -> float:
    """Maximum-likelihood share alpha of AI texts in a corpus (Liang et al. 2024, eq. 2).

    Inputs: each target text's log-likelihood under the human and the AI model.
    Maximises sum_i log((1 - alpha) * P(x_i) + alpha * Q(x_i)) over alpha in [0, 1].
    """
    d = np.clip(loglik_ai - loglik_human, -50, 50)  # log Q/P; stable for long texts

    def neg_ll(alpha: float) -> float:
        return -np.sum(np.log((1 - alpha) + alpha * np.exp(d)))

    return float(minimize_scalar(neg_ll, bounds=(0.0, 1.0), method="bounded").x)


def fit_alpha(
    human_texts: Sequence[str], ai_texts: Sequence[str], target_texts: Sequence[str],
    vocab: Iterable[str],
) -> float:  # fmt: skip
    """Learn P from human texts and Q from AI texts, then estimate alpha on the target."""
    vocab = list(vocab)
    p = occurrence_probs(occurrence_matrix(human_texts, vocab))
    q = occurrence_probs(occurrence_matrix(ai_texts, vocab))
    x = occurrence_matrix(target_texts, vocab)
    return estimate_alpha(log_likelihoods(x, p), log_likelihoods(x, q))


def rogan_gladen(apparent: float, sensitivity: float, specificity: float) -> float:
    """True prevalence from an apparent rate and the detector's error rates, in [0, 1].

    (apparent + specificity - 1) / (sensitivity + specificity - 1). Specificity is
    1 - the false-positive rate on texts known to be human (pre-ChatGPT); sensitivity
    the detection rate on texts known to be AI-assisted (the benchmark).
    """
    denom = sensitivity + specificity - 1
    if denom <= 0:
        return float("nan")  # the detector is no better than chance
    return float(np.clip((apparent + specificity - 1) / denom, 0.0, 1.0))

"""Composite AI-presence score and its calibration on the benchmark (docs/metrics.md §4).

The steps, each a small function so it can be tested on toy data:

1. :func:`fit_standardiser` / :func:`standardise`: z-score each metric against human
   (pre-ChatGPT) texts of the same domain, so that metrics in different units, and
   domains with different baselines, share one scale.
2. :func:`fit_score_model`: a logistic regression between original and AI-edited
   abstracts on those z-scores. Its coefficients say how much each metric counts.
3. :func:`grouped_folds`: cross-validation folds that keep all versions of one
   abstract together, so a model never sees the original of a text it is tested on.
4. :func:`youden_threshold` and :func:`rates`: a cut-off on the score with its false-
   positive rate (on human texts) and detection rate (on AI texts), both out-of-fold.
5. :func:`score_mixture_alpha`: the share of AI-like texts in a corpus, as the mixture
   weight between the human and the AI score distributions (Liang et al. 2024, applied
   to the score instead of word occurrences). :func:`bootstrap` adds a CI.

The estimate is corpus-level: it never labels a single paper.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.linear_model import LogisticRegression

from .prevalence import estimate_alpha

Standardiser = dict[str, tuple[pd.Series, pd.Series]]


def fit_standardiser(reference: pd.DataFrame, cols: Sequence[str]) -> Standardiser:
    """Per-domain mean and standard deviation of each metric in the human reference."""
    out = {}
    for domain, g in reference.groupby("domain"):
        sd = g[list(cols)].std(ddof=1).replace(0, np.nan)
        out[domain] = (g[list(cols)].mean(), sd)
    return out


def standardise(df: pd.DataFrame, cols: Sequence[str], stats: Standardiser) -> pd.DataFrame:
    """z = (value - human mean) / human sd, using the statistics of each row's domain."""
    z = pd.DataFrame(index=df.index, columns=list(cols), dtype=float)
    for domain, idx in df.groupby("domain").groups.items():
        mean, sd = stats[domain]
        z.loc[idx] = ((df.loc[idx, list(cols)] - mean) / sd).to_numpy()
    return z.fillna(0.0)  # a missing metric counts as "typical human"


def fit_score_model(z: pd.DataFrame, is_ai: np.ndarray) -> LogisticRegression:
    """Logistic regression on z-scores; classes weighted equally (far more AI texts)."""
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    return model.fit(z.to_numpy(), np.asarray(is_ai, dtype=int))


def score(model: LogisticRegression, z: pd.DataFrame) -> np.ndarray:
    """Log-odds of 'AI-edited' (the linear score; higher = more AI-like)."""
    return model.decision_function(z.to_numpy())


def grouped_folds(groups: Sequence, k: int = 5, seed: int = 0) -> np.ndarray:
    """Fold number per row; rows of the same group (one abstract) share a fold."""
    unique = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(unique), np.arange(len(unique)) % k, strict=True))
    return np.array([fold_of[g] for g in groups])


def youden_threshold(human: np.ndarray, ai: np.ndarray) -> float:
    """Cut-off that maximises detection rate - false-positive rate (Youden's J)."""
    candidates = np.unique(np.concatenate([human, ai]))
    j = [(ai >= t).mean() - (human >= t).mean() for t in candidates]
    return float(candidates[int(np.argmax(j))])


def rates(human: np.ndarray, ai: np.ndarray, threshold: float) -> tuple[float, float]:
    """(specificity, sensitivity) at the threshold: 1 - FPR on human, TPR on AI."""
    return float((human < threshold).mean()), float((ai >= threshold).mean())


def score_mixture_alpha(target: np.ndarray, human: np.ndarray, ai: np.ndarray) -> float:
    """Share alpha of AI-like texts: target ~ (1 - alpha) * f_human + alpha * f_AI.

    f_human and f_AI are kernel density estimates of the score on the human and the
    AI benchmark texts; alpha is found by maximum likelihood (see estimate_alpha).
    """
    f_h, f_ai = gaussian_kde(human), gaussian_kde(ai)
    floor = 1e-300  # keeps the log finite far outside both distributions
    return estimate_alpha(
        np.log(np.maximum(f_h(target), floor)), np.log(np.maximum(f_ai(target), floor))
    )


def bootstrap(
    values: np.ndarray, stat: Callable[[np.ndarray], float], n_boot: int = 500, seed: int = 0
) -> tuple[float, float]:
    """95 % percentile CI of ``stat`` over resampled ``values`` (papers of one cell)."""
    rng = np.random.default_rng(seed)
    boots = [stat(rng.choice(values, len(values), replace=True)) for _ in range(n_boot)]
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))

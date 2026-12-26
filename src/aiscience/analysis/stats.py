"""Small statistics helpers: bootstrap CIs, effect sizes, significance (docs/metrics.md §5)."""

from __future__ import annotations

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon


def bootstrap_ci(
    values, stat=np.mean, n_boot: int = 2000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of ``stat`` over ``values``."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.choice(x, len(x), replace=True)) for _ in range(n_boot)])
    alpha = (1 - level) / 2
    return float(np.quantile(boots, alpha)), float(np.quantile(boots, 1 - alpha))


def cliffs_delta(a, b) -> float:
    """Cliff's delta: P(a > b) - P(a < b), in [-1, 1]. Robust for small, skewed samples."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    diff = a[:, None] - b[None, :]
    return float((np.sign(diff)).mean())


def cliffs_delta_ci(
    a, b, n_boot: int = 2000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI of Cliff's delta, resampling both groups independently."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    boots = [
        cliffs_delta(rng.choice(a, len(a), replace=True), rng.choice(b, len(b), replace=True))
        for _ in range(n_boot)
    ]
    alpha = (1 - level) / 2
    return float(np.quantile(boots, alpha)), float(np.quantile(boots, 1 - alpha))


def mann_whitney_p(a, b) -> float:
    """Two-sided p-value of the Mann-Whitney U test (H0: neither group tends to be higher).

    The test that belongs to Cliff's delta: both depend only on how often a value of
    ``a`` exceeds one of ``b`` (delta = 2U / (n_a * n_b) - 1), so no normality is assumed.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def wilcoxon_p(after, before) -> float:
    """Two-sided p-value of the Wilcoxon signed-rank test for paired values.

    For the benchmark, where every AI output is compared with its own original.
    Pairs with a missing value are dropped; no change at all gives p = 1.
    """
    a = np.asarray(after, dtype=float)
    b = np.asarray(before, dtype=float)
    keep = ~(np.isnan(a) | np.isnan(b))
    diff = a[keep] - b[keep]
    if len(diff) == 0:
        return float("nan")
    if np.all(diff == 0):
        return 1.0
    return float(wilcoxon(diff, alternative="two-sided").pvalue)


def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values, in input order.

    With m tests the smallest p is multiplied by m, the next by m - 1, and so on (never
    decreasing, capped at 1). Adjusted p < 0.05 keeps the chance of *any* false positive
    in the whole family below 5 %. NaN entries stay NaN and do not count as tests.
    """
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p), np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    order = valid[np.argsort(p[valid], kind="stable")]
    factors = np.arange(len(order), 0, -1)
    adjusted[order] = np.minimum(np.maximum.accumulate(p[order] * factors), 1.0)
    return adjusted

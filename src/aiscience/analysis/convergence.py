"""Semantic convergence: do papers become more alike, and do they move towards AI style?

Two questions about the embeddings of the longitudinal corpus (docs/metrics.md §3):

* :func:`dispersion_shift` tests whether papers of the same subdomain become more alike
  after ChatGPT. Years are shuffled only *within* a subdomain, so a change in the topic
  mix cannot produce the effect.
* :func:`edit_direction` learns, on the benchmark, the direction in which AI editing
  moves an abstract in embedding space (mean of AI version minus its own original, so
  the content cancels out). :func:`project` places any text on that axis.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from aiscience.metrics.semantic import dispersion


def mean_cell_dispersion(emb: np.ndarray, cells: Sequence) -> float:
    """Average of :func:`dispersion` over cells (e.g. subdomain × year), equal weights."""
    cells = np.asarray(cells)
    return float(np.mean([dispersion(emb[cells == c]) for c in np.unique(cells)]))


def dispersion_shift(
    emb: np.ndarray,
    groups: Sequence,
    years: Sequence[int],
    post: Sequence[bool],
    n_perm: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """Change in within-group dispersion after vs. before, with a permutation p-value.

    The statistic is the mean dispersion of the post cells (group × year) minus that of
    the pre cells. Under the null hypothesis the year of a paper does not matter within
    its group, so the year labels are permuted within each group (cell sizes stay the
    same). Returns ``(change, two-sided p)``.
    """
    groups, years, post = np.asarray(groups), np.asarray(years), np.asarray(post, bool)
    year_is_post = {y: p for y, p in zip(years, post, strict=True)}

    def stat(yrs: np.ndarray) -> float:
        cells = np.char.add(groups.astype(str), np.char.add("|", yrs.astype(str)))
        out = {True: [], False: []}
        for c in np.unique(cells):
            idx = cells == c
            out[year_is_post[yrs[idx][0]]].append(dispersion(emb[idx]))
        return float(np.mean(out[True]) - np.mean(out[False]))

    observed = stat(years)
    rng = np.random.default_rng(seed)
    perm = years.copy()
    null = np.empty(n_perm)
    for i in range(n_perm):
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)
            perm[idx] = rng.permutation(years[idx])
        null[i] = stat(perm)
    p = (1 + np.sum(np.abs(null) >= abs(observed))) / (n_perm + 1)
    return observed, float(p)


def edit_direction(original: np.ndarray, edited: np.ndarray) -> np.ndarray:
    """Unit vector of the mean paired change, ``edited[i] - original[i]``."""
    d = (edited - original).mean(axis=0)
    return d / np.linalg.norm(d)


def project(emb: np.ndarray, direction: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Position of each row along ``direction``, measured from ``origin`` (e.g. the mean
    human benchmark abstract). Higher = further in the AI-editing direction."""
    return (emb - origin) @ direction

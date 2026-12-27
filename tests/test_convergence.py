"""Semantic convergence: dispersion permutation test and the AI edit direction."""

import numpy as np
import pytest

from aiscience.analysis.convergence import (
    dispersion_shift,
    edit_direction,
    mean_cell_dispersion,
    project,
)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _papers(spread_post: float, seed: int = 0):
    """Two groups (topics) × 4 years × 15 papers around a group centre."""
    rng = np.random.default_rng(seed)
    centres = _unit(rng.normal(size=(2, 20)))
    emb, groups, years = [], [], []
    for g in range(2):
        for y in (2020, 2021, 2023, 2024):
            spread = spread_post if y >= 2023 else 1.0
            emb.append(centres[g] * 3 + spread * rng.normal(size=(15, 20)))
            groups += [g] * 15
            years += [y] * 15
    years = np.array(years)
    return _unit(np.vstack(emb)), np.array(groups), years, years >= 2023


def test_mean_cell_dispersion_averages_cells():
    emb = _unit(np.array([[1.0, 0], [1, 0], [1, 0], [0, 1]]))
    assert mean_cell_dispersion(emb, ["a", "a", "b", "b"]) == pytest.approx(0.5)


def test_dispersion_shift_detects_convergence():
    emb, groups, years, post = _papers(spread_post=0.4)
    change, p = dispersion_shift(emb, groups, years, post, n_perm=200)
    assert change < 0 and p < 0.01


def test_dispersion_shift_finds_nothing_without_change():
    emb, groups, years, post = _papers(spread_post=1.0, seed=3)
    _, p = dispersion_shift(emb, groups, years, post, n_perm=200)
    assert p > 0.05


def test_edit_direction_cancels_content():
    rng = np.random.default_rng(1)
    content = rng.normal(size=(50, 10)) * 5  # varies a lot between texts
    shift = np.zeros(10)
    shift[3] = 1.0  # the same small edit for every text
    d = edit_direction(content, content + shift)
    assert d == pytest.approx(shift)
    origin = content.mean(axis=0)
    moved = project(content + shift, d, origin) - project(content, d, origin)
    assert moved == pytest.approx(np.ones(50))

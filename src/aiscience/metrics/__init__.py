"""Per-text metrics across statistical, linguistic and semantic dimensions."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from .linguistic import linguistic_features
from .statistical import statistical_features


def text_features(texts: Sequence[str]) -> pd.DataFrame:
    """Statistical + linguistic features, one row per text, in input order.

    Semantic metrics are group-level (dispersion, centroid distances) and live in
    :mod:`aiscience.metrics.semantic`.
    """
    stat = pd.DataFrame([statistical_features(t) for t in texts])
    ling = linguistic_features(texts)
    return pd.concat([stat, ling], axis=1)

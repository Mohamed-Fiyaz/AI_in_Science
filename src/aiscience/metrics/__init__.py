"""Per-text metrics across statistical, linguistic and semantic dimensions."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from .linguistic import SPACY_MODEL, linguistic_features
from .statistical import statistical_features

#: The six key metrics, fixed in the pilot before the main corpus was collected. All other
#: metrics are exploratory and corrected as their own family of tests.
KEY_METRICS = {
    "marker_rate": "Marker words per 1,000 words",
    "mattr": "Lexical diversity (MATTR, 0–1)",
    "sent_len_mean": "Sentence length (words)",
    "flesch_kincaid_grade": "Reading grade (Flesch–Kincaid)",
    "passive_rate": "Share of passive sentences",
    "noun_verb_ratio": "Nouns per verb",
}


def text_features(texts: Sequence[str], spacy_model: str = SPACY_MODEL) -> pd.DataFrame:
    """Statistical + linguistic features, one row per text, in input order.

    Semantic metrics are group-level (dispersion, centroid distances) and live in
    :mod:`aiscience.metrics.semantic`.
    """
    stat = pd.DataFrame([statistical_features(t) for t in texts])
    ling = linguistic_features(texts, model=spacy_model)
    return pd.concat([stat, ling], axis=1)

"""Linguistic (syntax, style, readability) metrics. See docs/metrics.md §2."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache

import numpy as np
import pandas as pd
import spacy
import textstat
from spacy.tokens import Doc, Token

SPACY_MODEL = "en_core_web_sm"

POS_TAGS = ("NOUN", "VERB", "ADJ", "ADV", "ADP")
NOMINAL_SUFFIXES = ("tion", "sion", "ment", "ness", "ity", "ance", "ence")

#: Small frozen lexicons (lower-cased lemmas). Version them like the marker list.
LEXICON_VERSION = "v0"
HEDGES = frozenset(
    "may might could possibly perhaps suggest suggests suggested appear appears "
    "likely unlikely potentially seem seems indicate indicates approximately".split()
)
BOOSTERS = frozenset(
    "clearly significantly crucial critical demonstrate demonstrates demonstrated "
    "substantially remarkably notably undoubtedly strongly highly essential "
    "robust robustly".split()
)


@lru_cache(maxsize=1)
def get_nlp(model: str = SPACY_MODEL) -> spacy.Language:
    return spacy.load(model, disable=["ner"])


def _depth(token: Token) -> int:
    # Compare indices, not identity: spaCy creates a new Token object on each access.
    depth = 0
    while token.head.i != token.i:
        token = token.head
        depth += 1
    return depth


def doc_features(doc: Doc) -> dict[str, float]:
    """Per-text linguistic features from a parsed spaCy Doc."""
    words = [t for t in doc if not (t.is_punct or t.is_space)]
    n = len(words)
    sents = list(doc.sents)
    sent_lens = np.array([sum(1 for t in s if not (t.is_punct or t.is_space)) for s in sents])
    pos_counts = {p: sum(1 for t in words if t.pos_ == p) for p in POS_TAGS}
    nouns = [t for t in words if t.pos_ == "NOUN"]
    lemmas = [t.lemma_.lower() for t in words]

    feats: dict[str, float] = {
        "n_sentences": len(sents),
        "sent_len_mean": float(sent_lens.mean()) if len(sents) else np.nan,
        "sent_len_std": float(sent_lens.std()) if len(sents) else np.nan,
        "passive_rate": (
            sum(any(t.dep_ in ("nsubjpass", "auxpass") for t in s) for s in sents) / len(sents)
            if sents
            else np.nan
        ),
        "dep_depth_mean": (
            float(np.mean([max(_depth(t) for t in s) for s in sents])) if sents else np.nan
        ),
        "nominalisation_rate": (
            sum(t.lower_.endswith(NOMINAL_SUFFIXES) for t in nouns) / len(nouns)
            if nouns
            else np.nan
        ),
        "hedge_rate": 1000.0 * sum(lem in HEDGES for lem in lemmas) / n if n else np.nan,
        "booster_rate": 1000.0 * sum(lem in BOOSTERS for lem in lemmas) / n if n else np.nan,
    }
    for p in POS_TAGS:
        feats[f"pos_{p.lower()}"] = pos_counts[p] / n if n else np.nan
    feats["noun_verb_ratio"] = (
        pos_counts["NOUN"] / pos_counts["VERB"] if pos_counts["VERB"] else np.nan
    )
    return feats


def readability(text: str) -> dict[str, float]:
    return {
        "flesch_reading_ease": textstat.flesch_reading_ease(text),
        "flesch_kincaid_grade": textstat.flesch_kincaid_grade(text),
        "gunning_fog": textstat.gunning_fog(text),
    }


def linguistic_features(texts: Iterable[str], batch_size: int = 64) -> pd.DataFrame:
    """Linguistic features for many texts, one row per text (in input order)."""
    texts = list(texts)
    rows = [
        doc_features(doc) | readability(text)
        for doc, text in zip(get_nlp().pipe(texts, batch_size=batch_size), texts, strict=True)
    ]
    return pd.DataFrame(rows)

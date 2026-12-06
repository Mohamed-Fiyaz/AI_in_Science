"""Shared corpus schema and constants."""

from __future__ import annotations

import re
from datetime import date

import pandas as pd

#: Public release of ChatGPT. Abstracts first published before this date form the human baseline.
CHATGPT_RELEASE = date(2022, 11, 30)

#: Column order of every corpus table (Parquet) produced by the collectors.
COLUMNS = [
    "id",  # "arxiv:2001.01234" or "pubmed:31234567"
    "source",  # "arxiv" | "pubmed"
    "domain",  # "cs" | "biomed"
    "category",  # arXiv primary category or the MeSH term used for sampling
    "year",  # sampling year
    "v1_date",  # first publication / submission date
    "last_date",  # date of the version whose abstract we hold
    "title",
    "abstract",
]


def normalise_whitespace(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def to_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """Order columns, coerce types and validate a collected corpus table."""
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"corpus is missing columns: {sorted(missing)}")
    out = df[COLUMNS + [c for c in df.columns if c not in COLUMNS]].copy()
    out["v1_date"] = pd.to_datetime(out["v1_date"])
    out["last_date"] = pd.to_datetime(out["last_date"])
    if out["id"].duplicated().any():
        raise ValueError("duplicate ids in corpus")
    if (out["abstract"].str.len() == 0).any():
        raise ValueError("empty abstracts in corpus")
    return out.reset_index(drop=True)

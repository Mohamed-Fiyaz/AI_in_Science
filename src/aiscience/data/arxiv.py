"""Collect computer-science abstracts from the arXiv API.

arXiv returns the abstract of the *latest* version of a paper. A 2020 paper
revised in 2024 may therefore carry an abstract rewritten after ChatGPT. The
sampler keeps the v1 date and the last-update date and drops papers whose last
revision is too far from v1, or (for pre-ChatGPT years) after the cutoff.
``use_v1_abstracts`` then swaps the abstract of the remaining revised papers for
the one printed in v1, so that abstract, full text and date all belong to v1.
"""

from __future__ import annotations

import random
import re
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta

import pandas as pd

from .clean import clean_abstract, is_review_title
from .http import cached_get
from .schema import CHATGPT_RELEASE, normalise_whitespace

API_URL = "https://export.arxiv.org/api/query"
MIN_INTERVAL = 3.0  # seconds between requests, as requested by arXiv

_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


def parse_feed(xml_text: str) -> list[dict]:
    """Parse an arXiv Atom feed into one dict per entry."""
    root = ET.fromstring(xml_text)
    records = []
    for entry in root.findall("atom:entry", _NS):
        abs_url = entry.findtext("atom:id", default="", namespaces=_NS)
        match = re.search(r"abs/(.+?)v(\d+)$", abs_url)
        if not match:  # error entries have no versioned id
            continue
        primary = entry.find("arxiv:primary_category", _NS)
        published = datetime.fromisoformat(entry.findtext("atom:published", namespaces=_NS))
        updated = datetime.fromisoformat(entry.findtext("atom:updated", namespaces=_NS))
        raw = normalise_whitespace(entry.findtext("atom:summary", namespaces=_NS))
        records.append(
            {
                "id": f"arxiv:{match.group(1)}",
                "version": int(match.group(2)),
                "category": primary.get("term") if primary is not None else None,
                "v1_date": published.date(),
                "last_date": updated.date(),
                "title": normalise_whitespace(entry.findtext("atom:title", namespaces=_NS)),
                "abstract_raw": raw,
                "abstract": clean_abstract(raw),
            }
        )
    return records


def fetch_day(category: str, day: date, max_results: int = 100) -> list[dict]:
    """All papers with a v1 submission in ``category`` on ``day`` (cached)."""
    stamp = day.strftime("%Y%m%d")
    params = {
        "search_query": f"cat:{category} AND submittedDate:[{stamp}0000 TO {stamp}2359]",
        "start": 0,
        "max_results": max_results,
    }
    xml_text = cached_get(API_URL, params, namespace="arxiv", min_interval=MIN_INTERVAL)
    return parse_feed(xml_text)


def is_clean_version(rec: dict, max_revision_days: int) -> bool:
    """True if the served abstract is close enough to the v1 abstract in time."""
    if (rec["last_date"] - rec["v1_date"]).days > max_revision_days:
        return False
    # A pre-ChatGPT paper must not have been revised after ChatGPT's release.
    if rec["v1_date"] < CHATGPT_RELEASE and rec["last_date"] >= CHATGPT_RELEASE:
        return False
    return True


#: A shorter v1 abstract is a failed conversion; the API abstract is kept instead.
MIN_V1_ABSTRACT_WORDS = 50


def use_v1_abstracts(corpus: pd.DataFrame) -> pd.DataFrame:
    """Replace the abstract of revised arXiv papers by the one in their v1 HTML.

    Runs after sampling, so it never changes which papers are picked. Adds
    ``abstract_version``: "v1", or "latest" where v1 has no usable abstract.
    """
    from . import fulltext

    out = corpus.copy()
    out["abstract_version"] = "v1"
    for i in out.index[(out["source"] == "arxiv") & (out["version"] > 1)]:
        raw = fulltext.fetch_arxiv_abstract(out.at[i, "id"])
        if len(raw.split()) < MIN_V1_ABSTRACT_WORDS:
            out.at[i, "abstract_version"] = "latest"
            continue
        out.at[i, "abstract_raw"] = raw
        out.at[i, "abstract"] = clean_abstract(raw)
    return out


def sample(
    category: str,
    year: int,
    n: int,
    seed: int,
    max_revision_days: int = 180,
    min_words: int = 100,
    max_words: int = 400,
    max_days_tried: int = 60,
    require_fulltext: bool = False,
    exclude_reviews: bool = False,
    exclude: set[str] | frozenset[str] = frozenset(),
    until: date | None = None,
) -> pd.DataFrame:
    """Sample ``n`` papers with primary category ``category`` first submitted in ``year``.

    Picks random weekdays of the year and takes one random eligible paper per
    day, which spreads the sample over the year instead of clustering it in
    January (the API's default sort order). With ``require_fulltext`` a pick
    without a usable v1 HTML full text is replaced by another paper of that day.
    ``exclude_reviews`` drops surveys, reviews and position papers (by title);
    IDs in ``exclude`` (e.g. papers already in another corpus) are never picked.
    ``until`` is the last day sampled (default: today). Fix it for an unfinished year:
    the list of days is shuffled, so one more day changes every pick.
    """
    from . import fulltext

    rng = random.Random(f"{seed}-{category}-{year}")
    start = date(year, 1, 1)
    n_days = (date(year, 12, 31) - start).days + 1
    days = [start + timedelta(d) for d in range(n_days)]
    days = [d for d in days if d.weekday() < 5 and d <= (until or date.today())]
    rng.shuffle(days)

    chosen: list[dict] = []
    seen: set[str] = set()
    for day in days[:max_days_tried]:
        candidates = [
            r
            for r in fetch_day(category, day)
            if r["category"] == category
            and r["id"] not in seen
            and r["id"] not in exclude
            and not (exclude_reviews and is_review_title(r["title"]))
            and is_clean_version(r, max_revision_days)
            and min_words <= len(r["abstract"].split()) <= max_words
        ]
        if not candidates:
            continue
        pick = rng.choice(candidates)
        if require_fulltext and not fulltext.has_fulltext(pick):
            # Try a few other papers of the same day (only then is rng used again, so
            # picks that already have full text stay identical to the abstract-only run).
            others = [c for c in candidates if c is not pick]
            rng.shuffle(others)
            pick = next((c for c in others[:3] if fulltext.has_fulltext(c)), None)
            if pick is None:
                continue
        seen.add(pick["id"])
        chosen.append(pick)
        if len(chosen) == n:
            break

    df = pd.DataFrame(chosen)
    if len(df) < n:
        raise RuntimeError(f"only found {len(df)}/{n} eligible papers for {category} {year}")
    df["source"] = "arxiv"
    df["domain"] = "cs"
    df["structured"] = False  # arXiv abstracts are plain paragraphs
    df["year"] = year
    return df

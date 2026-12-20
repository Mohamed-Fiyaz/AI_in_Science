"""Collect biomedical abstracts from PubMed through NCBI E-utilities.

Credentials and contact details are read from the environment and are optional:
``NCBI_API_KEY`` raises the rate limit from 3 to 10 requests per second, and
``NCBI_EMAIL`` is passed on only if the user sets it.
"""

from __future__ import annotations

import json
import os
import random
import xml.etree.ElementTree as ET
from datetime import date, timedelta

import pandas as pd

from .clean import clean_abstract
from .http import RETRY_STATUS as RETRY_STATUS_HTTP
from .http import cached_get
from .schema import normalise_whitespace

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
#: NCBI E-utilities sometimes answer a valid request with a temporary 400 under load
#: (the same URL succeeds moments later), so 400 is retried as well.
RETRY_STATUS = (400, *RETRY_STATUS_HTTP)

EXCLUDED_TYPES = [
    "review",
    "editorial",
    "comment",
    "letter",
    "news",
    "published erratum",
    "retracted publication",
    "retraction of publication",
    "case reports",
]

_MONTHS = {
    m: i
    for i, m in enumerate(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1
    )
}


def auth_params() -> dict:
    params = {"tool": "aiscience"}
    if key := os.environ.get("NCBI_API_KEY"):
        params["api_key"] = key
    if email := os.environ.get("NCBI_EMAIL"):
        params["email"] = email
    return params


def min_interval() -> float:
    return 0.11 if os.environ.get("NCBI_API_KEY") else 0.35


def build_query(mesh_term: str, open_access: bool = False) -> str:
    """esearch term; ``open_access`` keeps only articles in the PMC open-access subset,
    the only ones whose full text may be downloaded."""
    excluded = " OR ".join(f"{t}[pt]" for t in EXCLUDED_TYPES)
    oa = " AND pubmed pmc open access[filter]" if open_access else ""
    return (
        f'"{mesh_term}"[MeSH Terms] AND hasabstract[text] AND english[lang] '
        f"AND journal article[pt]{oa} NOT ({excluded})"
    )


def search_day(
    mesh_term: str, day: date, retmax: int = 200, open_access: bool = False
) -> list[str]:
    """PMIDs matching ``mesh_term`` with a publication date on ``day`` (cached)."""
    stamp = day.strftime("%Y/%m/%d")
    params = {
        "db": "pubmed",
        "term": build_query(mesh_term, open_access),
        "datetype": "pdat",
        "mindate": stamp,
        "maxdate": stamp,
        "retmax": retmax,
        "retmode": "json",
    }
    # The cache key must not depend on the API key, so it is added afterwards.
    text = cached_get(
        f"{BASE}/esearch.fcgi",
        params,
        namespace="pubmed",
        min_interval=min_interval(),
        extra_params=auth_params(),
        retry_status=RETRY_STATUS,
    )
    return json.loads(text)["esearchresult"]["idlist"]


def fetch_records(pmids: list[str]) -> list[dict]:
    """Fetch and parse PubMed records for ``pmids`` (cached)."""
    if not pmids:
        return []
    params = {"db": "pubmed", "id": ",".join(sorted(pmids)), "retmode": "xml"}
    text = cached_get(
        f"{BASE}/efetch.fcgi",
        params,
        namespace="pubmed",
        min_interval=min_interval(),
        extra_params=auth_params(),
        retry_status=RETRY_STATUS,
    )
    return parse_efetch(text)


def _date_from(node: ET.Element | None) -> date | None:
    if node is None or node.findtext("Year") is None:
        return None
    month_raw = node.findtext("Month") or "1"
    month = int(month_raw) if month_raw.isdigit() else _MONTHS.get(month_raw[:3], 1)
    day = int(node.findtext("Day") or 1)
    return date(int(node.findtext("Year")), month, day)


def parse_efetch(xml_text: str) -> list[dict]:
    """Parse an efetch XML response into one dict per article."""
    root = ET.fromstring(xml_text)
    records = []
    for art in root.iter("PubmedArticle"):
        cit = art.find("MedlineCitation")
        article = cit.find("Article")
        sections = article.findall("Abstract/AbstractText")
        # Section labels (BACKGROUND, METHODS, ...) are XML attributes, so itertext()
        # leaves them out: structured abstracts become one paragraph, like arXiv ones.
        abstract = " ".join(normalise_whitespace("".join(s.itertext())) for s in sections)
        title = normalise_whitespace("".join(article.find("ArticleTitle").itertext()))
        pub_date = _date_from(article.find("ArticleDate")) or _date_from(
            article.find("Journal/JournalIssue/PubDate")
        )
        pmcid = art.findtext("PubmedData/ArticleIdList/ArticleId[@IdType='pmc']")
        records.append(
            {
                "id": f"pubmed:{cit.findtext('PMID')}",
                "pmcid": pmcid,
                "title": title,
                "abstract_raw": abstract,
                "abstract": clean_abstract(abstract),
                "structured": len(sections) > 1 or any(s.get("Label") for s in sections),
                "v1_date": pub_date,
                "last_date": pub_date,
                "journal": article.findtext("Journal/Title"),
                "mesh": [d.text for d in cit.findall("MeshHeadingList/MeshHeading/DescriptorName")],
            }
        )
    return records


def sample(
    mesh_term: str,
    year: int,
    n: int,
    seed: int,
    min_words: int = 100,
    max_words: int = 400,
    candidates_per_day: int = 5,
    max_days_tried: int = 60,
    require_fulltext: bool = False,
    exclude: set[str] | frozenset[str] = frozenset(),
    until: date | None = None,
) -> pd.DataFrame:
    """Sample ``n`` English research articles indexed with ``mesh_term`` published in ``year``.

    Picks random days of the year and takes one eligible article per day. With
    ``require_fulltext`` only PMC open-access articles with a usable body qualify.
    IDs in ``exclude`` are never picked: an article indexed under two sampled MeSH
    terms (e.g. a brain tumour: Neoplasms and Nervous System Diseases) enters the
    corpus once, and a held-out set can exclude the main corpus. ``until`` is the last
    day sampled (default: today); see ``arxiv.sample``.
    """
    from . import fulltext  # local import: fulltext imports this module

    rng = random.Random(f"{seed}-{mesh_term}-{year}")
    start = date(year, 1, 1)
    days = [start + timedelta(d) for d in range((date(year, 12, 31) - start).days + 1)]
    days = [d for d in days if d <= (until or date.today())]
    rng.shuffle(days)

    chosen: list[dict] = []
    for day in days[:max_days_tried]:
        pmids = search_day(mesh_term, day, open_access=require_fulltext)
        if not pmids:
            continue
        subset = rng.sample(pmids, min(candidates_per_day, len(pmids)))
        eligible = [
            r
            for r in fetch_records(subset)
            if min_words <= len(r["abstract"].split()) <= max_words
            and r["id"] not in {c["id"] for c in chosen}
            and r["id"] not in exclude
        ]
        if require_fulltext:
            eligible = [r for r in eligible if fulltext.has_fulltext(r)]
        if eligible:
            chosen.append(rng.choice(eligible))
        if len(chosen) == n:
            break

    df = pd.DataFrame(chosen)
    if len(df) < n:
        raise RuntimeError(f"only found {len(df)}/{n} eligible articles for {mesh_term} {year}")
    df["source"] = "pubmed"
    df["domain"] = "biomed"
    df["category"] = mesh_term
    df["year"] = year
    return df

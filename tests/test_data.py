from datetime import date

import pandas as pd
import pytest

from aiscience.data import arxiv, pubmed
from aiscience.data.schema import COLUMNS, to_corpus

ARXIV_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2003.04866v2</id>
    <published>2020-03-10T17:00:00Z</published>
    <updated>2021-06-01T10:00:00Z</updated>
    <title>Multi-SimLex:
      A Resource</title>
    <summary>  We introduce   a resource.
    It is large. </summary>
    <arxiv:primary_category term="cs.CL"/>
  </entry>
</feed>"""

PUBMED_XML = """<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>123</PMID>
      <Article>
        <Journal><Title>J Test</Title>
          <JournalIssue><PubDate><Year>2020</Year><Month>Mar</Month></PubDate></JournalIssue>
        </Journal>
        <ArticleTitle>A <i>tumour</i> study</ArticleTitle>
        <Abstract>
          <AbstractText Label="BACKGROUND">Tumours grow.</AbstractText>
          <AbstractText Label="RESULTS">They <b>shrank</b>.</AbstractText>
        </Abstract>
      </Article>
      <MeshHeadingList>
        <MeshHeading><DescriptorName>Neoplasms</DescriptorName></MeshHeading>
      </MeshHeadingList>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>"""


def test_parse_arxiv_feed():
    (rec,) = arxiv.parse_feed(ARXIV_FEED)
    assert rec["id"] == "arxiv:2003.04866"
    assert rec["version"] == 2
    assert rec["category"] == "cs.CL"
    assert rec["v1_date"] == date(2020, 3, 10)
    assert rec["last_date"] == date(2021, 6, 1)
    assert rec["title"] == "Multi-SimLex: A Resource"
    assert rec["abstract"] == "We introduce a resource. It is large."


@pytest.mark.parametrize(
    ("v1", "last", "ok"),
    [
        (date(2020, 3, 1), date(2020, 3, 1), True),
        (date(2020, 3, 1), date(2021, 6, 1), False),  # revised > 180 days later
        (date(2022, 10, 1), date(2022, 12, 15), False),  # revised after ChatGPT
        (date(2024, 1, 1), date(2024, 3, 1), True),
    ],
)
def test_is_clean_version(v1, last, ok):
    assert arxiv.is_clean_version({"v1_date": v1, "last_date": last}, 180) is ok


def test_parse_pubmed_structured_abstract():
    (rec,) = pubmed.parse_efetch(PUBMED_XML)
    assert rec["id"] == "pubmed:123"
    assert rec["title"] == "A tumour study"
    assert rec["abstract"] == "Tumours grow. They shrank."
    assert rec["structured"] is True
    assert rec["v1_date"] == date(2020, 3, 1)
    assert rec["mesh"] == ["Neoplasms"]


def test_pubmed_query_excludes_reviews():
    q = pubmed.build_query("Neoplasms")
    assert '"Neoplasms"[MeSH Terms]' in q
    assert "review[pt]" in q


def test_to_corpus_validates():
    row = dict.fromkeys(COLUMNS, "x") | {"v1_date": "2020-01-01", "last_date": "2020-01-01"}
    df = to_corpus(pd.DataFrame([row]))
    assert list(df.columns[: len(COLUMNS)]) == COLUMNS
    with pytest.raises(ValueError, match="duplicate"):
        to_corpus(pd.DataFrame([row, row]))


def test_use_v1_abstracts_only_touches_revised_papers(monkeypatch):
    v1 = {"arxiv:2": "old wording " * 30, "arxiv:3": ""}
    monkeypatch.setattr("aiscience.data.fulltext.fetch_arxiv_abstract", v1.__getitem__)
    df = pd.DataFrame(
        {
            "id": ["arxiv:1", "arxiv:2", "arxiv:3", "pubmed:4"],
            "source": ["arxiv", "arxiv", "arxiv", "pubmed"],
            "version": [1, 2, 3, None],
            "abstract_raw": ["api"] * 4,
            "abstract": ["api"] * 4,
        }
    )
    out = arxiv.use_v1_abstracts(df)
    assert out["abstract_version"].tolist() == ["v1", "v1", "latest", "v1"]
    assert out["abstract"].tolist()[0] == "api" and out["abstract"].tolist()[2:] == ["api", "api"]
    assert out["abstract"][1].startswith("old wording")

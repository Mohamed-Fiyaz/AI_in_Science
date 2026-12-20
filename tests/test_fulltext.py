import numpy as np
import pytest

from aiscience.data import fulltext
from aiscience.metrics.semantic import chunk_words, embed_long

ARXIV_HTML = """<html><body><article class="ltx_document">
<h1 class="ltx_title ltx_title_document">A Title</h1>
<div class="ltx_abstract"><p class="ltx_p">The abstract.</p></div>
<section class="ltx_section"><h2 class="ltx_title ltx_title_section">
<span class="ltx_tag ltx_tag_section">1 </span>Introduction</h2>
<div class="ltx_para"><p class="ltx_p">We study <math><mi>x</mi></math> models
<cite class="ltx_cite">[3]</cite>. They work.</p></div>
<figure class="ltx_figure"><figcaption>Figure 1: a caption.</figcaption></figure>
<table class="ltx_equation"><tr><td>E = mc^2</td></tr></table>
</section>
<section class="ltx_section"><h2 class="ltx_title">2 Results</h2>
<div class="ltx_para"><p class="ltx_p">Accuracy improves.</p></div></section>
<section class="ltx_section"><h2 class="ltx_title">Acknowledgments</h2>
<div class="ltx_para"><p class="ltx_p">We thank our funders.</p></div></section>
<section class="ltx_bibliography"><h2>References</h2><p class="ltx_p">[3] Someone.</p></section>
</article></body></html>"""

PMC_XML = """<pmc-articleset><article><front><abstract><p>Abstract.</p></abstract></front>
<body><sec><title>Introduction</title><p>Cancer is common
<xref ref-type="bibr">1</xref>,<xref ref-type="bibr">2</xref> and rising.</p>
<fig><caption><p>Figure caption.</p></caption></fig></sec>
<sec><title>Methods</title><p>We measured <inline-formula>x</inline-formula> daily.</p>
<table-wrap><table><tr><td>cell</td></tr></table></table-wrap></sec>
<sec><title>Funding</title><p>Grant 42.</p></sec></body>
<back><ref-list><ref>Ref one.</ref></ref-list></back></article></pmc-articleset>"""


def test_parse_arxiv_keeps_prose_only():
    secs = fulltext.parse_arxiv_html(ARXIV_HTML)
    assert [s["section_title"] for s in secs] == ["Introduction", "Results"]
    assert [s["section_type"] for s in secs] == ["intro", "results"]
    intro = secs[0]["text"]
    assert intro == "We study 0 models. They work."
    body = fulltext.body_text(secs)
    for junk in ("abstract", "caption", "mc^2", "funders", "Someone", "Title"):
        assert junk not in body


def test_parse_pmc_keeps_text_after_removed_citations():
    secs = fulltext.parse_pmc_xml(PMC_XML)
    assert [s["section_title"] for s in secs] == ["Introduction", "Methods"]
    assert secs[0]["text"] == "Cancer is common, and rising."
    assert secs[1]["text"] == "We measured 0 daily."
    body = fulltext.body_text(secs)
    for junk in ("caption", "cell", "Grant", "Ref one", "Abstract"):
        assert junk not in body


def test_parse_returns_nothing_without_body():
    assert fulltext.parse_arxiv_html("<html><body><p>No paper here</p></body></html>") == []
    assert (
        fulltext.parse_pmc_xml("<pmc-articleset><article><front/></article></pmc-articleset>") == []
    )


def test_section_type_mapping():
    assert fulltext.section_type("1. Introduction") == "intro"
    assert fulltext.section_type("II Materials and Methods") == "methods"
    assert fulltext.section_type("4.2 Experimental Results") == "results"
    assert fulltext.section_type("Concluding remarks") == "conclusion"
    assert fulltext.section_type("Blackwell games") == "other"


def test_chunk_words_respects_limit_and_keeps_all_words():
    text = "a " * 450 + "\n\n" + "b " * 30
    chunks = chunk_words(text, max_words=200)
    assert all(len(c.split()) <= 200 for c in chunks)
    assert sum(len(c.split()) for c in chunks) == 480


def test_embed_long_returns_unit_vectors_per_text():
    def fake_embed(chunks):
        return np.array([[len(c.split()), 1.0] for c in chunks])

    out = embed_long(["word " * 500, "short text"], max_words=200, embed_fn=fake_embed)
    assert out.shape == (2, 2)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("mediate binding (Figure ). These", "mediate binding. These"),
        ("were expressed (Table , ) in both", "were expressed in both"),
        ("with insomnia (Nofzinger et al., ). Sleep", "with insomnia. Sleep"),
        ("calcium (Takadera et al.; Wang et al. ), which", "calcium, which"),
        ("using HiNT (https://github.com/parklab/HiNT). The", "using HiNT. The"),
        ("as shown (\\autoreffig:teaser) here", "as shown here"),
        # kept: real content in brackets
        (
            "from Invitrogen (Carlsbad, CA) with (n = 5)",
            "from Invitrogen (Carlsbad, CA) with (n = 5)",
        ),
        ("as shown in (Fig. 2) and", "as shown in (Fig. 2) and"),
    ],
)
def test_clean_removes_leftover_references(raw, clean):
    assert fulltext._clean(raw) == clean


def test_clean_drops_publisher_notice():
    assert fulltext._clean("© 2020 IEEE. Personal use of this material is permitted.") == ""


@pytest.mark.parametrize(
    "title",
    ["Acknowledgements", "7 Ethics", "Ethics statement", "Disclosures", "References and notes",
     "Publisher’s note", "CRediT authorship contribution statement", "Conflict of Interest",
     "Consent for publication", "Patient consent statement"],
)  # fmt: skip
def test_drop_sections_matches_boilerplate(title):
    assert fulltext.DROP_SECTIONS.search(title)


@pytest.mark.parametrize(
    "title",
    ["Ethical implications", "How can celebrity disclosure reduce stigma?",
     "Conflict resolution", "Informed consent and recruitment", "Related work and references"],
)  # fmt: skip
def test_drop_sections_keeps_topical_headings(title):
    assert not fulltext.DROP_SECTIONS.search(title)


def test_unknown_latex_command_keeps_the_word_glued_to_it():
    html = """<html><body><article><section class="ltx_section"><h2>Introduction</h2>
    <div class="ltx_para"><p class="ltx_p"><span class="ltx_ERROR undefined">\\pex</span>Noun
    phrases, see <span class="ltx_ERROR undefined">\\autoref</span>fig:teaser here.</p></div>
    </section></article></body></html>"""
    assert fulltext.parse_arxiv_html(html)[0]["text"] == "Noun phrases, see here."


def test_parse_arxiv_abstract_matches_api_format():
    html = """<article><div class="ltx_abstract"><h6 class="ltx_title">Abstract</h6>
    <p class="ltx_p">A gain of <math alttext="\\sim"><mi>x</mi></math>30
    <span class="ltx_note">1 footnote</span>points.</p></div></article>"""
    assert fulltext.parse_arxiv_abstract(html) == r"A gain of $\sim$30 points."
    assert fulltext.parse_arxiv_abstract("<article><p>none</p></article>") == ""


def test_has_fulltext_rejects_other_languages(monkeypatch):
    def body(text):
        return lambda record: [{"n_words": len(text.split()), "text": text}]

    monkeypatch.setattr(
        fulltext, "fetch", body("the results of the study are in this table " * 200)
    )
    assert fulltext.has_fulltext({"id": "x"})
    monkeypatch.setattr(
        fulltext, "fetch", body("los resultados del estudio se muestran en la " * 200)
    )
    assert not fulltext.has_fulltext({"id": "x"})

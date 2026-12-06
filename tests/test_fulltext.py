import numpy as np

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

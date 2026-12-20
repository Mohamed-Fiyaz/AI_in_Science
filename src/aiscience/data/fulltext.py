"""Fetch and clean the full text of papers, split into sections.

Sources:

- **arXiv:** the LaTeXML HTML rendering of the *first* version
  (``export.arxiv.org/html/<id>v1``). v1 keeps the text in step with the v1 date
  used for the human/AI split (see ``arxiv.py`` on the versioning pitfall).
- **PubMed:** the JATS XML of the PubMed Central open-access copy
  (``efetch db=pmc``). Only open-access articles may be downloaded in full, so
  the biomedical sampler restricts itself to those when full text is required.

Only running prose is kept. Removed: title, abstract, author block, references,
figures, tables and their captions, display and inline math, footnotes,
acknowledgements, appendices and supplementary material. Inline math becomes the
placeholder ``0``: the parser still sees a noun-like token, so sentence structure
survives, and the lexical tokenizer ignores digits, so no artificial word enters
the vocabulary metrics (docs/metrics.md §0).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import requests

from . import pubmed
from .clean import URL_PATTERN, is_english
from .http import cached_get
from .schema import normalise_whitespace

ARXIV_HTML = "https://export.arxiv.org/html/{id}v1"
ARXIV_MIN_INTERVAL = 3.0  # same politeness rule as the arXiv API

#: Below this many words a "full text" is treated as missing (failed conversion,
#: a stub page, or a paper that is essentially only an abstract).
MIN_FULLTEXT_WORDS = 1000

#: Heading keyword -> section type, checked in order. Used to compare sections
#: across papers (methods sections differ a lot between CS and biomed).
SECTION_TYPES = (
    ("intro", ("introduction", "background", "motivation", "overview")),
    ("related", ("related work", "prior work", "literature")),
    ("methods", ("method", "material", "approach", "model", "experimental setup",
                 "setup", "design", "data", "patients", "participants", "study population",
                 "statistical analysis", "framework", "preliminar", "problem")),
    ("results", ("result", "experiment", "evaluation", "finding", "analysis")),
    ("discussion", ("discussion", "limitation")),
    ("conclusion", ("conclusion", "summary", "future work", "concluding")),
)  # fmt: skip
#: Sections that are not part of the scientific prose. Patterns name the boilerplate
#: heading itself, so that topical headings ("Ethical implications", "Celebrity
#: disclosure and stigma", "Conflict resolution") are kept.
_ONLY = r"^\W*(?:[\dIVX.]+\W*)?(?:{})s?\W*$"  # the whole heading, optional numbering
DROP_SECTIONS = re.compile(
    r"acknowledg|funding|author(?:ship)? contribution|authorship statement"
    r"|conflicts? of interest|competing interest|data availability|code availability"
    r"|ethics (?:statement|approval|declaration)|ethical (?:approval|statement)"
    r"|supplementary|supporting information|declaration|abbreviation|bibliography|appendix"
    r"|disclosure statement|financial disclosure|publisher.s note|consent (?:statement|for)"
    r"|^\W*(?:[\dIVX.]+\W*)?references\b|" + _ONLY.format("ethics|disclosure|consent"),
    re.IGNORECASE,
)
_LTX_P = './/*[contains(concat(" ", @class, " "), " ltx_p ")]'
MATH_PLACEHOLDER = "0"
_EMPTY_BRACKETS = re.compile(r"\s*[\[(][\s,;–-]*[\])]")  # left over from removed citations
#: Cross-references whose number was a removed link: "(Fig. )", "(Table , )".
_EMPTY_XREF = re.compile(
    r"\s*\((?:\s*(?:Supplementary\s+)?(?:Figs?\.?|Figures?|Tables?|Eqs?\.?|Equations?"
    r"|Sections?|Appendix)\s*[,;–-]?\s*(?:and\s*)?)+\)"
)
#: Citations whose year was a removed link: "(Smith et al., )", "(Lee et al.; Wang, )".
_EMPTY_CITATION = re.compile(r"\s*\((?=[^()]*(?:et al\.?|,)\s*\))[^()\d]{1,150}\)")
#: LaTeX that arXiv failed to convert ("\\autoreffig:teaser", "\\State").
_LATEX_RESIDUE = re.compile(r"\\[A-Za-z@]+[^\s()]*")
#: LaTeXML wraps an unknown command in an ``ltx_ERROR`` span, so there the command can be
#: told apart from the text glued to it. The span is replaced by this marker character.
#: A plain word after it is prose (``\\pex`` + ``Noun``) and stays; anything else is an
#: argument of the command (``\\autoref`` + ``fig:teaser``) and is removed.
_ERROR_MARK = "\ue000"
_ERROR_ARGUMENT = re.compile(
    r"\s?" + _ERROR_MARK + r"(?![A-Za-z][a-z'’-]+[.,;:!?]*(?:[\s()]|$))[^\s()]*"
)
#: Publisher notices printed in the paper body (arXiv versions of ACM/IEEE papers).
_NOTICE = re.compile(
    r"©\s*(?:\d{4}|IEEE|ACM|IFIP|the authors)|personal use of this material"
    r"|this work has been (?:submitted|accepted)|permission to make digital or hard copies",
    re.IGNORECASE,
)
_MAX_NOTICE_WORDS = 120
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?])")
_NUMBERING = re.compile(r"^\s*(?:[IVXLC]+|\d+(?:\.\d+)*|[A-Z])[.)]?\s+")


def section_type(title: str) -> str:
    """Map a section heading to intro / related / methods / results / discussion /
    conclusion / other."""
    t = _NUMBERING.sub("", title).lower()
    for name, keys in SECTION_TYPES:
        if any(k in t for k in keys):
            return name
    return "other"


def _clean(paragraph: str) -> str:
    """Clean one paragraph; "" drops it (a publisher notice)."""
    text = normalise_whitespace(paragraph)
    if _NOTICE.search(text) and len(text.split()) <= _MAX_NOTICE_WORDS:
        return ""
    text = _ERROR_ARGUMENT.sub("", text).replace(_ERROR_MARK, "")
    text = URL_PATTERN.sub("", _LATEX_RESIDUE.sub("", text))
    text = _EMPTY_CITATION.sub("", _EMPTY_XREF.sub("", text))
    text = _EMPTY_BRACKETS.sub("", text)
    return _SPACE_BEFORE_PUNCT.sub(r"\1", text)


def _section(idx: int, title: str, paragraphs: list[str]) -> dict | None:
    text = "\n\n".join(c for p in paragraphs if (c := _clean(p)))
    if not text:
        return None
    title = _NUMBERING.sub("", normalise_whitespace(title))
    return {
        "section_idx": idx,
        "section_title": title,
        "section_type": section_type(title),
        "n_words": len(text.split()),
        "text": text,
    }


# --------------------------------------------------------------------------- arXiv


def parse_arxiv_html(html: str) -> list[dict]:
    """Sections of a LaTeXML (arXiv HTML) page; [] if the page has no paper body."""
    import lxml.html

    root = lxml.html.fromstring(html)
    article = root.find(".//article")
    if article is None:
        return []
    # Remove everything that is not running prose before reading any text.
    junk = (
        './/*[contains(@class,"ltx_bibliography") or contains(@class,"ltx_appendix")'
        ' or contains(@class,"ltx_figure") or contains(@class,"ltx_table")'
        ' or contains(@class,"ltx_float") or contains(@class,"ltx_equation")'
        ' or contains(@class,"ltx_note") or contains(@class,"ltx_cite")'
        ' or contains(@class,"ltx_tag") or contains(@class,"ltx_listing")'
        ' or contains(@class,"ltx_algorithm")]'
        " | .//figure | .//table | .//script | .//style"
    )
    for el in article.xpath(junk):
        _drop_keep_tail(el)
    for el in article.xpath('.//*[contains(@class,"ltx_ERROR")]'):
        _replace_with_text(el, _ERROR_MARK, pad="")
    for el in article.xpath(".//math"):  # inline math (display equations are gone)
        _replace_with_text(el, MATH_PLACEHOLDER)

    def paras(node) -> list[str]:
        return [normalise_whitespace(p.text_content()) for p in node.xpath(_LTX_P)]

    sections: list[dict] = []
    # Paragraphs before the first section (some papers start without "Introduction").
    lead = [normalise_whitespace(p.text_content())
            for div in article.xpath('./div[contains(@class,"ltx_para")]')
            for p in div.xpath(_LTX_P)]  # fmt: skip
    if s := _section(0, "", lead):
        sections.append(s)
    for sec in article.xpath('./section[contains(concat(" ",@class," ")," ltx_section ")]'):
        heading = sec.xpath("./h2|./h3")
        title = heading[0].text_content() if heading else ""
        if DROP_SECTIONS.search(title):
            continue
        if s := _section(len(sections), title, paras(sec)):
            sections.append(s)
    return sections


def parse_arxiv_abstract(html: str) -> str:
    """Raw abstract of a LaTeXML page, with math as ``$TeX$`` like the arXiv API; "" if none.

    Returned uncleaned, so that it goes through ``clean.clean_abstract`` exactly like
    an abstract from the API.
    """
    import lxml.html

    nodes = lxml.html.fromstring(html).xpath(
        './/*[contains(concat(" ", @class, " "), " ltx_abstract ")]'
    )
    if not nodes:
        return ""
    node = nodes[0]
    junk = " or ".join(f'contains(@class,"ltx_{c}")' for c in ("title", "note", "cite", "ERROR"))
    for el in node.xpath(f".//*[{junk}]"):
        _drop_keep_tail(el)
    for el in node.xpath(".//math"):
        _replace_with_text(el, f"${(el.get('alttext') or 'x')[:200]}$", pad="")
    return normalise_whitespace(node.text_content())


def _replace_with_text(el, text: str, pad: str = " ") -> None:
    tail = el.tail or ""
    el.tail = None
    _attach_tail(el, f"{pad}{text}{pad}{tail}")
    el.getparent().remove(el)


def _attach_tail(el, tail: str) -> None:
    prev = el.getprevious()
    if prev is not None:
        prev.tail = (prev.tail or "") + tail
    else:
        parent = el.getparent()
        parent.text = (parent.text or "") + tail


def _drop_keep_tail(el) -> None:
    """Remove an element but keep the text that follows it (lxml stores it in .tail)."""
    parent = el.getparent()
    if parent is None:
        return
    if el.tail:
        prev = el.getprevious()
        if prev is not None:
            prev.tail = (prev.tail or "") + el.tail
        else:
            parent.text = (parent.text or "") + el.tail
    parent.remove(el)


def _arxiv_v1_html(arxiv_id: str) -> str | None:
    """v1 HTML page of ``arxiv_id`` (``arxiv:2012.14043`` or bare); None if arXiv has none."""
    bare = arxiv_id.removeprefix("arxiv:")
    try:
        return cached_get(
            ARXIV_HTML.format(id=bare), {}, namespace="fulltext_arxiv",
            min_interval=ARXIV_MIN_INTERVAL,
        )  # fmt: skip
    except requests.HTTPError:
        return None


def fetch_arxiv(arxiv_id: str) -> list[dict]:
    """Cleaned sections of the v1 HTML of ``arxiv_id``; [] if there is no HTML."""
    html = _arxiv_v1_html(arxiv_id)
    return parse_arxiv_html(html) if html else []


def fetch_arxiv_abstract(arxiv_id: str) -> str:
    """Raw v1 abstract of ``arxiv_id``; "" if the HTML or its abstract is missing."""
    html = _arxiv_v1_html(arxiv_id)
    return parse_arxiv_abstract(html) if html else ""


# ----------------------------------------------------------------------------- PMC

_MML = "{http://www.w3.org/1998/Math/MathML}math"
_PMC_JUNK = {
    "fig", "table-wrap", "disp-formula", "supplementary-material", "fn-group", "fn",
    "xref", "media", "graphic", "ref-list", "boxed-text", "label",
}  # fmt: skip
_PMC_MATH = {"inline-formula", _MML}


def _strip_jats(node: ET.Element) -> None:
    """Remove non-prose children in place, keeping the text that follows them.

    Inline formulas become MATH_PLACEHOLDER. ElementTree has no parent pointers, so
    each parent's children are rebuilt, attaching a removed child's tail to the
    last *kept* sibling (or the parent's text).
    """
    for parent in list(node.iter()):
        kept: list[ET.Element] = []
        for child in list(parent):
            junk = child.tag in _PMC_JUNK or (
                child.tag == "sec" and DROP_SECTIONS.search(child.findtext("title") or "")
            )
            if not junk and child.tag not in _PMC_MATH:
                kept.append(child)
                continue
            extra = (f" {MATH_PLACEHOLDER} " if child.tag in _PMC_MATH else "") + (child.tail or "")
            if kept:
                kept[-1].tail = (kept[-1].tail or "") + extra
            else:
                parent.text = (parent.text or "") + extra
            parent.remove(child)


def parse_pmc_xml(xml_text: str) -> list[dict]:
    """Sections of a PMC JATS article body; [] if no body (not open access)."""
    root = ET.fromstring(xml_text)
    article = root if root.tag == "article" else root.find(".//article")
    body = article.find("body") if article is not None else None
    if body is None:
        return []
    _strip_jats(body)

    def paras(node: ET.Element) -> list[str]:
        return [normalise_whitespace("".join(p.itertext())) for p in node.iter("p")]

    sections: list[dict] = []
    if s := _section(0, "", [normalise_whitespace("".join(p.itertext()))
                             for p in body.findall("p")]):  # fmt: skip
        sections.append(s)
    for sec in body.findall("sec"):
        title = normalise_whitespace("".join(sec.find("title").itertext())) if sec.find(
            "title") is not None else ""  # fmt: skip
        if s := _section(len(sections), title, paras(sec)):
            sections.append(s)
    return sections


def fetch_pmc(pmcid: str) -> list[dict]:
    """Cleaned sections of the open-access PMC article ``pmcid`` (``PMC1234567``)."""
    xml_text = cached_get(
        f"{pubmed.BASE}/efetch.fcgi",
        {"db": "pmc", "id": pmcid.removeprefix("PMC"), "retmode": "xml"},
        namespace="fulltext_pmc",
        min_interval=pubmed.min_interval(),
        extra_params=pubmed.auth_params(),
        retry_status=pubmed.RETRY_STATUS,
    )
    return parse_pmc_xml(xml_text)


# ---------------------------------------------------------------------------- shared


def fetch(record: dict) -> list[dict]:
    """Cleaned sections for a corpus record (needs ``id``; PubMed also ``pmcid``)."""
    if record["id"].startswith("arxiv:"):
        return fetch_arxiv(record["id"])
    pmcid = record.get("pmcid")
    return fetch_pmc(pmcid) if pmcid else []


def body_text(sections: list[dict]) -> str:
    return "\n\n".join(s["text"] for s in sections)


def has_fulltext(record: dict, min_words: int = MIN_FULLTEXT_WORDS) -> bool:
    """True if the paper has at least ``min_words`` words of cleaned English prose."""
    sections = fetch(record)
    return sum(s["n_words"] for s in sections) >= min_words and is_english(body_text(sections))

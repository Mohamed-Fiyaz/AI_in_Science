"""Clean abstracts before any metric or model sees them. See docs/metrics.md §0.

Raw abstracts carry strings that are not part of the author's prose: LaTeX
markup (arXiv), URLs ("code is available at ..."), and publisher or registry
boilerplate (PubMed: copyright lines, trial registration numbers). Such strings
appear from a given journal or year onward, so left in they would show up as a
change over time that has nothing to do with writing style (Kobak et al. 2025
removed them with more than 100 regular expressions for the same reason).

Rules are deliberately conservative: a rule removes a string only when its form
is unambiguous. Every rule is unit-tested in tests/test_clean.py.
"""

from __future__ import annotations

import re

from .schema import normalise_whitespace

#: Inline math becomes this token, as in the full text (fulltext.MATH_PLACEHOLDER):
#: the parser still sees a noun-like token and the lexical tokenizer ignores digits.
MATH_PLACEHOLDER = "0"

_INLINE_MATH = re.compile(r"\$[^$]{1,200}\$|\\\((.{1,200}?)\\\)")
_LATEX_TEXT_CMD = re.compile(
    r"\\(?:emph|textit|textbf|texttt|textsc|mathrm|mathbf|text)\{([^{}]*)\}"
)
_LATEX_CMD = re.compile(r"\\[a-zA-Z]+\*?")
_LATEX_ESCAPE = re.compile(r"\\([%&_#])")  # \% -> %
_LATEX_UNICODE = re.compile(r"\\unicode\{x([0-9a-fA-F]{2,5})\}")
#: Inline math that is only a symbol ("1.57$\\times$", "$\\sim$30%") is written as that
#: symbol; only real formulas become the placeholder.
_MATH_SYMBOLS = {
    r"\times": "×", r"\sim": "~", r"\approx": "≈", r"\geq": "≥", r"\ge": "≥",
    r"\leq": "≤", r"\le": "≤", r"\pm": "±", r"\rightarrow": "→", r"\to": "→",
    r"\leftrightarrow": "↔", r"\%": "%",
}  # fmt: skip
URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+?(?=[\s)\]]|[.,;]?(?:\s|$))")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")

#: Removed from the first match to the end of the abstract (they only occur as trailers).
_TRAILERS = re.compile(
    r"(?:©|\(c\)\s*\d{4}|copyright\s*(?:©|\(c\)|\d{4})|this article is protected by copyright"
    r"|all rights reserved|how to cite this article|communicated by"
    r"|published by elsevier|john wiley & sons).*$",
    re.IGNORECASE,
)
#: Trial and review registry IDs; the sentence that states them is removed.
_REGISTRATION = re.compile(
    r"\b(?:NCT\d{8}|ISRCTN\d+|ChiCTR[\w-]+|CRD\d{8,}|DRKS\d+|ACTRN\d+|UMIN\d+)\b"
)
#: A short sentence holding a URL or registry ID is a note, not prose
#: ("Code is available at ...", "Trial registration: NCT01234567.").
_MAX_NOTE_WORDS = 25


def _drop_note_sentences(text: str) -> str:
    kept = []
    for sent in _SENTENCE.split(text):
        is_note = URL_PATTERN.search(sent) or _REGISTRATION.search(sent)
        if is_note and len(sent.split()) <= _MAX_NOTE_WORDS:
            continue
        kept.append(URL_PATTERN.sub("", sent))
    return " ".join(kept)


def _math(match: re.Match) -> str:
    """Inline math -> its symbol if it is a single symbol, else the placeholder."""
    inner = (match.group(1) or match.group(0).strip("$")).strip()
    if inner in _MATH_SYMBOLS:
        return _MATH_SYMBOLS[inner]
    if inner and not re.search(r"[A-Za-z0-9\\]", inner):  # "-", ">", "β", "ε"
        return inner
    return f" {MATH_PLACEHOLDER} "


def clean_abstract(text: str) -> str:
    """Return the abstract with markup, URLs and boilerplate removed."""
    text = normalise_whitespace(text)
    text = _TRAILERS.sub("", text)
    text = _drop_note_sentences(text)
    text = _LATEX_UNICODE.sub(lambda m: chr(int(m.group(1), 16)), text)
    text = _INLINE_MATH.sub(_math, text)
    text = _LATEX_TEXT_CMD.sub(r"\1", text)
    text = _LATEX_ESCAPE.sub(r"\1", text)
    text = _LATEX_CMD.sub("", text).replace("{", "").replace("}", "")
    # Re-attach punctuation left after a removed string ("at ." -> "at."), but not
    # a decimal point ("P < .001" stays as it is).
    text = re.sub(r"\s+([.,;:!?)])(?=\s|$)", r"\1", normalise_whitespace(text))
    text = re.sub(r"\(\s*\)", "", text)
    return normalise_whitespace(text)


_FUNCTION_WORDS = frozenset(
    "the of and to in is that for with as are was were this by on be we from it an which".split()
)
#: English papers have 17-35 % of these words, a Spanish one 0.1 % (docs/CORPUS.md §4).
_MIN_FUNCTION_WORD_SHARE = 0.10


def is_english(text: str) -> bool:
    """True if enough of the words are common English function words.

    arXiv has no language field: some papers have an English abstract on the website
    but a body in another language.
    """
    words = re.findall(r"[^\W\d_]+", text.lower())
    if not words:
        return False
    return sum(w in _FUNCTION_WORDS for w in words) / len(words) >= _MIN_FUNCTION_WORD_SHARE


#: arXiv has no publication-type field, so surveys are recognised from the title.
#: PubMed excludes reviews through its publication type instead (pubmed.EXCLUDED_TYPES).
_REVIEW_TITLE = re.compile(
    r"\b(?:survey|literature review|systematic review|scoping review|a review|review of"
    r"|tutorial|position paper|primer|overview of)\b",
    re.IGNORECASE,
)


def is_review_title(title: str) -> bool:
    """True if the title marks a survey, review, tutorial or position paper.

    arXiv stopped accepting unpublished CS review and position papers in late 2025
    (Elazar & Antoniak 2026), and review papers show more LLM text than research
    papers. Keeping them in early years only would bias the time series, so the
    sampler drops them in every year.
    """
    return bool(_REVIEW_TITLE.search(title or ""))

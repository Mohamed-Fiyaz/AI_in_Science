"""Formatting helpers shared by the Markdown reports (scripts/*_report.py)."""

from __future__ import annotations

import math


def rows(header: list[str], body: list[list]) -> list[str]:
    """A Markdown table as a list of lines, followed by a blank line."""
    out = ["| " + " | ".join(map(str, header)) + " |", "|" + "---|" * len(header)]
    return out + ["| " + " | ".join(map(str, r)) + " |" for r in body] + [""]


def num(v: float) -> str:
    """A value in its own unit with sensible precision (3 decimals below 1)."""
    if math.isnan(v):
        return "–"
    return f"{v:.3f}" if abs(v) < 1 else f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}"


def signed(v: float, digits: int = 2) -> str:
    """An effect size with its sign and a typographic minus."""
    return "–" if math.isnan(v) else f"{v:+.{digits}f}".replace("-", "−")


def p_text(p: float) -> str:
    return "–" if math.isnan(p) else "< 0.001" if p < 0.001 else f"{p:.3f}"


def size(delta: float) -> str:
    """Conventional labels for |Cliff's delta| (Romano et al. 2006)."""
    d = abs(delta)
    return (
        "negligible" if d < 0.147 else "small" if d < 0.33 else "medium" if d < 0.474 else "large"
    )

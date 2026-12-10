"""How much an AI intervention changed a text (benchmark only). See docs/metrics.md §1b.

These compare an output with *its own* original, so they exist only for the
controlled benchmark, never for the longitudinal corpus.
"""

from __future__ import annotations

import difflib
import re

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*%?")


def edit_ratio(original: str, edited: str) -> float:
    """Characters deleted plus characters added, divided by the original length.

    Park et al. (2026) use this "edit ratio" to measure editing intensity: it counts
    the volume of changed text, where a normalised edit distance counts the fewest
    operations and can understate a rewrite. 0 = unchanged; can exceed 1.
    """
    if not original:
        return float("nan")
    ops = difflib.SequenceMatcher(None, original, edited, autojunk=False).get_opcodes()
    deleted = sum(i2 - i1 for tag, i1, i2, _, _ in ops if tag in ("delete", "replace"))
    added = sum(j2 - j1 for tag, _, _, j1, j2 in ops if tag in ("insert", "replace"))
    return (deleted + added) / len(original)


def number_recall(original: str, edited: str) -> float:
    """Share of the numbers in the original that still appear in the output.

    A factual-preservation check: proofread and rewrite are told to keep every number;
    a missing number in generate means the facts step lost it. NaN if none.
    """
    numbers = _NUMBER.findall(original)
    if not numbers:
        return float("nan")
    kept = set(_NUMBER.findall(edited))
    return sum(n in kept for n in numbers) / len(numbers)

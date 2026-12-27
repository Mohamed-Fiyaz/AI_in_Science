"""Diagnostic: marker-word rate in a larger sample of CS abstracts per year.

The pilot (4 CS abstracts per year) showed no marker words at all in 2026. This
draws a bigger, independent sample (different seed, cached arXiv calls) to tell
sampling noise from a real change, and lists which stems match each year.
Nothing here feeds the pilot corpus. The last sampled day is fixed (``--until``):
for the unfinished year 2026 a later end date draws other days and other papers.

    .venv/bin/python scripts/check_markers.py --per-category 20 --years 2022 2024 2025 2026
"""

import argparse
from collections import Counter
from datetime import date

import numpy as np
import pandas as pd

from aiscience.analysis.stats import bootstrap_ci
from aiscience.data import arxiv
from aiscience.metrics.statistical import MARKER_STEMS, marker_rate, tokenize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--categories", nargs="+", default=["cs.CL", "cs.LG"])
    parser.add_argument("--years", nargs="+", type=int, default=[2022, 2024, 2025, 2026])
    parser.add_argument("--per-category", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)  # differs from the pilot seed
    parser.add_argument("--until", type=date.fromisoformat, default=date(2026, 12, 11),
                        help="last day sampled (the date of the run in docs/metrics.md §6)")
    args = parser.parse_args()

    rows = []
    for year in args.years:
        for cat in args.categories:
            df = arxiv.sample(cat, year, args.per_category, args.seed, max_days_tried=120,
                               until=args.until)
            for text in df["abstract"]:
                tokens = tokenize(text)
                hits = [next(s for s in MARKER_STEMS if t.startswith(s)) for t in tokens
                        if t.startswith(MARKER_STEMS)]  # fmt: skip
                rows.append({"year": year, "category": cat, "rate": marker_rate(tokens),
                             "any": bool(hits), "hits": hits})  # fmt: skip
    res = pd.DataFrame(rows)
    print(f"\n{'year':<6}{'n':>4}{'rate/1k':>9}{'95% CI':>16}{'share with ≥1':>15}  top stems")
    for year, g in res.groupby("year"):
        lo, hi = bootstrap_ci(g["rate"].to_numpy(), np.mean)
        top = Counter(h for hs in g["hits"] for h in hs).most_common(5)
        print(f"{year:<6}{len(g):>4}{g['rate'].mean():>9.2f}{f'[{lo:.2f}, {hi:.2f}]':>16}"
              f"{g['any'].mean():>15.0%}  {', '.join(f'{s} {c}' for s, c in top)}")  # fmt: skip


if __name__ == "__main__":
    main()

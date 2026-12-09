"""Write a local HTML page showing every base abstract next to its AI versions.

    .venv/bin/python scripts/view_interventions.py --corpus pilot
    open data/processed/pilot_interventions.html

For each pre-ChatGPT abstract: the original, then per condition and model the AI
version. Proofread and rewrite versions mark words removed from (red, struck
through) and added to (green) the original; generate versions show the facts
they were written from. The page contains paper abstracts, so it is written to
data/ (git-ignored) and is not meant to be published.
"""

from __future__ import annotations

import argparse
import difflib
import html
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_intervention import select_base  # noqa: E402

from aiscience.intervention.runner import CONDITIONS, load_outputs  # noqa: E402

CSS = """
body { font: 15px/1.55 -apple-system, system-ui, sans-serif; color: #191919;
       max-width: 1100px; margin: 2rem auto; padding: 0 1rem; }
h1 { font-size: 1.5rem; } h2 { font-size: 1.15rem; margin: 0 0 .3rem; }
.paper { border-top: 1px solid #e5e5e5; padding: 1.5rem 0; }
.meta, .note { color: #666; font-size: .85rem; }
details { margin: .6rem 0; } summary { cursor: pointer; font-weight: 600; }
.version { margin: .5rem 0 .9rem 1rem; }
.label { font-size: .85rem; color: #666; }
del { color: #b3261e; background: #fbe9e7; }
ins { color: #1b6e3a; background: #e6f4ea; text-decoration: none; }
.facts { white-space: pre-wrap; font-size: .9rem; color: #444;
         background: #f6f6f6; padding: .5rem .7rem; border-radius: 4px; }
nav a { margin-right: .6rem; font-size: .9rem; }
"""


def word_diff(original: str, new: str) -> str:
    """HTML of ``new`` with words removed from / added to ``original`` marked."""
    a, b = original.split(), new.split()
    parts = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op in ("delete", "replace"):
            parts.append(f"<del>{html.escape(' '.join(a[i1:i2]))}</del>")
        if op in ("insert", "replace"):
            parts.append(f"<ins>{html.escape(' '.join(b[j1:j2]))}</ins>")
        if op == "equal":
            parts.append(html.escape(" ".join(a[i1:i2])))
    return " ".join(parts)


def render(base: pd.DataFrame, outputs: pd.DataFrame) -> str:
    models = sorted(outputs["model"].unique())
    nav = " ".join(
        f'<a href="#{html.escape(r.id)}">{html.escape(r.id)}</a>' for r in base.itertuples()
    )
    body = [
        "<h1>AI interventions on pre-ChatGPT abstracts</h1>",
        f'<p class="note">{len(base)} abstracts · models: {", ".join(models)} · '
        "proofread/rewrite: <del>removed</del> <ins>added</ins> vs. the original</p>",
        f"<nav>{nav}</nav>",
    ]
    for r in base.itertuples():
        mine = outputs[outputs["orig_id"] == r.id]
        body.append(f'<section class="paper" id="{html.escape(r.id)}">')
        body.append(f"<h2>{html.escape(r.title)}</h2>")
        body.append(
            f'<div class="meta">{html.escape(r.id)} · {html.escape(r.domain)} · {r.year} · '
            f"{len(mine)} of {len(models) * len(CONDITIONS)} AI versions</div>"
        )
        body.append(
            f"<details open><summary>Original</summary><p>{html.escape(r.abstract)}</p></details>"
        )
        for condition in CONDITIONS:
            rows = mine[mine["condition"] == condition].sort_values("model")
            body.append(f"<details><summary>{condition} ({len(rows)} models)</summary>")
            for o in rows.itertuples():
                text = (
                    html.escape(o.text)
                    if condition == "generate"
                    else word_diff(r.abstract, o.text)
                )
                facts = getattr(o, "facts", None)
                if condition == "generate" and isinstance(facts, str) and facts:
                    given = f"Facts given to the model:\n{html.escape(facts)}"
                    text = f'<div class="facts">{given}</div><p>{text}</p>'
                served = getattr(o, "model_version", "") or ""
                body.append(
                    f'<div class="version"><div class="label">{html.escape(o.model)}'
                    f" (served: {html.escape(served)})</div><p>{text}</p></div>"
                )
            body.append("</details>")
        body.append("</section>")
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        "<title>AI interventions</title>"
        f"<style>{CSS}</style></head><body>{''.join(body)}</body></html>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default="pilot")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    corpus = pd.read_parquet(ROOT / "data" / "processed" / f"{args.corpus}_corpus.parquet")
    base = select_base(corpus, None, args.seed)
    outputs = load_outputs(ROOT / "data" / "interim" / "intervention" / f"{args.corpus}.jsonl")
    outputs = outputs[outputs["orig_id"].isin(base["id"])]

    out = ROOT / "data" / "processed" / f"{args.corpus}_interventions.html"
    out.write_text(render(base, outputs), encoding="utf-8")
    print(f"{len(outputs)} AI versions of {len(base)} abstracts -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""Export the AI-intervention outputs for the interactive viewer.

    .venv/bin/python scripts/view_interventions.py --corpus pilot
    open reports/interventions.html            # add ?corpus=<name> for another corpus

The viewer (reports/interventions.html) is a fixed page that renders everything in
the browser from a data file this script writes: data/processed/<corpus>_interventions.js.
For each pre-ChatGPT abstract it holds the original, every AI version (with model,
served version and, for generate, the extracted facts) and, when the pilot report
has been run, each version's metric changes against the original.

The data file contains paper abstracts, so it lives in data/ (git-ignored) and is
not published; the page itself contains no data.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_intervention import select_base  # noqa: E402

from aiscience.intervention.runner import CONDITIONS, load_outputs  # noqa: E402

# Metric changes shown per AI version: column -> label (see docs/metrics.md).
DELTAS = {
    "marker_rate": "marker words / 1k",
    "mattr": "MATTR",
    "flesch_kincaid_grade": "FK grade",
    "passive_rate": "passive share",
    "sent_len_mean": "sentence length",
}


def metric_deltas(corpus: str) -> dict[tuple[str, str, str], dict[str, float]]:
    """(orig_id, served model, condition) -> metric change vs. the original abstract."""
    path = ROOT / "data" / "processed" / f"{corpus}_metrics.parquet"
    if not path.exists():
        return {}
    m = pd.read_parquet(path)
    m = m[m["level"] == "abstract"]
    orig = m[m["condition"] == "original"].set_index("orig_id")[list(DELTAS)]
    ai = m[m["condition"] != "original"]
    out = {}
    for r in ai.itertuples():
        if r.orig_id in orig.index:
            base = orig.loc[r.orig_id]
            out[(r.orig_id, r.model, r.condition)] = {
                k: round(float(getattr(r, k) - base[k]), 4) for k in DELTAS
            }
    return out


def _str(value) -> str | None:
    return value if isinstance(value, str) and value else None


def build(corpus_name: str, seed: int) -> dict:
    corpus = pd.read_parquet(ROOT / "data" / "processed" / f"{corpus_name}_corpus.parquet")
    base = select_base(corpus, None, seed)
    outputs = load_outputs(ROOT / "data" / "interim" / "intervention" / f"{corpus_name}.jsonl")
    outputs = outputs[outputs["orig_id"].isin(base["id"])]
    deltas = metric_deltas(corpus_name)

    versions = []
    for o in outputs.itertuples():
        served = _str(getattr(o, "model_version", None)) or o.model
        versions.append(
            {
                "orig_id": o.orig_id,
                "condition": o.condition,
                "model": o.model,
                "served": served,
                "requested": _str(getattr(o, "requested_model", None)) or o.model,
                "text": o.text,
                "facts": _str(getattr(o, "facts", None)),
                "timestamp": _str(getattr(o, "timestamp", None)),
                "deltas": deltas.get((o.orig_id, served, o.condition)),
            }
        )
    papers = [
        {"id": r.id, "title": r.title, "domain": r.domain, "year": int(r.year),
         "abstract": r.abstract}
        for r in base.itertuples()
    ]  # fmt: skip
    return {
        "corpus": corpus_name,
        "generated": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "conditions": list(CONDITIONS),
        "models": sorted(outputs["model"].unique().tolist()),
        "delta_labels": DELTAS,
        "papers": papers,
        "versions": versions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default="pilot")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    data = build(args.corpus, args.seed)
    out = ROOT / "data" / "processed" / f"{args.corpus}_interventions.js"
    # A script file (not .json) so the page can load it from disk without a server.
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out.write_text(f"window.INTERVENTIONS = {payload};\n", encoding="utf-8")
    old = ROOT / "data" / "processed" / f"{args.corpus}_interventions.html"
    old.unlink(missing_ok=True)  # the previous, static version of the viewer
    print(
        f"{len(data['versions'])} AI versions of {len(data['papers'])} abstracts -> "
        f"{out.relative_to(ROOT)}\nOpen reports/interventions.html"
        + ("" if args.corpus == "pilot" else f"?corpus={args.corpus}")
    )


if __name__ == "__main__":
    main()

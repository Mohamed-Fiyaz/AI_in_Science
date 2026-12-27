"""Export the AI-intervention outputs for the interactive viewer.

    .venv/bin/python scripts/view_interventions.py --corpus benchmark
    open reports/interventions.html            # add ?corpus=pilot for the pilot

The viewer (reports/interventions.html) is a fixed page that renders everything in
the browser from a data file this script writes: data/processed/<corpus>_interventions.js.
For each pre-ChatGPT abstract it holds the original, every AI version (with model,
served version and, for generate, the extracted facts) and each version's metric
changes against the original, read from data/processed/<corpus>_metrics.parquet
(written by scripts/pilot_report.py or scripts/benchmark_report.py).

Outputs are read from data/interim/intervention/<corpus>.jsonl or, for runs with one
file per model, <corpus>-*.jsonl.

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

from aiscience.analysis.benchmark import combine_outputs, drop_non_answers  # noqa: E402

# Display order; conditions without outputs in a corpus are left out.
CONDITIONS = ("proofread", "rewrite", "rewrite_avoid", "generate")

# Metric changes shown per AI version: column -> label (see docs/metrics.md).
DELTAS = {
    "marker_rate": "marker words / 1k",
    "mattr": "MATTR",
    "flesch_kincaid_grade": "FK grade",
    "passive_rate": "passive share",
    "sent_len_mean": "sentence length",
    "derived_marker_rate": "derived AI words / 1k",
}


def metric_deltas(corpus: str) -> dict[tuple[str, str, str], dict[str, float]]:
    """(orig_id, served model, condition) -> metric change vs. the original abstract."""
    path = ROOT / "data" / "processed" / f"{corpus}_metrics.parquet"
    if not path.exists():
        return {}
    m = pd.read_parquet(path)
    m = m[m["level"] == "abstract"]
    cols = [c for c in DELTAS if c in m]
    orig = m[m["condition"] == "original"].set_index("orig_id")[cols]
    ai = m[m["condition"] != "original"]
    out = {}
    for r in ai.itertuples():
        if r.orig_id in orig.index:
            base = orig.loc[r.orig_id]
            out[(r.orig_id, r.model, r.condition)] = {
                k: round(float(getattr(r, k) - base[k]), 4) for k in cols
            }
    return out


def output_files(corpus: str) -> list[Path]:
    """The corpus's output file, or its per-model files (<corpus>-<model>.jsonl)."""
    folder = ROOT / "data" / "interim" / "intervention"
    single = folder / f"{corpus}.jsonl"
    files = [single] if single.exists() else sorted(folder.glob(f"{corpus}-*.jsonl"))
    if not files:
        raise SystemExit(f"No outputs for corpus {corpus!r} in {folder.relative_to(ROOT)}")
    return files


def _str(value) -> str | None:
    return value if isinstance(value, str) and value else None


def build(corpus_name: str, seed: int) -> dict:
    corpus = pd.read_parquet(ROOT / "data" / "processed" / f"{corpus_name}_corpus.parquet")
    base = select_base(corpus, None, seed)
    outputs = combine_outputs(pd.read_json(p, lines=True) for p in output_files(corpus_name))
    outputs = outputs[outputs["orig_id"].isin(base["id"])]
    outputs, dropped = drop_non_answers(outputs, base.set_index("id")["abstract"])
    if len(dropped):
        print(f"left out {len(dropped)} non-answer(s), e.g. {dropped['text'].iloc[0]!r}")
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
                "deltas": deltas.get((o.orig_id, served, o.condition))
                or deltas.get((o.orig_id, o.model, o.condition)),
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
        "conditions": [c for c in CONDITIONS if c in set(outputs["condition"])],
        "models": sorted(outputs["model"].unique().tolist()),
        "delta_labels": DELTAS,
        "papers": papers,
        "versions": versions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default="benchmark")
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
        + ("" if args.corpus == "benchmark" else f"?corpus={args.corpus}")
    )


if __name__ == "__main__":
    main()

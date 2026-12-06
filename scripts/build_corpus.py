"""Sample a corpus from arXiv and PubMed as described by a YAML config.

Writes the corpus to data/processed/<name>_corpus.parquet and the list of IDs to
configs/manifests/<name>_ids.csv (the manifest is committed; the data is not).

    .venv/bin/python scripts/build_corpus.py configs/pilot.yaml
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

from aiscience.data import arxiv, pubmed
from aiscience.data.schema import to_corpus

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")

    cfg = yaml.safe_load(args.config.read_text())
    name = args.config.stem
    f = cfg["filters"]
    parts = []
    for year in cfg["years"]:
        for category, n in cfg.get("arxiv", {}).items():
            print(f"arXiv  {category:<25} {year}: sampling {n}")
            parts.append(
                arxiv.sample(
                    category,
                    year,
                    n,
                    cfg["seed"],
                    f["max_revision_days"],
                    f["min_words"],
                    f["max_words"],
                )  # fmt: skip
            )
        for mesh, n in cfg.get("pubmed", {}).items():
            print(f"PubMed {mesh:<25} {year}: sampling {n}")
            parts.append(pubmed.sample(mesh, year, n, cfg["seed"], f["min_words"], f["max_words"]))

    corpus = to_corpus(pd.concat(parts, ignore_index=True))
    out = ROOT / "data" / "processed" / f"{name}_corpus.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    corpus.to_parquet(out, index=False)

    manifest = ROOT / "configs" / "manifests" / f"{name}_ids.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    corpus[["id", "source", "domain", "category", "year"]].to_csv(manifest, index=False)

    print(f"\n{len(corpus)} abstracts -> {out.relative_to(ROOT)}")
    print(corpus.groupby(["domain", "year"]).size().to_string())


if __name__ == "__main__":
    main()

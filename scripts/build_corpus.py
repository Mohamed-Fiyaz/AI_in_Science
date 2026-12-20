"""Sample a corpus from arXiv and PubMed as described by a YAML config.

Writes the corpus (one row per paper, with its abstract) to
data/processed/<name>_corpus.parquet and the list of IDs to
configs/manifests/<name>_ids.csv (the manifest is committed; the data is not).

    .venv/bin/python scripts/build_corpus.py configs/pilot.yaml
    .venv/bin/python scripts/build_corpus.py configs/main.yaml
    .venv/bin/python scripts/build_corpus.py configs/benchmark.yaml   # after main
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
    full = bool(f.get("require_fulltext", False))
    # IDs that must not be sampled: papers already picked in another cell (an
    # article can carry two sampled MeSH terms) and, for a held-out set, every
    # paper of the corpora listed under exclude_manifests.
    taken: set[str] = set()
    for manifest in cfg.get("exclude_manifests", []):
        taken |= set(pd.read_csv(ROOT / manifest)["id"])
    if taken:
        print(f"excluding {len(taken)} papers listed in {cfg['exclude_manifests']}")
    parts = []
    for year in cfg["years"]:
        for category, n in cfg.get("arxiv", {}).items():
            print(f"arXiv  {category:<25} {year}: sampling {n}")
            parts.append(
                arxiv.sample(
                    category, year, n, cfg["seed"],
                    max_revision_days=f["max_revision_days"],
                    min_words=f["min_words"], max_words=f["max_words"],
                    require_fulltext=full,
                    exclude_reviews=bool(f.get("exclude_reviews", False)), exclude=taken,
                    until=cfg.get("until"),
                )
            )  # fmt: skip
            taken |= set(parts[-1]["id"])
        for mesh, n in cfg.get("pubmed", {}).items():
            print(f"PubMed {mesh:<25} {year}: sampling {n}")
            parts.append(
                pubmed.sample(
                    mesh, year, n, cfg["seed"],
                    min_words=f["min_words"], max_words=f["max_words"],
                    require_fulltext=full, exclude=taken, until=cfg.get("until"),
                )
            )  # fmt: skip
            taken |= set(parts[-1]["id"])

    corpus = to_corpus(pd.concat(parts, ignore_index=True))
    if f.get("v1_abstracts", False):
        corpus = arxiv.use_v1_abstracts(corpus)
        revised = corpus[corpus["version"] > 1]
        print(
            "abstracts of revised arXiv papers:",
            revised["abstract_version"].value_counts().to_dict(),
        )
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

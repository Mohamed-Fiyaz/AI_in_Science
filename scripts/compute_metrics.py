"""Compute every per-text metric for a corpus at all three text levels (slow step).

    .venv/bin/python scripts/compute_metrics.py --corpus main

Reads data/processed/<corpus>_corpus.parquet and <corpus>_fulltext.parquet. Writes:
  data/processed/<corpus>_metrics.parquet      one row per paper and text level
  data/processed/<corpus>_embeddings.npz       unit vectors, one array per level (same order)
Figures and tables are made separately by scripts/longitudinal_report.py.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aiscience.data.schema import CHATGPT_RELEASE
from aiscience.metrics import semantic, text_features

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def level_texts(corpus: pd.DataFrame, sections: pd.DataFrame) -> dict[str, pd.Series]:
    """Text per paper id for the levels abstract, fulltext (all sections) and intro."""

    def joined(part: pd.DataFrame) -> pd.Series:
        text = part.sort_values(["id", "section_idx"]).groupby("id")["text"].apply("\n\n".join)
        return text.reindex([i for i in corpus["id"] if i in text.index])

    return {
        "abstract": corpus.set_index("id")["abstract"],
        "fulltext": joined(sections),
        "intro": joined(sections[sections["section_type"] == "intro"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default="main")
    name = parser.parse_args().corpus

    corpus = pd.read_parquet(PROCESSED / f"{name}_corpus.parquet")
    corpus["post_chatgpt"] = corpus["v1_date"] >= pd.Timestamp(CHATGPT_RELEASE)
    sections = pd.read_parquet(PROCESSED / f"{name}_fulltext.parquet")
    meta = corpus.set_index("id")[["domain", "category", "year", "v1_date", "post_chatgpt"]]

    tables, vectors = [], {}
    for level, texts in level_texts(corpus, sections).items():
        print(f"{level}: {len(texts)} texts", flush=True)
        table = meta.loc[texts.index].reset_index().assign(level=level)
        table = pd.concat([table, text_features(texts.tolist())], axis=1)
        is_short = level == "abstract"
        emb = (semantic.embed if is_short else semantic.embed_long)(texts.tolist())
        if is_short:
            table = pd.concat([table, semantic.sentence_features(texts.tolist())], axis=1)
        # Typicality: similarity to the nearest papers of the same subdomain and year.
        for idx in table.groupby(["category", "year"]).indices.values():
            table.loc[idx, "knn_similarity"] = semantic.knn_similarity(emb[idx])
        vectors[level] = emb
        tables.append(table)

    out = pd.concat(tables, ignore_index=True)
    out.to_parquet(PROCESSED / f"{name}_metrics.parquet", index=False)
    np.savez_compressed(PROCESSED / f"{name}_embeddings.npz", **vectors)
    print(f"{len(out)} rows -> data/processed/{name}_metrics.parquet")


if __name__ == "__main__":
    main()

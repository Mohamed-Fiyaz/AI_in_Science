"""Download, clean and store the full text of every paper in a corpus.

Reads data/processed/<corpus>_corpus.parquet and writes
data/processed/<corpus>_fulltext.parquet with one row per section
(id, section_idx, section_title, section_type, n_words, text). Raw HTML/XML is
cached under data/raw/fulltext_*/, so a re-run makes no new requests. A status
manifest (configs/manifests/<corpus>_fulltext.csv) is committed so the full
study can check that every paper was found.

    .venv/bin/python scripts/fetch_fulltext.py --corpus pilot
"""

import argparse
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from aiscience.data import fulltext

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default="pilot")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")

    corpus = pd.read_parquet(ROOT / "data" / "processed" / f"{args.corpus}_corpus.parquet")
    rows, status = [], []
    for i, rec in enumerate(corpus.to_dict("records"), 1):
        sections = fulltext.fetch(rec)
        n_words = sum(s["n_words"] for s in sections)
        ok = n_words >= fulltext.MIN_FULLTEXT_WORDS
        status.append({"id": rec["id"], "n_sections": len(sections), "n_words": n_words,
                       "status": "ok" if ok else "missing"})  # fmt: skip
        if ok:
            rows += [{"id": rec["id"], **s} for s in sections]
        print(f"[{i:>3}/{len(corpus)}] {rec['id']:<22} {len(sections):>2} sections "
              f"{n_words:>6} words  {'ok' if ok else 'MISSING'}")  # fmt: skip

    out = ROOT / "data" / "processed" / f"{args.corpus}_fulltext.parquet"
    pd.DataFrame(rows).to_parquet(out, index=False)
    st = pd.DataFrame(status)
    st.to_csv(ROOT / "configs" / "manifests" / f"{args.corpus}_fulltext.csv", index=False)

    ok = st[st.status == "ok"]
    print(f"\n{len(ok)}/{len(st)} papers with full text -> {out.relative_to(ROOT)}")
    print(f"words per paper: median {ok.n_words.median():.0f} "
          f"(min {ok.n_words.min()}, max {ok.n_words.max()}); "
          f"sections per paper: median {ok.n_sections.median():.0f}")  # fmt: skip


if __name__ == "__main__":
    main()

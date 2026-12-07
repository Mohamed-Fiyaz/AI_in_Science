# Data

Nothing in this folder is committed except this file. Corpora are reproduced
from the ID manifests in `configs/` with the collection scripts.

- `raw/`: cached API responses, never edited by hand: `arxiv/`, `pubmed/`
  (metadata and abstracts), `fulltext_arxiv/` (v1 HTML), `fulltext_pmc/` (JATS XML)
- `interim/`: intermediate outputs, e.g. `intervention/<corpus>.jsonl` (AI versions
  of abstracts with provenance)
- `processed/`: `<corpus>_corpus.parquet` (one row per paper, with abstract),
  `<corpus>_fulltext.parquet` (one row per cleaned section) and
  `<corpus>_metrics.parquet` (one row per text and level)

Column descriptions: `docs/OVERVIEW.md` §4.

A corpus card (sources, filters, exclusion counts, per-year/per-domain counts)
is added here once the longitudinal corpus is frozen (full study).

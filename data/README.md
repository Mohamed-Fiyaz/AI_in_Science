# Data

Nothing in this folder is committed except this file. Corpora are reproduced
from the ID manifests in `configs/` with the collection scripts.

- `raw/`: cached API responses (arXiv, NCBI), never edited by hand
- `interim/`: parsed and filtered abstracts
- `processed/`: final corpora and metric tables (Parquet)

A corpus card (sources, filters, exclusion counts, per-year/per-domain counts)
is added here once the longitudinal corpus is frozen (Phase 2).

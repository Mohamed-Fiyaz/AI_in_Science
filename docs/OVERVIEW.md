# Repository overview

This guide covers what every part of the repository does, which data it produces, and how to read each figure. Metric definitions are in [`metrics.md`](metrics.md), the full pilot write-up is in [`PILOT.md`](PILOT.md), and the dated project log is in [`PROGRESS.md`](PROGRESS.md).

The project answers two questions:
- **RQ1:** how have the statistical, linguistic and semantic characteristics of *scientific papers* changed from 2020 to 2026?
- **RQ2:** how do proofreading, rewriting and generation by LLMs change those same characteristics?

RQ1 uses **full papers and their abstracts**. RQ2 (the AI-intervention benchmark) uses **abstracts only**.

## 1. Pipeline

```mermaid
flowchart LR
    cfg[configs/pilot.yaml] --> build[scripts/build_corpus.py]
    build -->|abstracts + metadata| corpus[(data/processed/pilot_corpus.parquet)]
    build --> manifest[configs/manifests/pilot_ids.csv]
    corpus --> fetch[scripts/fetch_fulltext.py]
    fetch -->|sections| ft[(data/processed/pilot_fulltext.parquet)]
    corpus --> inter[scripts/run_intervention.py]
    icfg[configs/intervention.yaml] --> inter
    inter -->|AI versions of pre-2022 abstracts| jsonl[(data/interim/intervention/pilot.jsonl)]
    corpus --> report[scripts/pilot_report.py]
    ft --> report
    jsonl --> report
    report --> metrics[(data/processed/pilot_metrics.parquet)]
    report --> figs[reports/figures/*.png]
    report --> summary[reports/pilot_summary.md]
```

Reproduce the whole pilot (needs `.env` with the free `GROQ_API_KEY` and `GEMINI_API_KEY`; see the README's Setup section):

```bash
.venv/bin/python scripts/build_corpus.py configs/pilot.yaml    # sample 56 papers (2020–2026)
.venv/bin/python scripts/fetch_fulltext.py --corpus pilot       # download + clean full texts
.venv/bin/python scripts/run_intervention.py --corpus pilot     # AI conditions on abstracts
.venv/bin/python scripts/pilot_report.py --corpus pilot         # metrics, figures, tables
```

Every API response is cached under `data/raw/`, so re-running costs no requests. The full study uses the same commands with its own config (e.g. `configs/main.yaml` → `--corpus main`).

## 2. Code: `src/aiscience/`

| Module | Purpose | Key functions |
|---|---|---|
| `data/http.py` | Rate-limited GET with an on-disk cache keyed by URL + parameters. API keys are sent but never part of the cache key | `cached_get` |
| `data/schema.py` | Corpus columns, the ChatGPT cutoff date (30.11.2022), validation | `CHATGPT_RELEASE`, `to_corpus` |
| `data/arxiv.py` | Samples CS papers per primary category and year from the arXiv API (random weekdays, one paper per day). Keeps the v1 and last-revision dates, and drops papers revised long after v1 or revised after ChatGPT if written before it | `sample`, `fetch_day`, `is_clean_version` |
| `data/pubmed.py` | Samples biomedical research articles per MeSH term and year through NCBI E-utilities. Excludes reviews, editorials, case reports etc. With `require_fulltext`, only PMC open-access articles qualify | `sample`, `build_query`, `parse_efetch` |
| `data/fulltext.py` | Downloads full texts (arXiv v1 HTML; PMC open-access JATS XML) and keeps only running prose, split into typed sections (intro, methods, results, …) | `fetch`, `parse_arxiv_html`, `parse_pmc_xml`, `section_type`, `has_fulltext` |
| `metrics/statistical.py` | Tokenizer, marker-word rate (frozen 36-stem list `v0`), MATTR, MTLD, Jensen–Shannon divergence | `statistical_features`, `MARKER_STEMS` |
| `metrics/linguistic.py` | spaCy-based sentence length, POS shares, noun/verb ratio, nominalisation, passive voice, dependency depth, hedges/boosters; `textstat` readability | `linguistic_features` |
| `metrics/semantic.py` | MiniLM sentence embeddings; long texts are embedded in ≤200-word chunks and averaged. Dispersion (convergence), centroid distance, AI-direction projection | `embed`, `embed_long`, `dispersion` |
| `metrics/__init__.py` | All per-text features (statistical + linguistic) as one table | `text_features` |
| `intervention/providers.py` | Thin wrappers for Groq (gpt-oss-120b, Qwen) and Google Gemini that return text plus provenance (served model version, tokens, request ID) | `call_groq`, `call_google` |
| `intervention/runner.py` | Applies proofread / rewrite / generate (two-step: extract facts, then write from title + facts) to each abstract. Appends JSONL, resumes and retries failures, throttles for free tiers | `run`, `run_one`, `load_outputs` |
| `analysis/stats.py` | Bootstrap confidence intervals and Cliff's δ effect size | `bootstrap_ci`, `cliffs_delta` |

## 3. Scripts, configs, tests

| Path | What it does / holds |
|---|---|
| `scripts/build_corpus.py` | Samples the corpus described by a config; writes the corpus Parquet and the ID manifest |
| `scripts/fetch_fulltext.py` | Fetches and cleans full texts for a corpus; writes section table + status manifest |
| `scripts/run_intervention.py` | Runs the AI conditions on balanced pre-ChatGPT abstracts. `--only groq`, `--list-groq-models`, `--list-gemini-models` |
| `scripts/view_interventions.py` | Exports the AI outputs (with each version's metric changes) to `data/processed/<corpus>_interventions.js` for the viewer `reports/interventions.html`. The data file stays local (it contains paper abstracts). |
| `reports/interventions.html` | Interactive viewer, no data inside: loads the exported file and shows each base abstract next to all its AI versions, with filters (search, domain, condition, model), word-level differences for proofread/rewrite, the facts used for generate, and metric-change chips. Open it directly in a browser. |
| `scripts/pilot_report.py` | Computes all metrics at three text levels and writes figures + `reports/pilot_summary.md` |
| `scripts/check_markers.py` | Diagnostic: marker-word rate in a larger independent sample of CS abstracts per year |
| `configs/pilot.yaml` | Pilot sampling: seed, years 2020–2026, categories / MeSH terms, filters |
| `configs/intervention.yaml` | Models (with free-tier throttles), system prompt and condition prompts |
| `configs/manifests/` | Committed IDs that define the frozen corpora (`pilot_ids.csv`) and full-text status (`pilot_fulltext.csv`) |
| `tests/` | Offline unit tests (no network): data parsing, full-text cleaning, metrics on toy strings, intervention runner with fake providers |
| `notebooks/` | Exploration only; reusable logic lives in `src/` |

## 4. Data products (not committed; rebuilt by the scripts)

| File | One row per | Main columns |
|---|---|---|
| `data/raw/<source>/*.txt` | API response | raw XML / JSON / HTML, named by request hash |
| `data/processed/pilot_corpus.parquet` | paper | `id, source, domain, category, year, v1_date, last_date, title, abstract` (+ `pmcid`, `mesh`, `journal` for PubMed) |
| `data/processed/pilot_fulltext.parquet` | paper section | `id, section_idx, section_title, section_type, n_words, text` |
| `data/interim/intervention/pilot.jsonl` | AI output | `orig_id, condition, provider, model, model_version, prompt_id, facts (generate), text, stop_reason, tokens, request_id, timestamp` (failed calls carry `error`) |
| `data/processed/pilot_metrics.parquet` | text × level | `id, orig_id, domain, year, condition, model, post_chatgpt, level` + every metric column |

`level` is `abstract`, `fulltext` (all prose sections) or `intro` (introduction-type sections). `condition` is `original` for human texts, or one of `proofread / rewrite / generate`.

## 5. Figures (`reports/figures/`)

All figures show individual papers as faint dots and group means as solid markers, with *n* in the title. With 4 papers per domain and year, the pilot validates the pipeline; it does not support statistical claims.

### `pilot_longitudinal_abstract.png` and `pilot_longitudinal_fulltext.png`
Yearly mean of six key metrics per domain, 2020–2026. The dashed line marks ChatGPT's release.
- **How to read:** a level shift after the line, in the direction the AI benchmark predicts, is evidence for AI influence. A gradual slope before it is ordinary language drift.
- **Currently:**
  - Marker words rise after 2022 in both domains, and passive voice falls in CS.
  - Full-paper trajectories are smoother than abstract ones, because each point averages ~3,800 words instead of ~200.

![](../reports/figures/pilot_longitudinal_abstract.png)
![](../reports/figures/pilot_longitudinal_fulltext.png)

### `pilot_levels.png`
Cliff's δ between post- and pre-ChatGPT papers for each metric, comparing abstracts (blue) with full papers (orange) of the *same* papers.
- **How to read:** δ ranges from −1 to 1. Values above 0 mean the metric is higher after ChatGPT; 0.33 counts as a medium effect and 0.47 as large.
- **Currently:** full papers show the same directions as abstracts, but larger (biomed marker words: δ 0.55 vs 0.04). This supports analysing full papers.

![](../reports/figures/pilot_levels.png)

### `pilot_embeddings.png`
Abstract embeddings projected onto their first two principal components. Colour = pre/post ChatGPT, shape = domain.
- **How to read:** PC1 separates the domains, so the embeddings capture topic. Convergence must therefore be measured within a domain and topic.

![](../reports/figures/pilot_embeddings.png)

### `pilot_intervention.png`
Change of each metric between an original pre-ChatGPT abstract and its AI version, per condition and model.
- **How to read:** 0 = unchanged. Proofread should stay near 0 (control); rewrite and generate should move in the same direction as the post-2022 shift.
- **Currently:** proofread stays at ≈ 0 on every metric. Under generate, all three models raise marker words, lexical diversity and reading grade, and lower passive voice. Rewrite moves the same four metrics in the same directions, less strongly; on average gpt-oss adds the fewest marker words, Qwen the most. Sentence length and noun/verb ratio do not move consistently. *n* = 20 abstracts per model (those all three models have completed).

![](../reports/figures/pilot_intervention.png)

### `pilot_preservation.png`
Cosine similarity of each AI version to its original (content preservation).
- **Currently:** proofread ≈ 0.998 > rewrite ≈ 0.95–0.97 > generate ≈ 0.85–0.89. The three conditions form the intended ladder of intervention strength.

![](../reports/figures/pilot_preservation.png)

## 6. Tables
`reports/pilot_tables.md`: curated results tables, generated with the figures: what the pilot did, sample per year, metric definitions, RQ1 before/after effects (Cliff's δ with bootstrap CIs) and means, RQ2 similarity and metric changes per model and condition, a comparison of the AI effects with the real-paper effects, semantic dispersion per year, and the marker-word side study.

`reports/pilot_summary.md`: all raw tables, generated with the figures:
- Corpus counts per level.
- Full-text coverage (words and sections per paper, section types).
- Yearly means per level.
- Pre/post effects per level and metric.
- Semantic dispersion per year and level.
- Intervention deltas per model and condition.
- Token usage, and requested vs. served model versions.

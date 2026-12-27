# Repository overview

This guide covers what every part of the repository does, which data it produces, and how to read each figure. Metric definitions are in [`metrics.md`](metrics.md), how the corpus is built is in [`CORPUS.md`](CORPUS.md), the full pilot write-up is in [`PILOT.md`](PILOT.md), and the dated project log is in [`PROGRESS.md`](PROGRESS.md).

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
| `data/http.py` | Rate-limited GET with an on-disk cache keyed by URL + parameters. API keys are sent but never part of the cache key. Retries rate limits and server errors (NCBI also temporary 400s); errors are never cached | `cached_get` |
| `data/schema.py` | Corpus columns, the ChatGPT cutoff date (30.11.2022), validation | `CHATGPT_RELEASE`, `to_corpus` |
| `data/arxiv.py` | Samples CS papers per primary category and year from the arXiv API (random weekdays, one paper per day). Keeps the v1 and last-revision dates, and drops papers revised long after v1 or revised after ChatGPT if written before it | `sample`, `fetch_day`, `is_clean_version` |
| `data/pubmed.py` | Samples biomedical research articles per MeSH term and year through NCBI E-utilities. Excludes reviews, editorials, case reports etc. With `require_fulltext`, only PMC open-access articles qualify | `sample`, `build_query`, `parse_efetch` |
| `data/clean.py` | Cleans abstracts before any metric or model sees them: LaTeX → placeholder, URLs and availability notes, publisher and trial-registry boilerplate removed (raw text kept as `abstract_raw`). Recognises survey/review/position-paper titles | `clean_abstract`, `is_review_title` |
| `data/fulltext.py` | Downloads full texts (arXiv v1 HTML; PMC open-access JATS XML) and keeps only running prose, split into typed sections (intro, methods, results, …) | `fetch`, `parse_arxiv_html`, `parse_pmc_xml`, `section_type`, `has_fulltext` |
| `metrics/statistical.py` | Tokenizer, marker-word rate (frozen 36-stem list `v0`; split into stems a prompt names and the rest), rate of a given word list, *is/are* rate, MATTR, MTLD, Jensen–Shannon divergence; Kobak-style excess word frequencies | `statistical_features`, `MARKER_STEMS`, `named_stems`, `word_rate`, `excess_frequency` |
| `metrics/linguistic.py` | spaCy-based sentence length, POS shares, noun/verb ratio, nominalisation, passive voice, dependency depth, hedges/boosters, Biber features (participial clauses, agentless passive, phrasal coordination, downtoners); `textstat` readability. Parser selectable (`sm` default, `trf` for checks) | `linguistic_features` |
| `metrics/semantic.py` | Sentence embeddings (MiniLM; Qwen3-Embedding-0.6B for the full study); long texts are embedded in ≤200-word chunks and averaged. Per text: local coherence, semantic spread, nearest-neighbour similarity. Per group: dispersion, Vendi score, centroid distance, AI-direction projection | `embed`, `embed_long`, `sentence_features`, `vendi_score`, `dispersion` |
| `metrics/change.py` | Benchmark only: how much an AI version changed its original (edit ratio, number recall) | `edit_ratio`, `number_recall` |
| `metrics/__init__.py` | All per-text features (statistical + linguistic) as one table; the six key metrics | `text_features`, `KEY_METRICS` |
| `intervention/providers.py` | Thin wrappers for Groq (gpt-oss-120b, Qwen) and Google Gemini that return text plus provenance (served model version, tokens, request ID) | `call_groq`, `call_google` |
| `intervention/runner.py` | Applies the conditions (proofread / rewrite / generate, two-step: extract facts, then write from title + facts; plus `rewrite_avoid` in the full benchmark) to each abstract. Picks a prompt variant per abstract by stable hash, strips leftover labels from outputs, limits a model to a fixed subset if its quota is small. Appends JSONL, resumes and retries failures, throttles for free tiers | `run`, `run_one`, `choose_template`, `load_outputs` |
| `analysis/stats.py` | Bootstrap confidence intervals, Cliff's δ effect size, Mann–Whitney and Wilcoxon signed-rank tests, Holm correction | `bootstrap_ci`, `cliffs_delta`, `mann_whitney_p`, `wilcoxon_p`, `holm` |
| `analysis/benchmark.py` | Merges the benchmark's per-model output files, sets aside non-answers (a comment instead of the abstract), derives a word list from AI versions vs. originals, counts models that move a metric like the real papers | `combine_outputs`, `drop_non_answers`, `derive_markers`, `direction_agreement` |
| `analysis/figures.py` | Shared figure style: fixed colour-blind-checked colours, model markers, recessive axes | `model_styles`, `clean_axes`, `DOMAIN_COLORS` |
| `analysis/markdown.py` | Table and number formatting shared by the Markdown reports | `rows`, `num`, `signed`, `p_text`, `size` |
| `analysis/convergence.py` | Semantic convergence: within-subdomain dispersion test (years permuted within subdomain) and the AI-editing direction learned from benchmark pairs | `dispersion_shift`, `edit_direction`, `project` |
| `analysis/calibration.py` | Composite AI score: per-domain z-scores against human texts, logistic regression, grouped cross-validation folds, Youden threshold with error rates, mixture estimate on the score, bootstrap CI | `fit_standardiser`, `standardise`, `fit_score_model`, `grouped_folds`, `youden_threshold`, `rates`, `score_mixture_alpha`, `bootstrap` |
| `analysis/prevalence.py` | Corpus-level share of AI-assisted texts: Liang et al.'s maximum-likelihood mixture estimate (α) and the Rogan–Gladen false-positive correction | `fit_alpha`, `estimate_alpha`, `rogan_gladen` |

## 3. Scripts, configs, tests

| Path | What it does / holds |
|---|---|
| `scripts/build_corpus.py` | Samples the corpus described by a config; writes the corpus Parquet and the ID manifest |
| `scripts/fetch_fulltext.py` | Fetches and cleans full texts for a corpus; writes section table + status manifest |
| `scripts/run_intervention.py` | Runs the AI conditions on balanced pre-ChatGPT abstracts. `--only groq`, `--list-groq-models`, `--list-gemini-models` |
| `scripts/view_interventions.py` | Exports the AI outputs (with each version's metric changes) to `data/processed/<corpus>_interventions.js` for the viewer `reports/interventions.html`. Default corpus `benchmark` (reads the per-model files `benchmark-*.jsonl`); `--corpus pilot` for the pilot. The data file stays local (it contains paper abstracts). |
| `reports/interventions.html` | Interactive viewer, no data inside: loads the exported file and shows each base abstract next to all its AI versions, with a corpus switch (benchmark / pilot) and filters (search, domain, condition, model), word-level differences for proofread/rewrite, the facts used for generate, and metric-change chips. Open it directly in a browser. |
| `scripts/compute_metrics.py` | Main corpus: every metric at three text levels (about 7 min) → `data/processed/main_metrics.parquet`, `main_embeddings.npz`. Adds `derived_marker_rate` once `reports/benchmark_markers.csv` exists |
| `scripts/longitudinal_report.py` | RQ1 report from those metrics: yearly values in real units, effect sizes, significance tests → `reports/main_longitudinal.md`, `reports/figures/main_*.png` |
| `scripts/calibrate.py` | Calibration (links RQ2 to RQ1): fits the AI score on the benchmark only (cross-validated error rates per model and condition), scores the longitudinal abstracts, estimates the share of AI-edited abstracts per domain and year (mixture α and Rogan–Gladen, bootstrap CIs) plus robustness variants → `reports/calibration.md`, `reports/calibration_prevalence.csv`, `reports/figures/calibration_scores.png`, `calibration_prevalence.png` |
| `scripts/benchmark_report.py` | RQ2 report from the benchmark outputs: sanity checks, key metrics original → AI per model and condition (δ, Wilcoxon + Holm), direction check against RQ1, marker words named / not named in the prompt, derived word list → `reports/benchmark.md`, `reports/benchmark_markers.csv`, `reports/figures/benchmark_conditions.png`; per-text metrics (originals and AI versions) → `data/processed/benchmark_metrics.parquet` |
| `scripts/pilot_report.py` | Computes all metrics at three text levels and writes figures + `reports/pilot_summary.md` |
| `scripts/check_markers.py` | Diagnostic: marker-word rate in a larger independent sample of CS abstracts per year |
| `configs/pilot.yaml` | Pilot sampling: seed, years 2020–2026, categories / MeSH terms, filters |
| `configs/main.yaml` | Full longitudinal corpus: 6 arXiv categories + 6 MeSH branches × 17 papers × 7 years (≈ 1,430 papers), reviews excluded |
| `configs/benchmark.yaml` | Held-out pre-ChatGPT abstracts for the full AI benchmark (3 per subdomain and year, 2020–2022), excluding every main-corpus paper |
| `configs/intervention.yaml` | Pilot benchmark: models (with free-tier throttles), system prompt and condition prompts |
| `configs/intervention_main.yaml` | Full benchmark prompts: variants per condition, `rewrite_avoid` stress test. Models: Qwen3.8-27B, gpt-oss-120b, Gemma 4 31B and Llama 3.3 70B self-hosted with vLLM (`hpc/`), plus a Gemini subset through its free API |
| `configs/manifests/` | Committed IDs that define the frozen corpora (`pilot_ids.csv`, `main_ids.csv` = 1,428 papers, `benchmark_ids.csv` = 108 held-out abstracts) and full-text status (`pilot_fulltext.csv`, `main_fulltext.csv`). How they were built: [`CORPUS.md`](CORPUS.md) |
| `hpc/` | Slurm job scripts for the GPU cluster: `build_vllm.sbatch` builds the pinned vLLM Apptainer image, `check_vllm.sbatch` tests it on one GPU, `setup_env.sh` adds the runner's packages, `run_benchmark.sbatch` serves one model and runs the benchmark against it. Steps: [`hpc/README.md`](../hpc/README.md) |
| `tests/` | Offline unit tests (no network): data parsing, full-text cleaning, metrics on toy strings, intervention runner with fake providers |
| `notebooks/` | Exploration only; reusable logic lives in `src/` |

## 4. Data products (not committed; rebuilt by the scripts)

| File | One row per | Main columns |
|---|---|---|
| `data/raw/<source>/*.txt` | API response | raw XML / JSON / HTML, named by request hash |
| `data/processed/<corpus>_corpus.parquet` (`pilot`, `main`, `benchmark`) | paper | `id, source, domain, category, year, v1_date, last_date, title, abstract, abstract_raw, structured` (+ `pmcid`, `mesh`, `journal` for PubMed) |
| `data/processed/<corpus>_fulltext.parquet` (`pilot`, `main`) | paper section | `id, section_idx, section_title, section_type, n_words, text` |
| `data/interim/intervention/pilot.jsonl`, `benchmark-<model>.jsonl` | AI output | `orig_id, condition, provider, model, model_version, prompt_id, facts (generate), text, stop_reason, tokens, request_id, timestamp` (failed calls carry `error`) |
| `data/processed/pilot_metrics.parquet` | text × level | `id, orig_id, domain, year, condition, model, post_chatgpt, level` + every metric column |
| `data/processed/benchmark_embeddings.npz` | text (abstracts only) | unit embeddings in the row order of `benchmark_metrics.parquet`: `abstract` (MiniLM), `abstract_large` (Qwen3-Embedding-0.6B) |
| `data/processed/benchmark_metrics.parquet` | text (abstracts only) | `id, orig_id, domain, year, condition, model, level` + the key metrics, `marker_named`, `marker_unnamed`, `derived_marker_rate`; originals have model `human` |
| `data/processed/main_metrics.parquet`, `main_embeddings.npz` | text × level | `id, domain, category, year, v1_date, post_chatgpt, level` + every metric column; unit embeddings per level, plus `abstract_large` (Qwen3-Embedding-0.6B) |

`level` is `abstract`, `fulltext` (all prose sections) or `intro` (introduction-type sections). `condition` is `original` for human texts, or one of `proofread / rewrite / generate`.

## 5. Figures (`reports/figures/`)

Main-corpus figures (`main_yearly_abstract.png`, `main_yearly_fulltext.png`, `main_markers.png`, `main_convergence.png`, `main_ai_direction.png`) are explained in [`reports/main_longitudinal.md`](../reports/main_longitudinal.md): yearly means in real units with a 95% CI band (102 papers per domain and year), the fixed vs. benchmark-derived marker words per year, and semantic dispersion within subdomains. The calibration figures (`calibration_scores.png`: AI score per benchmark condition; `calibration_prevalence.png`: estimated share of AI-edited abstracts per year) are explained in [`reports/calibration.md`](../reports/calibration.md). The benchmark figure `benchmark_conditions.png` is explained in [`reports/benchmark.md`](../reports/benchmark.md): each key metric per condition, one dot per model (mean, 95% CI), against the original abstracts. Colours, markers and axis style are shared through `src/aiscience/analysis/figures.py`. The rest of this section covers the pilot.

The pilot figures show individual papers as faint dots and group means as solid markers, with *n* in the title. With 4 papers per domain and year, the pilot validates the pipeline; it does not support statistical claims.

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
- **Currently:** full papers show the same directions as abstracts, but larger (biomed marker words: δ 0.52 vs 0.04). This supports analysing full papers.

![](../reports/figures/pilot_levels.png)

### `pilot_embeddings.png`
Abstract embeddings projected onto their first two principal components. Colour = pre/post ChatGPT, shape = domain.
- **How to read:** PC1 separates the domains, so the embeddings capture topic. Convergence must therefore be measured within a domain and topic.

![](../reports/figures/pilot_embeddings.png)

### `pilot_intervention.png`
Change of each metric between an original pre-ChatGPT abstract and its AI version, per condition and model.
- **How to read:** 0 = unchanged. Proofread should stay near 0 (control); rewrite and generate should move in the same direction as the post-2022 shift.
- **Currently:** proofread stays at ≈ 0 on every metric. Under generate, all three models raise marker words, lexical diversity and reading grade, and lower passive voice. Rewrite moves the same four metrics in the same directions, less strongly; on average gpt-oss adds the fewest marker words, Qwen the most. Sentence length and noun/verb ratio do not move consistently. *n* = 23 abstracts per model.

![](../reports/figures/pilot_intervention.png)

### `pilot_preservation.png`
Cosine similarity of each AI version to its original (content preservation).
- **Currently:** proofread ≈ 0.996–0.998 > rewrite ≈ 0.95–0.97 > generate ≈ 0.85–0.89. The three conditions form the intended ladder of intervention strength.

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

# Project Plan: Characterizing AI in Science (NLP66)

Seminar *Selected Topics in Data Science & MIR*, GippLab, Uni Göttingen, WiSe 2026/27, **applied track**.

Status markers: `[ ]` open · `[~]` in progress · `[x]` done. Keep this file current; it is the single source of truth for scope and dates.

---

## 1. What is graded (applied track)

| Component | Weight | Due |
|---|---|---|
| Kick-off presentation | 5% | done (19.11.) |
| Project-specific milestones (intermediate milestone + progress) | 30% | **14.12. 10:00** submission, 15.12. presentation |
| Full presentation (15 min + 5 min discussion) | 20% | draft to supervisor **25.01. 10:00**, upload **01.02. 10:00**, talk 02.02. or 09.02. |
| Final software product: code + documentation (4 pages) | 45% | **31.03.2027** |

The final code, documentation and presentation are hard requirements: if any is missing, the course is failed.

**Exam registration in FlexNow: 27.12.2026, 23:59** (course handout, slide 47). The shared sheet says 27.02; the handout says 27.12. Register before 27.12 anyway.

## 2. Research questions

- **RQ1 (longitudinal):** How have the statistical, linguistic and semantic characteristics of scientific abstracts (CS and biomedicine) changed from 2020 to 2026, and do they converge?
- **RQ2 (controlled):** How do different degrees of AI assistance (proofreading, rewriting, generation) change these characteristics, and how much do the changes vary across model families?
- **RQ3 (calibration):** Using the synthetic bounds from RQ2, how much AI presence can be estimated in the real 2023–2026 corpus, and how often does the metric give false positives on pre-ChatGPT text?

## 3. Decisions so far (from supervisor meetings)

| Date | Decision |
|---|---|
| 19.11. kick-off | Methodology must be concrete: which tools, which papers, how many, which domains, abstract or full text, which language. |
| 26.11. 1:1 | The AI-intervention benchmark uses **abstracts only**. |
| 26.11. 1:1 | **No citation analysis.** |
| 26.11. 1:1 | WithdrarXiv (withdrawn arXiv papers) is a bonus, for later. |
| 26.11. 1:1 | Next: pilot corpus (~20 papers), implement the metrics, specify the metrics in more detail (→ `docs/metrics.md`). |
| 06.12. | **Peer reviews are out of scope.** The project covers scientific papers only. |
| 06.12. | **RQ1 analyses full papers** (all prose sections, plus abstracts and introductions as separate levels), as in the kick-off and 1:1 slides. The AI-intervention benchmark stays on **abstracts**. Full text: arXiv v1 HTML and PubMed Central open access, so biomed is sampled from open-access papers only. |
| 06.12. | LLMs for the benchmark: **free tiers only**. **Gemini Flash** (Google AI Studio) and **gpt-oss-120b** (OpenAI open-weight, served by Groq). A third family (Qwen 3.8 27B on Groq) runs on the same free key. Gemini's free tier allows only **20 requests/day per model**, so Gemini covers the pilot and a subset, not the full benchmark. |
| 06.12. | Milestone deliverable = code + slides + short report. **Pilot results needed by Thu 10.12.** |

Working assumptions (confirm at the next 1:1):
- English-only. Longitudinal corpus: full papers + abstracts; benchmark: abstracts.
- Domains: arXiv CS (cs.CL, cs.LG, cs.CV, cs.AI…) and PubMed biomedicine.
- Human baseline = papers with a first version submitted before 30.11.2022 (ChatGPT release).

---

## 4. Phases

The plan aims to finish about **two weeks before every official deadline**. Holidays are planned at half speed.

### Phase 0: Setup · 06.12.–07.12. `[~]`
- [x] Repository structure, `pyproject.toml`, `.gitignore`, `CLAUDE.md`
- [x] Install dependencies into `.venv` and download the spaCy model (pinned in `requirements-lock.txt`)
- [ ] Get an NCBI API key (free, raises the PubMed limit from 3 to 10 requests/s)
- [x] Decide on LLM access: Gemini Flash + gpt-oss-120b on Groq (both free)
- [ ] Put `GROQ_API_KEY` and `GEMINI_API_KEY` into `.env`

**Exit:** `pytest` runs, and `import aiscience` works in the notebook kernel.

### Phase 1: Pilot and intermediate milestone · 06.12.–13.12.
Goal: a small pipeline that runs end to end on 56 papers (every year 2020–2026, abstracts and full texts). The pipeline matters more here than the results. **Pilot code and results by Thu 10.12.**, then slides and report by Sat 12.12.

- [ ] **Before the 1:1 on 08.12.:** walk through `docs/metrics.md` and the pilot design with the supervisors. Get answers to the Open questions.
- [x] `data/arxiv.py`: fetch abstracts by category and date range through the arXiv API, and record the v1 date and the last-version date
- [x] `data/pubmed.py`: fetch abstracts by date and MeSH term through NCBI E-utilities
- [x] `data/fulltext.py` + `scripts/fetch_fulltext.py`: full papers from arXiv v1 HTML and PMC open access, cleaned to prose sections (56/56 pilot papers, median 3,800 words)
- [x] Pilot corpus: 4 CS + 4 biomed abstracts for each year 2020–2026 (56 total; extended from 2020/2025 only on 06.12.). Store them as Parquet with a fixed schema (`id, source, domain, category, year, v1_date, title, abstract`).
- [x] `metrics/statistical.py`, `metrics/linguistic.py`, `metrics/semantic.py`: v0 of every metric in `docs/metrics.md`, with unit tests on toy texts
- [x] Mini intervention (06.12.): 4–5 pre-ChatGPT abstracts × 3 conditions × 3 models (gpt-oss-120b and Qwen 3.8 27B on Groq, Gemini Flash), to show that the benchmark design works. Gemini is 2 outputs short (free-tier daily quota); a re-run tomorrow fills them in. AI Studio served `gemini-3.6-flash` for a `gemini-3.5-flash` request, so the served version is what gets reported
- [x] Pilot report script: metrics at three text levels (abstract, full paper, introduction), yearly trajectories, pre- vs. post-ChatGPT comparison, original-vs-intervention comparison
- [x] `docs/OVERVIEW.md` (guide to code, data and figures) and `docs/PROGRESS.md` (dated log)
- [ ] Draft of milestone slides + short report from the pilot results (first draft, then refine), **ready Sat 12.12.**, submitted by 14.12. 10:00
- [ ] Milestone presentation slides for 15.12.

**Exit:** one command or notebook takes raw IDs to the metric table and figures. Submitted with more than a day to spare.

### Phase 2: Longitudinal corpus at scale · 16.12.–23.12.
- [ ] Sampling frame: 2020–2026 × 2 domains × ~100 papers/year (≈1,400 total, `require_fulltext: true`), stratified by subcategory (arXiv) or MeSH tree (PubMed) so topic mix stays constant across years
- [ ] Filters: English, abstract length 100–400 words, no errata/retractions/editorials. For arXiv, take the **v1 abstract or exclude papers revised much later**: arXiv metadata holds the *latest* version, so a 2020 paper revised in 2024 may carry a polished abstract
- [ ] Full texts with `scripts/fetch_fulltext.py --corpus main` (~1,400 requests: ~70 min for arXiv at 3 s, a few minutes for PMC). Spot-check the cleaning on 10 papers per domain
- [ ] Deduplication; record exclusion counts (incl. papers without full text) in a corpus card (`data/README.md`)
- [ ] Freeze the corpus with a seed and a manifest of IDs (commit the manifest, not the data)
- [ ] Register for the exam (by 27.12.)

**Exit:** frozen corpus + corpus card with per-year/per-domain counts.

### Phase 3: Controlled AI-intervention benchmark · 24.12.–06.01. (holidays, half speed)
- [ ] Base set: ~100–150 pre-ChatGPT abstracts (balanced by domain), held out from the longitudinal analysis
- [ ] Conditions: original (control) · proofread · rewrite · generate from structured research information (title + key findings, not the abstract itself)
- [ ] Model families: Gemini Flash + gpt-oss-120b (+ optional Qwen 3.8 27B), all on free tiers. Fixed prompts in `configs/`. Sampling parameters stay at provider defaults; each run logs the served model version, and the robustness check re-runs a subset. Free-tier limits: ~1,000 requests/day/model on Groq, fewer on Gemini, so the ~600 requests per model span 1–2 days
- [ ] Every output stores `orig_id, condition, model, model_version, prompt_id, timestamp`
- [ ] Content-preservation check: semantic similarity to the original, so that rewrite does not drift into new content
- [ ] Compute all metrics. For each metric: effect size versus control, monotonicity across conditions, variance across models

**Exit:** a table showing which metrics respond to AI intervention, by how much, and how consistently. This answers RQ2.

### Phase 4: Calibration and longitudinal analysis · 07.01.–17.01.
- [ ] Build the composite AI-presence score from the metrics that passed Phase 3 (see `docs/metrics.md` §4)
- [ ] Calibrate: false-positive rate on held-out pre-2022 human abstracts; lower and upper synthetic bounds from proofread and generate
- [ ] Apply to 2020–2026: yearly trajectories per domain with bootstrap CIs, plus breakpoint and pre/post comparison around Nov 2022
- [ ] Convergence: within-topic semantic dispersion per year, and distance to the AI centroid over time
- [ ] 1:1 on 12.01.: present the first results

**Exit:** the figures for RQ1 and RQ3 exist. This is the analysis freeze, and no new metrics are added after it.

### Phase 5: Final presentation · 18.01.–22.01.
- [ ] Storyline: motivation → gap → RQs → method → results (one figure per RQ) → limitations
- [ ] For every experiment slide: motivation, method, result, discussion (as the course requires)
- [ ] Draft to the supervisors by **Thu 22.01.** (deadline 25.01.)
- [ ] Rehearse to 15 min (the kick-off feedback said the delivery was too slow and ran over time). Upload by 01.02.

### Phase 6: Final deliverables · 10.02.–15.03.
- [ ] Code cleanup: one reproducible pipeline (`scripts/`), tests pass, pinned dependencies
- [ ] 4-page documentation: data, metrics, benchmark, results, limitations, how to reproduce
- [ ] *(Stretch, only if time allows)* WithdrarXiv
- [ ] Submit by **15.03.** (two weeks before the 31.03. deadline)

---

## 5. Open questions for the supervisors

1. **Corpus size:** is ~100 abstracts/domain/year enough, or should the analysis aim for thousands (metadata dumps make that easy)?
2. Full papers: is the PMC open-access restriction for biomed acceptable (open-access journals may differ from the rest)? Should methods sections be analysed separately, since their style is field-specific?
3. Gemini's free tier is 20 requests/day: is Gemini on a subset enough, with gpt-oss and Qwen (Groq) carrying the full benchmark?

## 6. Risks

| Risk | Mitigation |
|---|---|
| API rate limits / slow fetching | Cache every raw response under `data/raw/`; use bulk metadata dumps (Kaggle arXiv snapshot, PubMed baseline) if APIs are too slow |
| LLM free-tier limits | Abstracts are short; ~150 abstracts × 3 conditions ≈ 600 requests per model (generate = 2). Groq handles that in a day; Gemini (20/day) only on a subset or spread over weeks |
| "AI-like" vocabulary also comes from natural language drift | Compare against the pre-2022 trend extrapolation, not only the raw 2020 level |
| Metric confounded by abstract length or topic | Length-robust measures (MATTR/MTLD), topic stratification, per-topic comparisons |
| Full-text bias and cleaning errors | Biomed is open access only (state it as a limitation). arXiv HTML conversion fails for some papers: replace them from the same day and report the count. Spot-check cleaned text; unit tests cover the parsers |
| Scope creep | Analysis freeze after Phase 4; stretch goals only after Phase 6 core is done |

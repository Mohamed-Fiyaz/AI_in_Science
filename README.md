# AI in Science

Characterizing the use, influence and impact of AI in scientific writing.
Seminar project NLP66, *Selected Topics in Data Science & MIR*, GippLab, University of Göttingen (WiSe 2026/27).

## Research questions

1. **Longitudinal:** How have the statistical, linguistic and semantic characteristics of scientific abstracts changed from 2020 to 2026, and do they converge?
2. **Controlled:** How do proofreading, rewriting and generation by different LLM families change these characteristics?
3. **Calibration:** Using these controlled bounds, how much AI presence can be estimated in recent abstracts, and at what false-positive rate?

## Approach

- **Corpus:** English papers from arXiv (Computer Science) and PubMed Central open access (biomedicine), 2020–2026, topic-stratified per year. Each paper is analysed as abstract, full text and introduction.
- **Controlled benchmark:** pre-ChatGPT abstracts processed by several LLMs under three conditions (proofread, rewrite, generate). The original stays as the control.
- **Metrics:** statistical (marker words, lexical diversity, distributional divergence), linguistic (sentence structure, readability, POS, passive voice) and semantic (embedding dispersion, convergence). Specification: [`docs/metrics.md`](docs/metrics.md).

Plan and timeline: [`docs/PLAN.md`](docs/PLAN.md). Guide to the code, data and figures: [`docs/OVERVIEW.md`](docs/OVERVIEW.md). Progress log: [`docs/PROGRESS.md`](docs/PROGRESS.md).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m spacy download en_core_web_sm
pytest
```

Credentials go into a local `.env` file in the project root, which is git-ignored and never committed:

```bash
GROQ_API_KEY=...      # free, console.groq.com (gpt-oss-120b, Qwen)
GEMINI_API_KEY=...    # free, aistudio.google.com (Gemini Flash)
NCBI_API_KEY=         # optional: PubMed rate limit 3 -> 10 requests/s
NCBI_EMAIL=           # optional: contact address NCBI asks automated clients for
```

## Running the pilot

```bash
python scripts/build_corpus.py configs/pilot.yaml        # sample 56 papers, 2020-2026 (cached API calls)
python scripts/fetch_fulltext.py --corpus pilot          # download and clean their full texts
python scripts/run_intervention.py --corpus pilot        # AI conditions (needs API keys)
python scripts/pilot_report.py --corpus pilot            # metrics, figures, summary tables
```

Outputs: `data/processed/pilot_metrics.parquet`, `reports/figures/pilot_*.png`, `reports/pilot_summary.md`.

## Layout

```
configs/        experiment configs (sampling, prompts, models)
data/           raw / interim / processed data (git-ignored, only README is tracked)
docs/           plan and metric specification
notebooks/      exploration and figures
reports/        figures and tables for presentations and the final report
scripts/        command-line entry points for the pipeline
src/aiscience/  package: data collection, metrics, intervention, analysis
tests/          unit tests
```

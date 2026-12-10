# Progress log

A short, dated record of what was done, decided and found. The newest entries are at the bottom. The full pilot write-up is in [`PILOT.md`](PILOT.md).

| Date | What happened |
|---|---|
| 19.11.2026 | **Project scoped.** Two research questions: longitudinal change of scientific papers (RQ1) and the effect of AI assistance (RQ2). |
| 26.11.2026 | **Design fixed.** Two parts: a longitudinal corpus (arXiv CS + PubMed biomed, 2020–2026, ~100 papers per domain and year) and a controlled AI-intervention benchmark on abstracts. No citation analysis. |
| 06.12.2026 | **Setup.** Repository structure, metric spec (`docs/metrics.md`), cached arXiv and PubMed collectors, v0 of all metrics with unit tests. |
| 06.12.2026 | **Benchmark on free tiers.** Models: gpt-oss-120b and Qwen 3.8 27B on Groq, plus Gemini Flash. Free-tier limits: Groq ~1,000 requests/day; Gemini **20/day per model**, so Gemini can cover only a subset of the full benchmark. AI Studio served `gemini-3.6-flash` for a `gemini-3.5-flash` request, so the served version is logged and reported. |
| 06.12.2026 | **Pilot, first run.** 20 abstracts (2020 vs 2025) and 24 AI outputs, with no failures. The three conditions form the intended ladder (similarity to the original: proofread 0.998 > rewrite ~0.97 > generate ~0.86). Marker-word confound found (*speech enhancement*, *comprehensive* in titles). |
| 06.12.2026 | **Pilot extended to every year 2020–2026** (4 CS + 4 biomed per year = 56 papers), so the report shows trends instead of two endpoints. |
| 06.12.2026 | **Scope correction: full papers for RQ1.** The longitudinal analysis covers full papers (with their abstracts); the intervention benchmark stays on abstracts. Full text comes from arXiv v1 HTML and the PubMed Central open-access subset. Biomed was re-sampled from open-access papers so every paper has both texts: 56/56 papers, median 3,800 words, 6 sections. |
| 06.12.2026 | **First full-text result (pilot, n = 12 pre / 16 post per domain).** Full papers show the same post-ChatGPT directions as abstracts but larger, e.g. biomed marker words: Cliff's δ 0.55 (full text) vs 0.04 (abstract). |
| 06.12.2026 | **CS 2026 shows 0 marker words in the abstract pilot.** Checked: real, not a bug. A larger sample (40 CS abstracts per year) confirms a drop: marker rate 1.9 (2022) → 4.4 (2024) → 4.8 (2025) → **1.1 (2026)** per 1k tokens, with non-overlapping CIs for 2025 vs 2026. Consistent with coevolution (authors and newer models avoid publicised words). Consequence: the frozen list is never used alone, and the full benchmark derives a data-driven list from current models (`docs/metrics.md` §6). |
| 07.12.2026 | **Pilot complete.** Gemini outputs filled in after the daily quota reset: 4 abstracts × 3 conditions × 3 models, all successful. The report now compares models only on abstracts that every model processed (n = 4 per model). |
| 07.12.2026 | **Benchmark extended to every pre-ChatGPT pilot abstract** (23 papers × 3 conditions × 3 models). gpt-oss and Qwen are complete. Gemini continues daily within its 20-requests/day free tier; the runner now stops a model cleanly when its daily quota is used up. |
| 08.12.2026 | **Benchmark results updated** to the 10 abstracts all three models have completed (Groq models: 23/23; Gemini: 10/23). The ladder holds (proofread ≈ 0.998 > rewrite 0.95–0.97 > generate 0.87–0.90), and all three models now move marker words, lexical diversity, reading grade and passive voice in the same directions under rewriting and generation. Gemini calls now time out after 3 minutes, and a model is paused after 3 failures in a row. |
| 09.12.2026 | Gemini at 16/23; benchmark results updated to the 16 shared abstracts. Directions unchanged. |
| 09.12.2026 | **Two research questions**, as in the project proposal: RQ1 (change over time) and RQ2 (effect of AI assistance). Calibration and false-positive analysis are the step that links them, not a separate question. **Gemini model named exactly:** the config now requests `gemini-3.6-flash`, the version that served every Gemini output; earlier records keep `requested_model: gemini-3.5-flash`. |
| 10.12.2026 | Gemini at 20/23; benchmark results updated to the 20 shared abstracts (directions unchanged). The intervention viewer now renders from a data file in the browser, with filters and word-level differences. |
| 10.12.2026 | Curated results tables (`reports/pilot_tables.md`), regenerated with the report: RQ1 effects now carry 95% bootstrap CIs, and a table compares the direction of AI effects with the change in real papers (4 of 6 key metrics agree fully or partly). |

## Next
- Gemini outputs for the remaining pre-ChatGPT abstracts (daily), then update the benchmark results in `PILOT.md`.
- Full longitudinal corpus (~1,400 papers with full text), then the full benchmark and calibration.

# Progress log

A short, dated record of what was done, decided and found. The newest entries are at the bottom. Plan and open tasks: [`PLAN.md`](PLAN.md).

| Date | What happened |
|---|---|
| 19.11.2026 | **Kick-off presentation.** Two research questions: longitudinal change of scientific papers (RQ1) and the effect of AI assistance (RQ2). Feedback: make the methodology concrete (which papers, how many, abstract vs. full text); the talk ran over time. |
| 26.11.2026 | **1:1 with the supervisors.** Two-part design agreed: a longitudinal corpus (arXiv CS + PubMed biomed, 2020–2026, ~100 papers per domain and year) and a controlled AI-intervention benchmark on abstracts. Next steps: a ~20-paper pilot, implemented metrics, a detailed metric spec. |
| 06.12.2026 | **Setup.** Repository structure, plan, metric spec (`docs/metrics.md`), cached arXiv and PubMed collectors, v0 of all metrics with unit tests. |
| 06.12.2026 | **Benchmark on free tiers.** Claude was replaced by free APIs: gpt-oss-120b and Qwen 3.8 27B on Groq, plus Gemini Flash. Free-tier limits: Groq ~1,000 requests/day; Gemini **20/day per model**, so Gemini can cover only a subset of the full benchmark. AI Studio served `gemini-3.6-flash` for a `gemini-3.5-flash` request, so the served version is logged and reported. |
| 06.12.2026 | **Pilot, first run.** 20 abstracts (2020 vs 2025) and 24 AI outputs, with no failures. The three conditions form the intended ladder (similarity to the original: proofread 0.998 > rewrite ~0.97 > generate ~0.86). Marker-word confound found (*speech enhancement*, *comprehensive* in titles). |
| 06.12.2026 | **Pilot extended to every year 2020–2026** (4 CS + 4 biomed per year = 56 papers), so the report shows trends instead of two endpoints. |
| 06.12.2026 | **Scope correction: full papers for RQ1.** The longitudinal analysis covers full papers (with their abstracts); the intervention benchmark stays on abstracts. Full text comes from arXiv v1 HTML and the PubMed Central open-access subset. Biomed was re-sampled from open-access papers so every paper has both texts: 56/56 papers, median 3,800 words, 6 sections. |
| 06.12.2026 | **First full-text result (pilot, n = 12 pre / 16 post per domain).** Full papers show the same post-ChatGPT directions as abstracts but larger, e.g. biomed marker words: Cliff's δ 0.55 (full text) vs 0.04 (abstract). |
| 06.12.2026 | **CS 2026 shows 0 marker words in the abstract pilot.** Checked: real, not a bug. A larger sample (40 CS abstracts per year) confirms a drop: marker rate 1.9 (2022) → 4.4 (2024) → 4.8 (2025) → **1.1 (2026)** per 1k tokens, with non-overlapping CIs for 2025 vs 2026. Consistent with coevolution (authors and newer models avoid publicised words). Consequence: the frozen list is never used alone, and Phase 3 derives a data-driven list from current models (`docs/metrics.md` §6). |

| 07.12.2026 | **Pilot complete.** Gemini outputs filled in after the daily quota reset: 4 abstracts × 3 conditions × 3 models, all successful. The report now compares models only on abstracts that every model processed (n = 4 per model). |

## Next
- 08.12. 1:1: corpus size, Gemini on a subset only, full-text design (open-access bias, sections).
- 12.12. milestone slides and short report drafted; submission 14.12. 10:00.

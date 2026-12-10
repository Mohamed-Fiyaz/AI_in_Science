# Pilot study

This document describes the pilot study in full:
- the design and how the papers were chosen,
- every result with its numbers,
- what the pilot changed in the study design,
- limitations and next steps.

All numbers come from `reports/pilot_summary.md`, produced by `scripts/pilot_report.py`. Figures are in `reports/figures/`.

---

## 1. Summary

- **Goal.** Validate the full pipeline, from paper selection to metrics, figures and a controlled AI experiment, on a small sample before scaling up. - **Scale.**
  - 56 papers: 4 CS + 4 biomedical for every year 2020–2026, each analysed as abstract, full text and introduction.
  - A controlled experiment on every pre-ChatGPT pilot abstract (23: 12 CS, 11 biomed) × 3 AI conditions × 3 LLMs = 207 AI texts. gpt-oss and Qwen are complete. Gemini is limited to 20 requests per day on its free tier and completed 20; the pilot benchmark is closed there (10.12.2026), because the full benchmark moves to self-hosted models. Models are compared on the 20 abstracts that all three completed.
- **Main observations** (directions only; *n* is too small for claims):
  1. The three AI conditions form a clear ladder of intervention strength. Similarity to the original: proofread ≈ 0.998 > rewrite 0.95–0.97 > generate 0.85–0.89.
  2. Rewriting and generation move four of the six key metrics in the same direction as real papers after 2022: more marker words, higher lexical diversity, higher reading grade, less passive voice.
  3. Full papers show the post-ChatGPT shift more clearly than abstracts. In CS, the reading-grade effect is Cliff's δ = 0.83 in full text vs 0.27 in abstracts; in biomed, the marker-word effect is 0.55 vs 0.04.
  4. Marker words alone are unreliable. In a larger sample of CS abstracts, their rate rose until 2025 and then fell back to below the 2022 level in 2026.
- **Status.** The pilot is complete and reproducible with four commands (see the README).

---

## 2. Design

### 2.1 Research questions

1. **RQ1:** How have the statistical, linguistic, and semantic characteristics of scientific papers changed over time since the introduction of LLMs?
2. **RQ2:** How do various forms of AI assistance (proofreading, rewriting and content generation) affect these characteristics?

In the full study, the RQ2 results serve as the reference for interpreting RQ1: bounds for AI influence, the false-positive rate on human papers, and convergence.

### 2.2 How the papers were chosen

All settings are in `configs/pilot.yaml`. A fixed random seed (2026) makes the selection reproducible, and the exact list is committed in `configs/manifests/pilot_ids.csv`.

| | Computer science | Biomedicine |
|---|---|---|
| Source | arXiv API | PubMed via NCBI E-utilities; full text from PubMed Central |
| Topics | 2 papers from cs.CL (language), 2 from cs.LG (machine learning); the *primary* category must match | 2 papers indexed with MeSH "Neoplasms", 2 with "Cardiovascular Diseases" |
| Per year | 4 papers, 2020–2026 | 4 papers, 2020–2026 |
| Spread over the year | A random weekday; all papers first submitted that day | A random day; papers published that day |
| Paper type | All submissions | Original English journal articles with an abstract. Excluded: reviews, editorials, comments, letters, news, case reports, errata, retractions |
| Version rule | Abstract revised at most 180 days after v1. Papers written before ChatGPT but revised after it are dropped, because arXiv serves the latest version | Publication date |
| Length rule | Abstract 100–400 words | Abstract 100–400 words |
| Full text | First-version (v1) HTML rendering, ≥ 1,000 words of prose. If missing, another paper from the same day is used (needed for 1 of 28) | Open-access copy in PubMed Central, ≥ 1,000 words of prose. Only open-access papers qualify, because only those may be downloaded |
| Pick | One random eligible paper per day | 5 random candidates per day; one random eligible paper |

**Human baseline:** papers first published before 30.11.2022 (ChatGPT's release). In the pilot that is 2020–2022: 12 papers per domain, against 16 per domain from 2023–2026.

### 2.3 Full-text processing

Only running prose is kept, split into sections. Removed: title, abstract, references, figures, tables and captions, display equations, footnotes, acknowledgements, funding statements, appendices and supplementary material. Inline math becomes the placeholder `0`: the parser still reads a noun-like token, and the vocabulary metrics ignore digits. Each section gets a type from its heading (introduction, methods, results, discussion, conclusion, related work, other).

**Coverage:** 56/56 papers. Median 3,800 words and 5–6 sections per paper. An introduction-type section was found in 53 papers (all 28 CS, 25 of 28 biomed).

### 2.4 Metrics (v0; specification in `docs/metrics.md`)

| Dimension | Metrics used in the pilot |
|---|---|
| Statistical | Marker-word rate: 36 frozen stems of words over-represented in post-ChatGPT writing, from Kobak et al. 2025 and Liang et al. 2024 (e.g. *delve, pivotal, showcase, leverage*). Lexical diversity (MATTR, MTLD) |
| Linguistic | Sentence length, Flesch–Kincaid grade and other readability scores, part-of-speech shares, noun/verb ratio, nominalisation, passive-voice rate, dependency depth, hedges and boosters (spaCy) |
| Semantic | MiniLM sentence embeddings. Full texts are embedded in chunks of ≤ 200 words and averaged. Measures: dispersion (convergence), distance to the pre-ChatGPT centroid, similarity to the original (benchmark) |

**Statistics:** Cliff's δ as the effect size (−1 to 1; |δ| ≥ 0.33 is medium and ≥ 0.47 large) and bootstrap 95% confidence intervals, with *n* stated on every figure.

### 2.5 Controlled AI experiment (benchmark)

- **Base texts:** every pilot abstract first published before ChatGPT's release: 23 (12 CS, 11 biomed; one biomed paper from 2022 appeared after 30.11.2022). Models are compared only on abstracts that all of them have processed.
- **Conditions** (prompts in `configs/intervention.yaml`; the original abstract is the control):
  - **proofread:** fix grammar, spelling and punctuation only.
  - **rewrite:** improve clarity, flow and style; keep every claim, method, number and result.
  - **generate:** two steps. The model first extracts terse key facts from the abstract, then writes a new abstract from the title and those facts only, so it writes from the research content instead of editing the human wording.
- **Models** (all on free tiers, sampling at provider defaults):

  | Model | Developer | Served through |
  |---|---|---|
  | gpt-oss-120b | OpenAI (open-weight) | Groq |
  | Qwen 3.8 27B | Alibaba | Groq |
  | Gemini 3.6 Flash | Google | Google AI Studio |

  Exact IDs: `openai/gpt-oss-120b` (reasoning effort `low`) and `qwen/qwen3.8-27b` (reasoning `none`) on Groq; `gemini-3.6-flash` on Google AI Studio. The first Gemini outputs were requested as `gemini-3.5-flash`, which Google served with `gemini-3.6-flash`; those records keep the original request as `requested_model`.
- **Provenance per output:** source ID, condition, model, requested and served version, prompt hash, request ID, token counts, timestamp.

---

## 3. Results

### 3.1 The AI conditions form a ladder (benchmark, n = 20 abstracts per model)

Cosine similarity of the AI version to the original abstract:

| Model | proofread | rewrite | generate |
|---|---|---|---|
| Gemini 3.6 Flash | 0.997 | 0.963 | 0.887 |
| gpt-oss-120b | 0.996 | 0.951 | 0.866 |
| Qwen 3.8 27B | 0.998 | 0.972 | 0.847 |

Proofreading leaves the text almost unchanged; generation changes it the most. The conditions therefore cover a range of AI involvement, which is what the comparison with real papers (RQ1) needs as a reference.

### 3.2 What AI changes (mean change vs. the original abstract)

| Model / condition | Marker words / 1k | MATTR | FK grade | Passive share |
|---|---|---|---|---|
| Gemini 3.6 Flash, rewrite | +2.2 | +0.036 | +2.0 | −0.02 |
| Gemini 3.6 Flash, generate | +3.6 | +0.061 | +3.5 | −0.14 |
| gpt-oss, rewrite | +0.9 | +0.038 | +1.0 | −0.10 |
| gpt-oss, generate | +2.0 | +0.069 | +1.9 | −0.13 |
| Qwen, rewrite | +2.7 | +0.026 | +1.7 | −0.04 |
| Qwen, generate | +6.9 | +0.080 | +3.4 | −0.18 |
| any model, proofread | ≈ 0 | ≈ 0 | ≤ +0.1 | ≈ 0 |

All four metrics move in the same direction for every model under rewriting and generation; the size of the change differs by model (Qwen adds the most marker words, gpt-oss the fewest).

Sentence length and the noun/verb ratio do not move consistently across models. They are candidates for weaker metrics.

Figures: `pilot_intervention.png`, `pilot_preservation.png`.

### 3.3 Real papers before vs. after ChatGPT (n = 12 before, 16 after in CS; 11 before, 17 after in biomed)

Cliff's δ, post vs. pre (> 0 means higher after ChatGPT):

| Metric | CS abstract | CS full text | Biomed abstract | Biomed full text |
|---|---|---|---|---|
| Marker words | 0.18 | 0.31 | 0.04 | **0.55** |
| Lexical diversity (MATTR) | 0.13 | **0.49** | 0.11 | **0.51** |
| Mean sentence length | 0.21 | 0.29 | −0.11 | 0.01 |
| Flesch–Kincaid grade | 0.27 | **0.83** | 0.06 | 0.09 |
| Passive share | −0.42 | **−0.57** | −0.04 | −0.14 |
| Noun / verb ratio | −0.06 | 0.13 | 0.32 | −0.09 |

Observations:
- **Same directions as the AI experiment.** Marker words, lexical diversity and grade go up, and passive voice goes down: exactly the four metrics that AI rewriting and generation move consistently (§3.2).
- **Full text is more sensitive than the abstract.** The effects are larger in full text for 10 of these 12 metric-domain pairs, and all five large effects (|δ| ≥ 0.47) are in full text. A full paper has ~20× more words, so per-paper estimates are less noisy.
- **The CS shift is stronger than the biomed shift**, except for vocabulary.

Figures: `pilot_levels.png`, `pilot_longitudinal_abstract.png`, `pilot_longitudinal_fulltext.png`.

### 3.4 Marker words fall back in 2026 (larger diagnostic sample)

The pilot's CS 2026 abstracts contained no marker words at all. To rule out noise, `scripts/check_markers.py` drew 40 independent CS abstracts per year:

| Year | Rate / 1k tokens [95% CI] | Share with ≥ 1 marker word | Most frequent stems |
|---|---|---|---|
| 2022 | 1.93 [0.91, 3.07] | 25% | leverag, enhanc, crucial |
| 2024 | 4.42 [2.56, 6.59] | 48% | enhanc, leverag, comprehensive |
| 2025 | 4.79 [2.83, 7.15] | 48% | leverag, enhanc, comprehensive |
| 2026 | 1.07 [0.31, 2.01] | 15% | leverag, showcas, comprehensive |

This is consistent with human–LLM coevolution (Geng & Trotta 2025): once words are publicised as "AI words", authors avoid them, and newer models write differently. **A frozen word list can therefore suggest that AI use is falling when it is not.** This supports combining statistical, linguistic and semantic metrics, the core idea of the project.

### 3.5 Semantic observations

- Embeddings separate CS from biomed along the first principal component (`pilot_embeddings.png`). They capture topic, so convergence must be measured within a domain and topic.
- Dispersion (mean pairwise distance; lower = more alike) of CS full texts decreases from 0.68 (2020) to 0.54 (2026). Biomed shows no trend. With 4 papers per year, this is only a hint of convergence.

### 3.6 Engineering results

- **Reproducible:** four commands rebuild everything; every API response is cached, and the corpus is fixed by a committed ID list.
- **32 offline unit tests:** parsers, metrics on toy texts, and the AI runner with fake models.
- **Robust to free-tier limits:** throttling, retries, resuming after failures, and back-off on rate-limit errors.
- **Bugs found and fixed by inspecting outputs:**
  - Unicode hyphens from one model split words and inflated lexical diversity.
  - Text was lost after consecutive citations in the XML cleaner.
  - Models were compared on different abstracts. Now only abstracts processed by every model are compared.

---

## 4. What the pilot changed in the study design

| Finding | Consequence |
|---|---|
| Full text is more sensitive than abstracts | RQ1 analyses full papers (plus abstract and introduction as separate levels); the benchmark stays on abstracts |
| Only open-access biomed papers can be downloaded | Biomed is sampled from the PubMed Central open-access subset |
| Marker words fall back in 2026; topic words cause false hits (*speech enhancement*) | Marker words are never used alone. The full benchmark derives a data-driven word list from the current models' outputs and reports it next to the frozen list |
| Gemini's free tier allows only 20 requests/day | gpt-oss and Qwen (Groq) carry the full benchmark; Gemini runs on a subset |
| Model aliases change silently (3.5 requested, 3.6 served) | The served version is logged and reported per output |
| Domains separate in embedding space | Convergence is measured within domain and topic |

---

## 5. Limitations

**Of the pilot specifically**
- **Very small samples:** 4 papers per domain and year, and at most 23 benchmark abstracts. No effect is statistically established; the confidence intervals are wide, and single papers move yearly means (e.g. the CS 2026 marker rate).
- **Benchmark overlap:** in the pilot, the benchmark abstracts are the pre-ChatGPT papers of the longitudinal sample. The full study keeps them in separate sets.
- **Only 2 topics per domain** (cs.CL/cs.LG; cancer/cardiovascular). The results may not generalise to other fields.

**Of the design** (to be addressed or stated in the final report)
- **No ground truth.** Nobody knows which real papers used AI, so the method estimates AI influence under the assumption that real use resembles the benchmark conditions. It does not detect individual papers.
- **Model mismatch.** Authors mostly used ChatGPT models; the benchmark uses free models (OpenAI's open-weight gpt-oss is the closest). Model choice affects the calibration.
- **Confounding drift.** Writing style changes for other reasons too: new topics, new venues, conventions, grammar tools that existed before ChatGPT. Comparing against the pre-2022 trend and within topics reduces this, but cannot eliminate it.
- **Open-access bias.** Biomed full texts come only from open-access journals, whose papers may differ from paywalled ones.
- **arXiv HTML:** some papers have no HTML rendering (1 of 28 in the pilot) and are replaced by another paper from the same day; full-text cleaning is heuristic (e.g. leftover "(Fig. )" references).
- **Metric limitations:**
  - Readability formulas are rough for technical text.
  - The spaCy small model mis-parses some scientific sentences.
  - MiniLM is a general-domain embedding model, and chunk averaging smooths within-paper variation.
- **Free tiers.** Rate limits restrict how many conditions and repeats are feasible; sampling is at provider defaults, so outputs vary between runs.

---

---

## 6. Next steps

1. **Full longitudinal corpus:** about 100 papers per domain and year (≈ 1,400), stratified by topic, all with full text. A corpus card records exclusion counts.
2. **Full benchmark:** 100–150 pre-ChatGPT abstracts held out from the longitudinal corpus, under all conditions, run on larger open-weight LLMs self-hosted on GPUs (HPC), without free-tier quotas. A data-driven marker list is derived from the outputs.
3. **Calibration:** combine the metrics that respond consistently to AI into an interpretable score. Measure its false-positive rate on held-out human papers, then estimate AI influence per year and domain with confidence intervals.
4. **Convergence:** semantic dispersion within domain and topic over time.


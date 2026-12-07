# Pilot study and intermediate milestone

This document collects everything about the pilot study (07.12.2026) and the material for the intermediate milestone:
- the design and how the papers were chosen,
- every result with its numbers,
- what the pilot changed in the plan,
- limitations and pending work,
- slide-by-slide content for the presentation (15.12.),
- a draft of the short report (submission 14.12., 10:00).

All numbers come from `reports/pilot_summary.md`, produced by `scripts/pilot_report.py`. Figures are in `reports/figures/`.

---

## 1. Summary

- **Goal.** Validate the full pipeline, from paper selection to metrics, figures and a controlled AI experiment, on a small sample before scaling up. This is what the supervisors asked for on 26.11.: a ~20-paper pilot, implemented metrics and a detailed metric specification.
- **Scale.**
  - 56 papers: 4 CS + 4 biomedical for every year 2020–2026, each analysed as abstract, full text and introduction.
  - A controlled experiment: 4 pre-ChatGPT abstracts × 3 AI conditions × 3 LLMs = 36 AI texts, with no failed calls.
- **Main observations** (directions only; *n* is too small for claims):
  1. The three AI conditions form a clear ladder of intervention strength. Similarity to the original: proofread 0.998 > rewrite 0.96–0.98 > generate 0.87–0.91.
  2. Rewriting and generation move four of the six key metrics in the same direction as real papers after 2022: more marker words, higher lexical diversity, higher reading grade, less passive voice.
  3. Full papers show the post-ChatGPT shift more clearly than abstracts. In CS, the reading-grade effect is Cliff's δ = 0.83 in full text vs 0.27 in abstracts; in biomed, the marker-word effect is 0.55 vs 0.04.
  4. Marker words alone are unreliable. In a larger sample of CS abstracts, their rate rose until 2025 and then fell back to below the 2022 level in 2026.
- **Status.** The pilot is complete and reproducible with four commands. The slides and short report are drafted below.

---

## 2. Design

### 2.1 Research questions

1. **RQ1, longitudinal:** How have the statistical, linguistic and semantic characteristics of scientific papers changed from 2020 to 2026, and are papers becoming more alike?
2. **RQ2, controlled:** How do AI proofreading, rewriting and generation, by different LLM families, change the same characteristics?
3. **RQ3, calibration (later phase):** Using the controlled experiment as a reference, how much AI influence can be estimated in recent papers, and at what false-positive rate?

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

- **Base texts:** 4 abstracts from 2020–2022 (2 CS, 2 biomed), chosen at random from the pilot corpus.
- **Conditions** (prompts in `configs/intervention.yaml`; the original abstract is the control):
  - **proofread:** fix grammar, spelling and punctuation only.
  - **rewrite:** improve clarity, flow and style; keep every claim, method, number and result.
  - **generate:** two steps. The model first extracts terse key facts from the abstract, then writes a new abstract from the title and those facts only, so it writes from the research content instead of editing the human wording.
- **Models** (all on free tiers, sampling at provider defaults):

  | Model | Developer | Served through |
  |---|---|---|
  | gpt-oss-120b | OpenAI (open-weight) | Groq |
  | Qwen 3.8 27B | Alibaba | Groq |
  | Gemini Flash | Google | Google AI Studio |

  A `gemini-3.5-flash` request was answered by `gemini-3.6-flash`. The served version is logged and reported.
- **Provenance per output:** source ID, condition, model, requested and served version, prompt hash, request ID, token counts, timestamp.

---

## 3. Results

### 3.1 The AI conditions form a ladder (benchmark, n = 4 abstracts per model)

Cosine similarity of the AI version to the original abstract:

| Model | proofread | rewrite | generate |
|---|---|---|---|
| Gemini Flash | 0.998 | 0.977 | 0.909 |
| gpt-oss-120b | 0.997 | 0.958 | 0.888 |
| Qwen 3.8 27B | 0.999 | 0.984 | 0.868 |

Proofreading leaves the text almost unchanged; generation changes it the most. The conditions therefore cover a range of AI involvement, which the calibration (RQ3) needs.

### 3.2 What AI changes (mean change vs. the original abstract)

| Model / condition | Marker words / 1k | MATTR | FK grade | Passive share |
|---|---|---|---|---|
| Gemini, rewrite | +6.0 | +0.032 | +2.1 | −0.12 |
| Gemini, generate | +2.7 | +0.067 | +3.4 | −0.33 |
| gpt-oss, rewrite | −0.2 * | +0.034 | +1.1 | −0.31 |
| gpt-oss, generate | +4.2 | +0.092 | +1.4 | −0.29 |
| Qwen, rewrite | +4.1 | +0.024 | +0.9 | −0.14 |
| Qwen, generate | +6.6 | +0.086 | +3.0 | −0.31 |
| any model, proofread | ≈ 0 | ≈ 0 | ≤ +0.4 | ≈ 0 |

\* One gpt-oss rewrite removed marker words that the human original already contained; the other three rewrites added none or some.

Sentence length and the noun/verb ratio do not move consistently across models. They are candidates for weaker metrics.

Figures: `pilot_intervention.png`, `pilot_preservation.png`.

### 3.3 Real papers before vs. after ChatGPT (n = 12 pre, 16 post per domain)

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

## 4. What the pilot changed in the plan

| Finding | Consequence |
|---|---|
| Full text is more sensitive than abstracts | RQ1 analyses full papers (plus abstract and introduction as separate levels); the benchmark stays on abstracts |
| Only open-access biomed papers can be downloaded | Biomed is sampled from the PubMed Central open-access subset |
| Marker words fall back in 2026; topic words cause false hits (*speech enhancement*) | Marker words are never used alone. Phase 3 derives a data-driven word list from the current models' outputs and reports it next to the frozen list |
| Gemini's free tier allows only 20 requests/day | gpt-oss and Qwen (Groq) carry the full benchmark; Gemini runs on a subset |
| Model aliases change silently (3.5 requested, 3.6 served) | The served version is logged and reported per output |
| Domains separate in embedding space | Convergence is measured within domain and topic |

---

## 5. Limitations

**Of the pilot specifically**
- **Very small samples:** 4 papers per domain and year, and 4 abstracts per model. No effect is statistically established; the confidence intervals are wide, and single papers move yearly means (e.g. the CS 2026 marker rate).
- **Benchmark overlap:** in the pilot, the 4 benchmark abstracts also belong to the 56 longitudinal papers. The full study keeps them in separate sets.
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

## 6. Pending work

| Task | Due | Phase |
|---|---|---|
| 1:1 with supervisors: corpus size, Gemini on a subset, open-access restriction, methods sections | **08.12.** | 1 |
| Finalise milestone slides and short report from this document | draft **12.12.**, submit **14.12. 10:00** | 1 |
| Rehearse the talk (the kick-off feedback asked for shorter delivery) | before **15.12.** | 1 |
| Exam registration | by **27.12.** | – |
| Full longitudinal corpus: ~100 papers per domain and year (~1,400), topic-stratified, with full texts; corpus card with exclusion counts | 16.–23.12. | 2 |
| Full benchmark: ~100–150 held-out pre-ChatGPT abstracts × 3 conditions; gpt-oss and Qwen on all, Gemini on a subset; data-driven marker list | 24.12.–06.01. | 3 |
| Composite AI-presence score, calibration (false-positive rate on held-out human papers), yearly estimates with CIs, convergence within topics | 07.–17.01. | 4 |
| 1:1 with first results | 12.01. | 4 |
| Final presentation: draft to supervisors | 22.01. (deadline 25.01.), upload 01.02. | 5 |
| Code cleanup + 4-page documentation | by 31.03.2027 | 6 |

Smaller open items: optional analysis notebook; a licence for the public repository.

---

## 7. Slide content (milestone presentation, 15.12.)

About 10 minutes, one message per slide; adjust to the slot length the course sets. The speaker notes are kept short on purpose (the kick-off ran over time).

**Slide 1: Title**
- *Characterizing the use, influence and impact of AI in Science: pilot study and next steps*
- Name, programme, supervisors, date.

**Slide 2: Recap: problem and questions**
- LLMs are widely used to write papers, but detectors disagree and flag edited human text.
- Approach: measure how papers change over time, and calibrate those changes with a controlled AI experiment.
- RQ1 (longitudinal), RQ2 (controlled), RQ3 (calibration), in one line each.
- *Note:* 30 seconds; the supervisors know this.

**Slide 3: What changed since the 1:1** (answers to the feedback)
- Pilot built and run end to end (requested: ~20 papers → done with 56).
- Metric specification written (`docs/metrics.md`).
- Scope decisions: full papers for RQ1, abstracts for the benchmark; no citations, no peer reviews; free-tier LLMs.

**Slide 4: Pilot design**
- Visual: pipeline diagram (selection → full text → metrics → report; benchmark branch).
- 56 papers: 4 CS + 4 biomed per year, 2020–2026; arXiv cs.CL/cs.LG, PubMed cancer/cardiovascular.
- Each paper analysed as abstract, full text and introduction.
- Benchmark: 4 pre-ChatGPT abstracts × proofread / rewrite / generate × gpt-oss, Qwen, Gemini.

**Slide 5: How papers are selected** (the kick-off asked for concreteness)
- One random paper per random day of the year, so the sample spreads over the year.
- Filters: primary category / MeSH topic; research articles only; abstract length 100–400 words; full text available.
- arXiv versioning: use v1 and drop papers revised after ChatGPT.
- Reproducible: fixed seed and committed ID list.

**Slide 6: Result 1: the AI conditions form a ladder**
- Visual: `pilot_preservation.png`.
- Similarity to the original: proofread 0.998 > rewrite ≈ 0.97 > generate ≈ 0.89, for all three models.
- *Message:* the conditions span light to heavy AI involvement, which the calibration needs.

**Slide 7: Result 2: what AI changes**
- Visual: `pilot_intervention.png` (or the table from §3.2).
- Rewrite/generate: more marker words, higher lexical diversity and grade, less passive voice. Proofread: no change.
- Sentence length and noun/verb ratio are inconsistent, so they are weaker metrics.

**Slide 8: Result 3: real papers move the same way, and full text shows it more clearly**
- Visual: `pilot_levels.png`.
- Same four metrics shift after 2022; the effects are larger in full text (CS grade δ 0.83 vs 0.27; biomed marker words δ 0.55 vs 0.04).
- *Caveat on the slide:* n = 12 vs 16 per domain, so these are directions only.

**Slide 9: Result 4: marker words are not enough**
- Visual: the table from §3.4 (or a small bar chart of rate per year with CIs).
- Rate rose 2022 → 2025, then fell to 1.1 per 1k tokens in 2026, below 2022.
- *Message:* authors and models adapt (coevolution), so combining metrics is necessary. This supports the project's design.

**Slide 10: Limitations and lessons**
- Small n; no ground truth; model mismatch; open-access bias; style drift unrelated to AI.
- Lessons: log the served model version; build a data-driven word list; measure convergence within topics.

**Slide 11: Next steps and timeline**
- Visual: phase timeline.
- Full corpus (~1,400 papers) by 23.12.; full benchmark by 06.01.; calibration and analysis by 17.01.; final presentation 25.01.
- Questions for the supervisors (open-access restriction; Gemini on a subset; corpus size).

---

## 8. Short report (draft)

> **Characterizing the use, influence and impact of AI in Science: intermediate report**
>
> **Motivation.** Since the release of ChatGPT in November 2022, researchers increasingly use large language models (LLMs) to edit and draft scientific papers. Detecting such use in individual papers is unreliable: detectors disagree, misclassify carefully edited human text, and depend on vocabulary that authors learn to avoid. This project therefore measures how scientific writing changes at the corpus level and calibrates those changes with a controlled experiment. It asks how statistical, linguistic and semantic characteristics of papers changed from 2020 to 2026 (RQ1), how AI proofreading, rewriting and generation change the same characteristics (RQ2), and how much AI influence can be estimated from these signals (RQ3).
>
> **Pilot design.** The pilot validates the full pipeline on 56 papers: four computer-science papers (arXiv cs.CL and cs.LG) and four biomedical papers (PubMed, MeSH *Neoplasms* and *Cardiovascular Diseases*) for every year from 2020 to 2026. Papers are drawn by choosing random days of each year and one random eligible paper per day. Only original research articles with 100–400-word abstracts and an available full text qualify: the first arXiv version, or the PubMed Central open-access copy. For arXiv, papers revised after ChatGPT although written before it are excluded, because arXiv serves the latest version. Full texts are reduced to running prose (no references, figures, tables, equations or appendices) and analysed alongside the abstract and the introduction. For the controlled experiment, four pre-ChatGPT abstracts were proofread, rewritten, or regenerated from extracted key facts by three LLM families (gpt-oss-120b, Qwen 3.8 27B, Gemini Flash), with full provenance logged. Metrics cover vocabulary (an LLM marker-word list, lexical diversity), syntax and style (sentence length, readability, passive voice, part-of-speech profile) and semantics (sentence-embedding similarity and dispersion). Effects are reported as Cliff's δ.
>
> **Results.** The three AI conditions form the intended gradient of intervention strength: similarity to the original is 0.998 for proofreading, 0.96–0.98 for rewriting and 0.87–0.91 for generation. Rewriting and generation consistently increase marker words, lexical diversity and reading grade and reduce passive voice, while proofreading changes almost nothing. Real papers published after ChatGPT differ from earlier ones in the same four directions. The differences are larger in full texts than in abstracts (e.g. CS reading grade: δ = 0.83 vs 0.27; biomedical marker words: δ = 0.55 vs 0.04), which supports analysing full papers. A larger diagnostic sample of 40 CS abstracts per year shows that the marker-word rate rose from 1.9 per 1,000 tokens in 2022 to 4.8 in 2025, but fell to 1.1 in 2026. This is consistent with authors and models adapting to publicised "AI words", and shows why a vocabulary list alone cannot track AI influence.
>
> **Limitations.** With four papers per domain and year, the pilot establishes directions, not effects. There is no ground truth for which papers used AI, so estimates depend on how well the benchmark conditions resemble real use, and the free models differ from those most authors used. Biomedical full texts are limited to open-access papers, and changes in writing style also have causes other than AI.
>
> **Next steps.** The full study scales the corpus to about 100 papers per domain and year with topic stratification, extends the benchmark to 100–150 held-out abstracts, derives a data-driven marker list from current models, and combines the responsive metrics into a calibrated, interpretable AI-presence estimate with false-positive rates on held-out human papers.

---

## 9. Questions for the supervisors (1:1, 08.12.)

1. **Corpus size:** is ~100 papers per domain and year enough, or should the study aim for more?
2. **Open access:** is restricting biomedical full texts to the PMC open-access subset acceptable?
3. **Sections:** should methods sections be analysed separately or excluded, since their style is field-specific?
4. **Models:** is it acceptable for gpt-oss and Qwen to carry the full benchmark, with Gemini on a subset (free-tier limit of 20 requests per day)?
5. **Milestone format:** slot length and the expected length of the short report.

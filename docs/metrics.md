# Metric Specification (v0)

Every metric is computed **per text** and then aggregated per group (year × domain × topic, or condition × model). The same code runs on the longitudinal corpus and on the controlled benchmark, so the two can be compared directly.

**Text levels.** The longitudinal corpus is measured at three levels of the same papers: `abstract`, `fulltext` (all prose sections joined) and `intro` (introduction-type sections). The benchmark uses abstracts only, so calibration (§4) transfers directly to the abstract level. For full text it is an approximation, to be checked against the abstract-level estimate.

**Full-text cleaning** (`data/fulltext.py`). Kept: running prose of the body sections. Removed: title, abstract, references, figures, tables and captions, display math, footnotes, acknowledgements/funding/declarations, appendices, supplementary material. Inline math becomes the digit `0`, which the parser reads as a noun-like token and the lexical tokenizer ignores. Section types (intro, related, methods, results, discussion, conclusion, other) come from heading keywords.

Implementation: `src/aiscience/metrics/` (`statistical.py`, `linguistic.py`, `semantic.py`). Tokens for statistical metrics are lower-cased words. Digits and punctuation are dropped.

Columns: what it measures · how it is computed · expected direction under AI assistance (hypothesis, to be tested in the full benchmark) · caveats.

## 1. Statistical (lexical distribution)

| Metric | Computation | Expected under AI | Caveats |
|---|---|---|---|
| **Marker-word rate** | Frequency per 1k tokens of LLM-associated words (e.g. *delve, intricate, pivotal, showcase, underscore, notably*), from the excess-vocabulary lists of Kobak et al. (2025) and Geng & Trotta (2025) | ↑ | Lists go stale as authors adapt (Geng & Trotta). The frozen list `MARKER_STEMS` (version `v0`) holds 36 stems, prefix-matched. Topic words that are common anyway (*navigation*, *loss landscape*) are deliberately excluded. Also derive a data-driven list from the benchmark |
| **Excess frequency** | Observed word frequency in year *t* minus the frequency extrapolated from the 2020–2022 trend (Kobak et al. method) | > 0 for marker words after 2023 | Needs a large corpus. Run it on the full corpus, not in the pilot |
| **Lexical diversity** | MATTR (window 50) and MTLD | ↓ (more repetitive) or ↑ (more "sophisticated" synonyms); test both | Plain TTR depends on length. Do not use it |
| **Unigram divergence** | Jensen–Shannon divergence of the group's word distribution from the 2020 (human) reference | ↑ after 2023 | Topic drift also raises JSD, so compare within topics |
| **Perplexity** *(optional, not in the pilot)* | Mean token log-likelihood under a small fixed reference LM (e.g. GPT-2 or Qwen-0.5B) | ↓ (LLM text is more predictable) | Model choice affects the score. Fix one model for the whole study |

## 2. Linguistic (syntax, style, readability)

| Metric | Computation | Expected under AI | Caveats |
|---|---|---|---|
| **Sentence length** | Mean and std of tokens per sentence (spaCy sentence splitter) | Mean ↑, std ↓ (more uniform, less "bursty") | Scientific abbreviations break sentence splitting. Check on samples |
| **Readability** | Flesch Reading Ease, Flesch–Kincaid Grade, Gunning Fog (`textstat`) | Grade ↑ / Ease ↓ | Formulae are rough for technical text. Report them, but give them less weight |
| **POS profile** | Proportions of NOUN, VERB, ADJ, ADV, ADP; noun/verb ratio | ADJ/ADV ↑, more nominal style | Normalise by token count |
| **Nominalisation rate** | Share of nouns with suffixes *-tion, -ment, -ness, -ity, -ance* | ↑ | Suffix heuristic. Validate on a sample |
| **Passive voice rate** | Share of sentences with `nsubjpass` / `auxpass` dependencies | ↓ (LLMs prefer active voice, per Reinhart et al. 2025) | Field conventions differ: biomed uses more passive voice. Compare within domain |
| **Syntactic depth** | Mean maximum dependency-tree depth per sentence | ↑ | |
| **Hedges / boosters** | Rate of hedging (*may, might, suggest*) and boosting (*clearly, significantly, crucial*) words per 1k tokens | Boosters ↑ | Lexicon-based. Small frozen lexicons (`LEXICON_VERSION = v0`) in `linguistic.py`, matched on lemmas |

## 3. Semantic (embedding space)

Embedding model: `sentence-transformers/all-MiniLM-L6-v2`, fixed for the whole study (fast, runs on the Mac GPU). SPECTER2 is scientific-domain but needs adapter loading. Revisit only if the pilot shows that MiniLM cannot separate topics.

| Metric | Computation | Expected under AI | Caveats |
|---|---|---|---|
| **Long texts** | MiniLM reads at most 256 word pieces. Full texts are split into chunks of ≤200 words (respecting paragraphs); chunk embeddings are averaged, weighted by length, and re-normalised (`embed_long`) | — | Averaging smooths a paper's internal variation; dispersion of full papers is therefore not comparable in size to that of abstracts. Compare within a level only |
| **Content preservation** *(benchmark only)* | Cosine similarity of the intervention output to the original abstract | proofread > rewrite > generate | Sanity check that the conditions differ as intended |
| **Within-topic dispersion** | Mean pairwise cosine distance among abstracts of the same topic and year | ↓ over time = **convergence** | Sensitive to sample size. Subsample to equal *n* per cell |
| **Distance to human centroid** | Cosine distance to the 2020 same-topic centroid | ↑ after 2023 | Topic drift is a confound. Use the topic-stratified sample |
| **Projection on the AI direction** | Project the embedding onto (AI-condition centroid − human centroid), learned on the benchmark | ↑ after 2023 | Learn on the benchmark, apply to the longitudinal corpus, and never mix the two sets |

## 4. Composite AI-presence score and calibration (full study)

1. **Select** the metrics that respond monotonically to intervention strength and are stable across model families (full-benchmark results).
2. **Standardise** each metric against the pre-2022 human distribution (z-scores).
3. **Combine** with a simple, interpretable model: a logistic regression or linear discriminant between `original` and AI conditions on the benchmark. Report the coefficients: the score must stay interpretable, not a black-box detector.
4. **Calibrate:**
   - *False-positive rate:* the share of held-out pre-2022 human abstracts that score above the threshold.
   - *Synthetic bounds:* the score distribution under `proofread` (lower bound of detectable AI presence) and under `generate` (upper bound).
5. **Estimate prevalence** per year and domain. Either (a) take the mean score's position between the human and AI bounds, or (b) use a distributional mixture estimate in the style of Liang et al. (2024): fit α in `P_year = (1−α)·P_human + α·P_AI` by maximum likelihood. Option (b) is more principled. Do (a) first.

## 5. Reporting conventions

- Bootstrap 95% confidence intervals for every group mean.
- Effect sizes (Cohen's d or Cliff's δ), not only p-values. Correct for multiple metrics (Holm).
- Every figure states *n* per group.

## 6. Pilot observations (10.12.)

- **Marker words carry topic confounds.** In the pilot, 2 of the 17 matches in 2025 came from topic terms, not style: *enhancement* in a speech-enhancement paper, and *comprehensive* in a paper title. The `v0` list stays frozen for comparability. The full benchmark derives a data-driven list from the benchmark (words whose frequency rises from original to AI output), and the full analysis compares within topics.
- The embedding space separates the two domains along the first principal component, so the semantic metrics capture topic as intended. Convergence must therefore be measured *within* domain and topic.
- **Marker words fall back in 2026 (CS).** The pilot's 2026 CS abstracts had no marker words at all. A larger independent sample (`scripts/check_markers.py`, 40 CS abstracts per year from cs.CL + cs.LG, seed 7) confirms a real drop, not 4-paper noise:

  | year | n | rate / 1k tokens [95% bootstrap CI] | share with ≥1 marker | top stems |
  |---|---|---|---|---|
  | 2022 | 40 | 1.93 [0.91, 3.07] | 25% | leverag, enhanc, crucial |
  | 2024 | 40 | 4.42 [2.56, 6.59] | 48% | enhanc, leverag, comprehensive |
  | 2025 | 40 | 4.79 [2.83, 7.15] | 48% | leverag, enhanc, comprehensive |
  | 2026 | 40 | 1.07 [0.31, 2.01] | 15% | leverag, showcas, comprehensive |

  This is consistent with human–LLM coevolution: authors avoid words once they are publicised, and newer models write differently (Geng & Trotta 2025). A frozen list can therefore show a false *decline* in AI use. Consequences: (1) the marker rate is never used alone; the linguistic and semantic metrics carry the 2026 estimate. (2) the full benchmark derives a data-driven marker list from the benchmark outputs of the *current* models. (3) The longitudinal analysis reports the v0 list and the data-driven list side by side.


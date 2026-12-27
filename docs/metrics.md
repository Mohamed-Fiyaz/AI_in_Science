# Metric Specification (v1)

Every metric is computed **per text** and then aggregated per group (year × domain × topic, or condition × model). The same code runs on the longitudinal corpus and on the controlled benchmark, so the two can be compared directly.

**Text levels.** The longitudinal corpus is measured at three levels of the same papers: `abstract`, `fulltext` (all prose sections joined) and `intro` (introduction-type sections). The benchmark uses abstracts only, so calibration (§4) transfers directly to the abstract level. For full text it is an approximation, to be checked against the abstract-level estimate.

## 0. Preprocessing

**Abstract cleaning** (`data/clean.py`, applied when a paper is collected; the raw text is kept in `abstract_raw`). Inline LaTeX math becomes the placeholder `0` (as in the full text), except a lone symbol, which is written as that symbol (`1.57$\times$` → `1.57×`, `$\sim$30\%` → `~30%`); LaTeX commands are dropped (`\emph{x}` → `x`) and escapes unescaped (`\%` → `%`). URLs are removed; a short sentence (≤ 25 words) that holds a URL or a trial-registry ID is removed as a note ("Code is available at …", "Trial registration: NCT…"). Publisher trailers (© …, "All rights reserved", "How to cite this article") are removed. PubMed section labels (BACKGROUND, METHODS, …) are XML attributes and never enter the text, so structured abstracts become one paragraph, like arXiv ones. These strings appear from a given journal or year onward, so left in they would look like a change in writing over time (Kobak et al. 2025 cleaned PubMed with over 100 regular expressions for this reason). On the pilot, 7 of 56 abstracts change; on the main corpus, 198 of 1,428 (952 words in total; details in [`CORPUS.md`](CORPUS.md)).

**Sampling filters** (configs, `data/arxiv.py`, `data/pubmed.py`). English research articles with an abstract of 100–400 words. PubMed excludes reviews, editorials, letters, case reports, errata and retractions by publication type; arXiv surveys, reviews, tutorials and position papers are excluded by title (`clean.is_review_title`), because arXiv stopped accepting them in CS in late 2025 (Elazar & Antoniak 2026). arXiv papers revised more than 180 days after v1, or written before ChatGPT and revised after it, are dropped (the API serves the latest abstract); for the remaining revised papers the main corpus uses the abstract printed in v1 (`arxiv.use_v1_abstracts`). Papers whose body is not English are dropped (`clean.is_english`). A paper enters a corpus once, even if it carries two sampled MeSH terms, and the benchmark set excludes every paper of the main corpus.

**Full-text cleaning** (`data/fulltext.py`). Kept: running prose of the body sections. Removed: title, abstract, references, figures, tables and captions, display math, footnotes, acknowledgements/funding/declarations, appendices, supplementary material. Inline math becomes the digit `0`, which the parser reads as a noun-like token and the lexical tokenizer ignores. Also removed: URLs, LaTeX that failed to convert, short publisher notices (© IEEE/ACM …), and the empty brackets left when a linked figure number or citation year is removed ("(Fig. )", "(Smith et al., )"). Boilerplate sections are matched by their exact heading, so topical headings such as *Ethical implications* stay. Section types (intro, related, methods, results, discussion, conclusion, other) come from heading keywords.

Implementation: `src/aiscience/metrics/` (`statistical.py`, `linguistic.py`, `semantic.py`). Tokens for statistical metrics are lower-cased words. Digits and punctuation are dropped.

Columns: what it measures · how it is computed · expected direction under AI assistance (hypothesis, to be tested in the full benchmark) · caveats.

## 1. Statistical (lexical distribution)

| Metric | Computation | Expected under AI | Caveats |
|---|---|---|---|
| **Marker-word rate** | Frequency per 1k tokens of LLM-associated words (e.g. *delve, intricate, pivotal, showcase, underscore, notably*), from the excess-vocabulary lists of Kobak et al. (2025) and Geng & Trotta (2025) | ↑ | Lists go stale as authors adapt (Geng & Trotta). The frozen list `MARKER_STEMS` (version `v0`) holds 36 stems, prefix-matched; each part of a hyphenated compound is matched separately, so hyphenation (*data enhanced* → *data-enhanced*) does not hide a hit. Topic words that are common anyway (*navigation*, *loss landscape*) are deliberately excluded. Also derive a data-driven list from the benchmark |
| **Marker words named / not named in a prompt** (`named_stems`) | The marker rate split into the stems a prompt names and the rest. The `rewrite_avoid` prompt names 13 of the 36 stems | Named: ↓ by request (no evidence). Not named: the real test | Benchmark only. A drop in named stems was asked for, so only the unnamed part says whether a model avoids "AI wording" in general |
| **Benchmark-derived AI words** (`derive_markers`, `word_rate`, column `derived_marker_rate`) | Words the *rewrite* and *generate* versions use far more often than their human originals: share of texts containing the word, smoothed (a+1)/(n+1); kept if in ≥ 5 % of AI texts, ≥ 2× as often as in the originals, and ≥ 1.5× as often in at least 3 models (all, if fewer). Words that occur in any prompt are excluded. Rate = exact word matches per 1k tokens | ↑ | Learned on the held-out benchmark, applied to the longitudinal corpus (never the other way round). Reflects today's models, where the v0 list reflects 2023–24 vocabulary. Because original and AI versions share their topic, topic words cancel out. Kobak et al.'s published 900-word list is not used: it was selected on PubMed abstracts of the same years as our biomed corpus, so a rise there would be partly built in |
| **Excess frequency** | Observed word frequency in year *t* minus the frequency extrapolated from the 2020–2022 trend (Kobak et al. method) | > 0 for marker words after 2023 | Needs a large corpus. Run it on the full corpus, not in the pilot |
| **Lexical diversity** | MATTR (window 50) and MTLD | ↓ (more repetitive) or ↑ (more "sophisticated" synonyms); test both | Plain TTR depends on length. Do not use it |
| **Unigram divergence** | Jensen–Shannon divergence of the group's word distribution from the 2020 (human) reference | ↑ after 2023 | Topic drift also raises JSD, so compare within topics |
| **Copula rate** (`is_are_rate`) | Occurrences of *is* and *are* per 1k tokens | ↓ (Geng & Trotta 2024, 2025) | A common-word signal: harder for authors to avoid than publicised marker words. Pilot benchmark: 16.7 (original) → 9.4 (rewrite) → 5.4 (generate) |
| **Excess vocabulary** (`document_frequencies`, `excess_frequency`) | Kobak et al. (2025): share of texts per year containing each word, smoothed (a+1)/(b+1); counterfactual q = p₋₂ + 2·max(p₋₂ − p₋₃, 0) from two pre-ChatGPT base years; excess gap δ = p − q, ratio r = p/q | δ > 0 for style words after 2023 | Needs thousands of texts per year: run on full texts or a large abstract-only sample, not on 100 abstracts. Its output is the data-driven marker list |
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
| **Biber features** (Reinhart et al. 2025) | Per 1k words: present participial clauses (VBG heading an `advcl`/`acl` without auxiliary), phrasal coordination (`cc` attached to a noun, adjective or adverb), downtoners (*almost, barely, slightly …*). Share of sentences with an agentless passive (passive, no `agent`) | Participial clauses ↑ (2–5× in instruction-tuned LLMs), phrasal coordination ↑, agentless passive ↓ | Dependency heuristics; spot-check samples. Pilot benchmark: participial clauses 8.4 → 11.3 (rewrite) → 16.7 (generate); agentless passive 0.28 → 0.19 → 0.13. Downtoners show no effect |
| **Hedges / boosters** | Rate of hedging (*may, might, suggest*) and boosting (*clearly, significantly, crucial*) words per 1k tokens | Boosters ↑ | Lexicon-based. Small frozen lexicons (`LEXICON_VERSION = v0`) in `linguistic.py`, matched on lemmas |

**Parser.** `en_core_web_sm` (pilot). The transformer parser `en_core_web_trf` (`LARGE_SPACY_MODEL`) was tested on all 224 pilot benchmark texts: condition means differed by at most 0.005 for shares and 1.2 per 1k words for rates, and every metric kept the same order of conditions. The small parser therefore stays the default for full texts (the transformer parser is much slower on 1,400 full papers); `trf` re-checks a random subset in the full study.

## 1b. Change measures (benchmark only, `metrics/change.py`)

| Metric | Computation | Pilot (proofread / rewrite / generate) |
|---|---|---|
| **Edit ratio** | (characters deleted + characters added) / original length (Park et al. 2026); measures editing volume, where edit distance counts minimum operations | 0.015 / 0.51 / 1.46 |
| **Number recall** | Share of the original's numbers that appear in the output: a factual-preservation check | 0.97 / 0.83 / 0.63 |

Rewrite lost about 1 in 6 numbers although the prompt said to keep every number. The full benchmark checks why (reformatting such as "95 %" → "95%", or real loss).

## 3. Semantic (embedding space)

Embedding models: `sentence-transformers/all-MiniLM-L6-v2` (22M parameters, pilot) and `Qwen/Qwen3-Embedding-0.6B` (`LARGE_EMBEDDING_MODEL`: 0.6B parameters, 1,024 dimensions, reads 32k tokens, so a whole section fits in one pass). Abstracts are embedded with both models, and every semantic result on abstracts is reported for both: it counts only if both models agree. Full papers use MiniLM only (embedding whole papers with the large model is too slow on a laptop). On the pilot both give the same content-preservation ladder (Qwen3: 0.999 / 0.972 / 0.868).

| Metric | Computation | Expected under AI | Caveats |
|---|---|---|---|
| **Long texts** | MiniLM reads at most 256 word pieces. Full texts are split into chunks of ≤200 words (respecting paragraphs); chunk embeddings are averaged, weighted by length, and re-normalised (`embed_long`) | — | Averaging smooths a paper's internal variation; dispersion of full papers is therefore not comparable in size to that of abstracts. Compare within a level only |
| **Content preservation** *(benchmark only)* | Cosine similarity of the intervention output to the original abstract | proofread > rewrite > generate | Sanity check that the conditions differ as intended |
| **Within-topic dispersion** | Mean pairwise cosine distance among papers of the same subdomain and year (17 per cell), averaged over the six subdomains. Change after ChatGPT tested by permuting years *within* each subdomain (`convergence.dispersion_shift`), so the topic mix cannot cause it; placebo 2022 vs. 2020 | ↓ over time = **convergence** | Equal *n* per cell by design. Main corpus: the two embedding models disagree on abstracts (MiniLM: CS more alike; Qwen3: both domains less alike), so there is no robust convergence result |
| **Distance to human centroid** | Cosine distance to the 2020 same-topic centroid | ↑ after 2023 | Not used: topic drift dominates it. Replaced by the projection on the AI direction, which cancels topic |
| **Local coherence** (per text) | Mean and std of cosine similarity between consecutive sentences (`local_coherence`, `sentence_features`) | Mean ↑, std ↓ (smoother text) | Pilot: no effect for proofread or rewrite; generate is *less* coherent (MiniLM 0.46 → 0.42). Exploratory |
| **Semantic spread** (per text) | Mean cosine distance of a text's sentences to its own centroid (`semantic_spread`) | ↓ (one idea restated) | Pilot: rewrite slightly lower (0.287 → 0.271), generate higher. Exploratory |
| **Vendi score** (group) | exp(entropy of the eigenvalues of K/n), K = cosine similarity matrix (Friedman & Dieng 2023): the effective number of distinct texts | ↓ (homogenisation) | Compare groups of equal *n* (or report Vendi / n). Notices clusters that mean pairwise distance misses. Pilot: generate less diverse with MiniLM (0.77 → 0.72 per text), not with Qwen3 |
| **Nearest-neighbour similarity** (per text) | Mean cosine similarity to the *k* = 5 most similar texts of the same subdomain and year (`knn_similarity`) | ↑ (typicality) | Needs the topic-stratified sample |
| **Abstract–body similarity** (per paper) | Cosine similarity between a paper's abstract and its full-text embedding | Open question: an abstract generated from the paper may sit closer to it | Uses `rowwise_similarity`; full-text level only |
| **Projection on the AI direction** | Direction = mean of (AI version − its own original) over the benchmark's rewrite and generate pairs, so the content cancels (`convergence.edit_direction`); each abstract is projected onto it, measured from the mean benchmark original (`convergence.project`). Checked out-of-fold on the benchmark (grouped 5-fold): AUC rewrite / generate 0.63 / 0.70 (MiniLM), 0.81 / 0.94 (Qwen3); proofread 0.51 | ↑ after 2023 | Abstracts only. Learned on the benchmark, applied to the longitudinal corpus. The size of the move is not an AI share: other change of the period can point the same way |

## 4. Composite AI-presence score and calibration

Implemented in `analysis/calibration.py` and `scripts/calibrate.py` (26.12.). Everything is fitted on the held-out benchmark; the longitudinal papers are only scored. Abstracts only, because the benchmark has abstracts only.

1. **Metrics:** the six key metrics (fixed in the pilot) plus the benchmark-derived word rate. They are not filtered by the RQ1 direction check, so that the RQ1 trend cannot select its own evidence; the regression decides their weights.
2. **Standardise** each metric per domain against the human reference, the benchmark originals (pre-ChatGPT): z = (value − mean) / sd. A missing value counts as z = 0.
3. **Combine** with a logistic regression (scikit-learn defaults, L2, balanced class weights): `original` against `rewrite` + `generate` of all four models. The score is the log-odds of *AI-edited*. `proofread` (no measurable change) and `rewrite_avoid` (adversarial) are only scored, never trained on. Correlated metrics can take weights against their own direction; the report shows a variant without word lists for the style metrics' own directions.
4. **Calibrate out-of-fold:** 5-fold cross-validation with the versions of one abstract in the same fold. The derived word list, the z-score reference and the regression are re-fitted in every fold, so the list cannot leak into the test fold. Threshold: Youden's J on the out-of-fold scores. Reported: AUC, false-positive rate on the originals, detection rate per model and condition.
5. **Estimate prevalence** per domain and year, two ways: (a) the mixture weight α in `f_year = (1−α)·f_human + α·f_AI`, with f the kernel density of the out-of-fold score of originals and of rewrite + generate, found by maximum likelihood (`score_mixture_alpha`, Liang et al. 2024 applied to the score); (b) the share above the threshold corrected with Rogan–Gladen (`rogan_gladen`), specificity and sensitivity from step 4. 95% bootstrap CIs over the papers of a cell (500 resamples).
6. **Checks:** the 2020–2022 papers are never used for fitting, so their estimates are an independent false-positive check (should be ≈ 0). Robustness: the score without word lists, the score from word lists only, and Liang et al.'s word-occurrence mixture (`fit_alpha`) on the derived list.
7. **Meaning:** α is the share of abstracts that look like a substantial rewrite or a generated abstract by current open models. Proofreading is invisible, so it is a lower bound on any AI use.

## 5. Reporting conventions

- Bootstrap 95% confidence intervals for every group mean.
- Show the value in real units first (before → after, or a yearly plot), then the effect size, then the p-value.
- Effect size: Cliff's δ with a bootstrap CI. Significance: two-sided Mann–Whitney U test (`stats.mann_whitney_p`), the test that matches Cliff's δ. Holm correction (`stats.holm`) over all tests of a family: the six key metrics × 2 domains × 2 text levels (fixed in the pilot), and all other metrics as a separate exploratory family.
- Placebo: the same test within the pre-ChatGPT years (2020 vs. 2022).
- Benchmark (paired: every AI version against its own original): Cliff's δ between AI versions and originals, Wilcoxon signed-rank test (`stats.wilcoxon_p`), Holm over the six key metrics × models × conditions. Direction check: how many models move a metric in the same direction as the real papers did after ChatGPT (`benchmark.direction_agreement`).
- Every figure states *n* per group.

## 6. Pilot observations (10.12.)

- **Marker words carry topic confounds.** In the pilot, 2 of the 17 matches in 2025 came from topic terms, not style: *enhancement* in a speech-enhancement paper, and *comprehensive* in a paper title. The `v0` list stays frozen for comparability. The full benchmark derives a data-driven list from the benchmark (words whose frequency rises from original to AI output), and the full analysis compares within topics.
- The embedding space separates the two domains along the first principal component, so the semantic metrics capture topic as intended. Convergence must therefore be measured *within* domain and topic.
- **Marker words fall back in 2026 (CS).** The pilot's 2026 CS abstracts had no marker words at all. A larger independent sample (`scripts/check_markers.py`, 40 CS abstracts per year from cs.CL + cs.LG, seed 7, days up to 11.12.2026) also shows a drop:

  | year | n | rate / 1k tokens [95% bootstrap CI] | share with ≥1 marker | top stems |
  |---|---|---|---|---|
  | 2022 | 40 | 2.08 [1.05, 3.24] | 28% | leverag, enhanc, crucial |
  | 2024 | 40 | 4.51 [2.61, 6.68] | 48% | enhanc, leverag, comprehensive |
  | 2025 | 40 | 4.83 [2.83, 7.19] | 48% | leverag, enhanc, comprehensive |
  | 2026 | 40 | 0.86 [0.29, 1.58] | 15% | enhanc, leverag, multifaceted |

  The 2026 value of this small check depends on which days are drawn: with end dates between 06.12. and 27.12. it ranges from 0.86 to 2.28 per 1k tokens (15–30 % of abstracts with a marker), so the size of the drop is not reliable at n = 40. The main corpus (102 CS abstracts per year, fixed end date) confirms the direction: fixed-list markers 6.01 (2025) → 2.34 (2026) per 1,000 words in CS abstracts, 3.42 → 1.53 in full papers (`reports/main_longitudinal.md` §2b).

  This is consistent with human–LLM coevolution: authors avoid words once they are publicised, and newer models write differently (Geng & Trotta 2025). A frozen list can therefore show a false *decline* in AI use. Consequences: (1) the marker rate is never used alone; the linguistic and semantic metrics carry the 2026 estimate. (2) the full benchmark derives a data-driven marker list from the benchmark outputs of the *current* models. (3) The longitudinal analysis reports the v0 list and the data-driven list side by side.


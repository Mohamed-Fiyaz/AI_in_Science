# Related work: methods and what this project takes from them

For each paper: the data it used, how it measured AI influence, and what this project adopts (✔ implemented, ◻ planned, ✘ not adopted, with the reason). The code each item refers to is listed in [`OVERVIEW.md`](OVERVIEW.md).

## Kobak, González-Márquez, Horvát & Lause (2025). *Delving into LLM-assisted writing in biomedical publications through excess vocabulary.* Science Advances.

- **Data:** all 15.1 M English PubMed abstracts 2010–2024 (250–4,000 characters).
- **Method:** *excess vocabulary*, modelled on excess mortality. For every word, the share of abstracts per year that contain it. The expected 2024 share extrapolates 2021→2022 linearly (never downwards); the excess is the gap δ = p − q or the ratio r = p / q. Words are annotated as content words (e.g. *covid*) or style words (e.g. *delves*, *showcasing*, *potential*, *crucial*). The excess of a group of style words is a lower bound on the share of LLM-processed abstracts: at least 13.5 % in 2024, up to 40 % in some subgroups.
- **Preprocessing:** over 100 regular expressions removed publisher and editorial strings ("Copyright …", "How to cite this article …"), because they appear from a given year on and would show up as excess words; errata and retraction notices were dropped.
- **Key point:** needs no AI-generated training texts, so it makes no assumption about which model or prompt authors used. COVID-19 is the comparison: LLMs changed the vocabulary more than the pandemic did.
- **Adopted:** ✔ excess frequency (`statistical.excess_frequency`), ✔ abstract cleaning of boilerplate (`data/clean.py`), ✔ PubMed as a source, ◻ data-driven marker list from the excess words, ◻ COVID-era shift (MeSH *Infections*) as a non-AI comparison. **Limit for us:** the method needs thousands of texts per year; it runs on full texts or on a large abstract-only sample, not on 100 abstracts.

## Liang, Izzo, Zhang et al. (2024). *Monitoring AI-modified content at scale: a case study on the impact of ChatGPT on AI conference peer reviews.* ICML.

- **Data:** peer reviews of ICLR, NeurIPS, CoRL and EMNLP 2017–2024; Nature-family reviews as a contrast.
- **Method:** a *distributional* estimate, not a per-text detector. Human texts (pre-ChatGPT) and AI texts (an LLM given the same writing instructions) define two word-occurrence distributions P and Q; a target corpus is modelled as (1 − α)P + αQ and α is fitted by maximum likelihood. The vocabulary is adjectives only, with technical keywords removed (most stable). Validated on mixtures with known α.
- **Findings:** 6.5–16.9 % of review text substantially modified by LLMs; more in reviews close to the deadline and with lower confidence.
- **Adopted:** ✔ the α estimator (`analysis/prevalence.fit_alpha`), ◻ validation on synthetic mixtures built from the benchmark, ◻ adjective-only vocabulary as one variant. ✘ Reviews as data (peer reviews are out of scope).

## Geng & Trotta (2025). *Human-LLM coevolution: evidence from academic writing.* Findings of ACL.

- **Data:** all arXiv abstracts 2018–2024 (≈ 1.3 M; Kaggle metadata), plus WithdrarXiv.
- **Method:** monthly word frequencies per 10,000 abstracts; frequency ratios between periods; a test with GPT-4o-mini revising 1,000 abstracts per year under two prompts: (P1) "Revise the following sentences", (P2) the same but "don't use the following words: realm, pivotal, intricate, showcasing". Also the Binoculars detector on real and revised abstracts.
- **Findings:** words publicised as "ChatGPT words" (*delve*, *intricate*) fell from April 2024, while less publicised ones (*significant*, *additionally*) kept rising, and *is*/*are* kept falling. Authors adapt to the detectors' word lists (coevolution). Binoculars did not separate the years and barely reacted to LLM revision.
- **Adopted:** ✔ *is/are* rate (`statistical.is_are_rate`), ✔ the P2 idea as the `rewrite_avoid` condition, ✔ frozen marker list reported next to other metrics (the pilot's 2026 drop matches their finding). ✘ Binoculars-type detectors (their own results show it unreliable here).

## Reinhart, Markey, Laudenbach et al. (2025). *Do LLMs write like humans? Variation in grammatical and rhetorical styles.* PNAS.

- **Data:** two parallel corpora (12,000 human texts each, six genres incl. academic writing): an LLM continues the first 500 words of a human text and its continuation is compared with the human's second 500 words. GPT-4o, GPT-4o Mini and four Llama 3 variants (8B/70B, base/instruct).
- **Method:** Douglas Biber's 66 lexical, grammatical and rhetorical features; paired Wilcoxon tests with Bonferroni correction; random-forest classification.
- **Findings:** instruction-tuned models use present participial clauses at 2–5× the human rate, nominalisations 1.5–2×, phrasal coordination about 2×, and fewer agentless passives (GPT-4o about 0.5×). Larger models show the same differences as smaller ones; instruction tuning, not size, causes them.
- **Adopted:** ✔ participial clauses, agentless passive, phrasal coordination, downtoners (`linguistic.py`), ✔ nominalisation (already in), ◻ paired tests with multiple-testing correction for the benchmark (each AI version is paired with its original). **Pilot check:** participial clauses 8.4 → 16.7 per 1k words (original → generate), agentless passive 0.28 → 0.13: the same directions.

## Elazar & Antoniak (2026). *LLM-generated or human-written? Comparing review and non-review papers on arXiv.* Findings of EMNLP.

- **Data:** arXiv titles and abstracts (CS, physics, mathematics, statistics), 2020–2025; full text for a subset.
- **Method:** an LLM classifier for review vs. research papers (92 % F1), then two prevalence estimates: Liang et al.'s α and the commercial Pangram detector. α had false positives on pre-ChatGPT papers, so it is corrected with the Rogan–Gladen estimator.
- **Findings:** LLM content rose in both paper types, more in reviews, but there are about six times more LLM-generated research papers than reviews in CS. arXiv's late-2025 ban on CS review papers affects subfields unevenly.
- **Adopted:** ✔ Rogan–Gladen correction (`analysis/prevalence.rogan_gladen`), ✔ surveys and position papers excluded in every year (`clean.is_review_title`), because their share changes with the arXiv policy and they carry more LLM text. ✘ Pangram (commercial, not free).

## Park, Jeong & Kim (2026). *Style as a confound: false positives in AI detection of non-native academic writing.* EMNLP Industry Track.

- **Data:** 135,389 pairs of manuscripts by non-native authors and their professionally edited versions (2018–2025).
- **Method:** 13 detectors (token statistics, zero-shot, classifiers); false-positive rates on pre-ChatGPT texts; paired t-tests with Cohen's d and bootstrap CIs; editing intensity as an *edit ratio* (deleted + added characters / original characters), related to score changes with Spearman correlation.
- **Findings:** false-positive rates from 0 % to 100 %; the same human edits raised the AI score in some detectors and lowered it in others; score shifts grew with editing intensity.
- **Adopted:** ✔ edit ratio (`metrics/change.py`) to measure how much each AI condition changed a text, ◻ false-positive rate on pre-ChatGPT papers as part of calibration. **Lesson:** polished human writing can look "AI-like". The *proofread* condition and the pre-ChatGPT false-positive rate are this project's controls for it.

## Tonja, Sheng, Dycke et al. (2026). *ARR-Dv2: new data from ACL Rolling Review.* AACL.

- **Data and task:** a peer-review corpus from ACL Rolling Review (reviews, rebuttals, meta-reviews); review-score prediction with LLMs, including GPT-OSS-20B.
- **Relevance:** low. Peer reviews are out of scope here. Two useful points: data from closed systems avoids training-data contamination, and an open-weight model of the gpt-oss family is used as an annotator, as here.
- **Adopted:** ✘ (out of scope).

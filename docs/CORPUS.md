# How the corpus was built

This document describes, step by step, how the main longitudinal corpus (RQ1) and the held-out benchmark set (RQ2) are collected, filtered and cleaned. Everything below is done by code in `src/aiscience/data/` and driven by two config files. Anyone who runs the same commands gets the same papers.

```bash
.venv/bin/python scripts/build_corpus.py configs/main.yaml        # 1. sample the main corpus
.venv/bin/python scripts/fetch_fulltext.py --corpus main          # 2. store its full texts
.venv/bin/python scripts/build_corpus.py configs/benchmark.yaml   # 3. sample the held-out set
```

Contents: [1 Design](#1-design) · [2 Sources](#2-sources) · [3 Sampling](#3-sampling) · [4 Filters](#4-filters) · [5 Cleaning](#5-cleaning) · [6 Full text](#6-full-text) · [7 Held-out benchmark set](#7-held-out-benchmark-set) · [8 Reproducibility](#8-reproducibility) · [9 Outputs](#9-outputs) · [10 Result](#10-result) · [11 Known limitations](#11-known-limitations)

---

## 1. Design

| Decision | Choice | Why |
|---|---|---|
| Domains | Computer science (arXiv) and biomedicine (PubMed / PubMed Central) | Two fields with very different writing conventions and different speeds of LLM adoption |
| Subdomains | 6 per domain (below), equal size | A change over time should come from writing, not from a shifting topic mix. Equal cells let us compare within topics |
| Years | 2020–2026 | 2020–2022 is the human baseline (before ChatGPT, 30.11.2022); 2023–2026 is after |
| Size | 17 papers per subdomain and year → 6 × 17 ≈ 100 per domain and year, **1,428 papers** in total | About 100 papers per domain and year, as planned. Enough for bootstrap confidence intervals per year and domain |
| Unit | Full paper **and** its abstract | Full papers showed the post-ChatGPT shift more clearly than abstracts in the pilot |
| Language | English only | All metrics are English-specific |
| Seed | 2027 (main), 2028 (benchmark) | Fixed seeds make the sample reproducible; different seeds keep the two sets independent |

**Subdomains** (`configs/main.yaml`):

| Computer science (arXiv primary category) | Biomedicine (MeSH term, including all narrower terms) |
|---|---|
| cs.CL: computation and language (NLP) | Neoplasms (oncology) |
| cs.LG: machine learning | Cardiovascular Diseases |
| cs.CV: computer vision | Nervous System Diseases |
| cs.CR: cryptography and security | Infections (includes COVID-19, a non-AI shock in 2020–22) |
| cs.SE: software engineering | Mental Disorders |
| cs.HC: human–computer interaction | Nutritional and Metabolic Diseases |

The CS categories range from close to LLM research (cs.CL) to fields that write more like the social sciences (cs.HC). The biomedical areas are six large disease branches of the MeSH tree.

## 2. Sources

| Source | What we get | API | Rate limit (respected by the code) |
|---|---|---|---|
| **arXiv API** | Title, abstract, primary category, first-submission date (v1) and last-update date | `export.arxiv.org/api/query` | 1 request per 3 s |
| **arXiv HTML** | Full text of the *first version* (v1), rendered from LaTeX by arXiv | `export.arxiv.org/html/<id>v1` | 1 request per 3 s |
| **PubMed** (NCBI E-utilities) | Title, abstract, journal, publication date, MeSH terms, PMC ID | `esearch` + `efetch` | 10 requests/s with an API key, 3/s without |
| **PubMed Central** | Full text (JATS XML) of open-access articles | `efetch db=pmc` | as PubMed |

All requests go through one function, `http.cached_get`:
- Every response is saved under `data/raw/<source>/` (file name = hash of URL + parameters). **A re-run never downloads anything twice**, and the raw data behind every paper can be inspected.
- The API key is sent but is not part of the cache key, so the cache never contains credentials.
- Temporary errors (429 "too many requests", 500, 502, 503) are retried with increasing waits (at least 30 s after a 429). NCBI also answers some valid requests with a temporary 400 under load (it stopped the first collection run), so 400 is retried for NCBI too. Errors are never cached, and an error that persists stops the run instead of skipping the paper: a skipped paper would be replaced by a different one on the next run, and the sample would no longer be reproducible.

## 3. Sampling

The goal is a random sample that is **spread over the whole year**. Simply taking the first *n* search results would cluster papers in January, because both APIs sort by date.

For each cell (subdomain × year), with a random generator seeded by `seed-subdomain-year`:

**arXiv** (`arxiv.sample`)
1. List all weekdays of the year up to the config's `until` date (few papers are submitted at weekends), and shuffle them.
2. For the first day, fetch the papers first submitted that day in the category (at most 100 per request; on the busiest cs.LG and cs.CV days only the first 100 returned are candidates).
3. Keep only papers whose **primary** category is this one (cross-listed papers belong to another category), and that pass every filter in §4.
4. Pick one of them at random. If full text is required and this paper has no usable v1 HTML, try up to 3 other papers of the same day; otherwise move on to the next day.
5. Repeat with the next day until the cell has 17 papers (at most 60 days are tried; if that is not enough the run stops with an error rather than returning a smaller cell).

**PubMed** (`pubmed.sample`)
1. List all days of the year and shuffle them.
2. Search PubMed for articles published that day with the query below, restricted to the **PMC open-access subset** (the only articles whose full text may be downloaded and analysed).
3. Draw 5 random PMIDs of that day, download their records, keep those that pass every filter, and pick one at random.
4. Repeat until the cell has 17 papers (at most 60 days).

PubMed query (`pubmed.build_query`):

```
"<MeSH term>"[MeSH Terms] AND hasabstract[text] AND english[lang]
AND journal article[pt] AND pubmed pmc open access[filter]
NOT (review[pt] OR editorial[pt] OR comment[pt] OR letter[pt] OR news[pt]
     OR published erratum[pt] OR retracted publication[pt]
     OR retraction of publication[pt] OR case reports[pt])
```

**No paper is picked twice.** A brain-tumour article is indexed under both *Neoplasms* and *Nervous System Diseases*; a paper picked in one cell is excluded from all later cells.

## 4. Filters

A paper enters the corpus only if it passes all of these:

| Filter | Rule | Why |
|---|---|---|
| Research papers only | PubMed: publication type is *journal article* and not review, editorial, comment, letter, news, erratum, retraction or case report. arXiv: title does not mark a survey, review, tutorial, primer, overview or position paper (`clean.is_review_title`) | Reviews and opinion pieces are written differently and use more AI text (Elazar & Antoniak 2026). arXiv stopped accepting CS reviews in Oct 2025, so keeping them would make early years look different for a reason unrelated to AI |
| Abstract length | 100–400 words (after cleaning) | Removes stubs, conference one-liners and extended abstracts |
| Has an abstract, English | PubMed query; for arXiv the full-text check below | Metrics are English-only. An arXiv paper can have an English abstract online and a body in another language (one Spanish paper was found and replaced) |
| **arXiv version check** | Last revision ≤ 180 days after v1, **and** a paper first submitted before ChatGPT must not have been revised after 30.11.2022 | The arXiv API returns the abstract of the *latest* version. A 2020 paper revised in 2024 could carry an AI-edited abstract and would contaminate the human baseline |
| Full text available, in English | ≥ 1,000 words of cleaned body text (arXiv v1 HTML or PMC open access), of which ≥ 10% common English function words (`clean.is_english`; English papers have 17–35%) | Every paper is analysed both as abstract and as full text |
| Not already sampled | ID not in an earlier cell (or, for the benchmark set, not in the main corpus) | No duplicates; no overlap between the two sets |

**v1 abstracts.** The papers that pass the version check can still have been revised within 180 days (187 of 714). For these, `arxiv.use_v1_abstracts` replaces the API's latest abstract by the one printed in the v1 HTML, so abstract, full text and date all belong to the same version. It matters: 32 of the 182 revised papers compared had changed substantially (word-level similarity below 0.8). The swap happens after sampling and never changes which papers are picked. `abstract_version` records the result; 3 papers without an abstract in their v1 HTML keep the latest one.

## 5. Cleaning

Raw abstracts contain strings that are not the author's prose. Many appear from a given journal or year onward (e.g. a publisher adds a copyright line in 2023), so if left in they would look like a change in writing style over time. Kobak et al. (2025) removed such strings for the same reason.

`clean.clean_abstract` is applied to every abstract when it is collected. The **raw abstract is kept** in the column `abstract_raw`, so every change can be checked. Rules, in order:

1. **Whitespace** is normalised (line breaks from the API become single spaces).
2. **Publisher trailers** are cut from the first match to the end: `©`, `(c) 2021`, `Copyright 2021`, *all rights reserved*, *this article is protected by copyright*, *how to cite this article*, *published by Elsevier*, *John Wiley & Sons*, *communicated by*.
3. **Notes** are removed: a sentence of ≤ 25 words that contains a URL or a trial/review registry number (NCT, ISRCTN, ChiCTR, PROSPERO CRD, DRKS, ACTRN, UMIN), e.g. *"Code is available at https://…"* or *"Trial registration: NCT01234567."* In a longer sentence only the URL itself is removed.
4. **LaTeX** (arXiv): inline math `$…$` becomes the placeholder `0` (the parser still sees a noun-like token; the word metrics ignore digits). A formula that is only one symbol is written as that symbol instead: `1.57$\times$` → `1.57×`, `$\sim$30\%` → `~30%`, `$\geq$` → `≥`. Formatting commands such as `\emph{word}` keep their text; escaped characters are unescaped (`\%` → `%`, `\&` → `&`); other commands and braces are removed.
5. **Punctuation** left dangling by a removal is re-attached (*"available at ."* → *"available at."*), without touching decimals such as *P < .001*.

PubMed abstracts with section headings (BACKGROUND, METHODS, …) are stored without the headings, so every abstract is one paragraph, like arXiv abstracts. Whether the original was structured is kept in the column `structured`.

The rules are deliberately conservative: a string is removed only when its form is unambiguous. Each rule has a unit test (`tests/test_clean.py`). For the effect on the main corpus see §10.

## 6. Full text

Full texts are fetched while sampling (to check availability) and cached. `scripts/fetch_fulltext.py --corpus main` then reads them from the cache and stores them section by section.

| | arXiv | PubMed Central |
|---|---|---|
| Format | HTML generated from the LaTeX source (LaTeXML) | JATS XML |
| Version | **v1**, the version that matches the v1 date used for the before/after split | The published open-access article |
| Removed | Title, abstract, authors, bibliography, appendices, figures, tables, captions, display equations, algorithms, code listings, footnotes, citation markers | Reference list, figures, tables, captions, formulas, footnotes, supplementary material, boxes, labels |
| Dropped sections (both) | Acknowledgements, funding, author contributions, conflicts of interest, data/code availability, ethics, declarations, abbreviations, references, appendix | |
| Inline math | Placeholder `0` | Placeholder `0` |

Inside the kept sections, each paragraph is also cleaned:

- **URLs** are removed (tool and code links would otherwise add words like *https* and *github*).
- **LaTeX that failed to convert** (e.g. `\autoref…`, `\State`) is removed. An ordinary word glued to an unknown command is kept (`\pexNoun phrases` → `Noun phrases`).
- **Empty references** are removed. The figure number or citation year is a link in the source, and links are removed, which leaves *(Fig. )*, *(Table , )* or *(Smith et al., )*. Brackets with real content, such as *(Fig. 2)* or *(Carlsbad, CA)*, stay.
- **Publisher notices** printed in the body (short paragraphs with *© 2020 IEEE*, *Personal use of this material is permitted*, *This work has been accepted to …*) are dropped.

Boilerplate sections are recognised by their **exact heading** (*Ethics statement*, *Disclosures*, *CRediT authorship contribution statement*, *Publisher's note* …). A heading that only mentions such a word is kept. For example, a psychology paper's section *How can celebrity disclosure reduce stigma?* is prose, as is *Ethical implications* in an HCI paper. An earlier, looser rule (any heading containing *disclosure*) removed most of that paper and pushed it below the 1,000-word minimum; the tests in `tests/test_fulltext.py` now cover both kinds of heading.

Each kept section gets a **type** from its heading (intro, related work, methods, results, discussion, conclusion, other), so sections can be compared across papers. Methods sections in particular differ a lot between CS and biomedicine.

## 7. Held-out benchmark set

The AI experiment (RQ2) calibrates the metrics, so it must not use papers that the longitudinal analysis (RQ1) reports on. `configs/benchmark.yaml` therefore:
- samples **2020–2022 only** (human-written for certain; papers from December 2022 are removed later because they are after ChatGPT's release),
- uses the same 12 subdomains and filters, with **3 papers per subdomain and year** (≈ 108 abstracts),
- uses a different seed (2028),
- **excludes every paper in `configs/manifests/main_ids.csv`**, so the two sets cannot overlap,
- does not require full text (the AI experiment uses abstracts only).

## 8. Reproducibility

- **Frozen sample:** the list of paper IDs is written to `configs/manifests/<corpus>_ids.csv` and committed. The corpus is defined by this list, not by re-querying the APIs (search results can change over time, e.g. when PubMed adds articles).
- **Same seed, same sample:** each cell has its own random generator (`seed-subdomain-year`), so changing one cell does not change the others.
- **Fixed end date:** `until: 2026-12-11` in `configs/main.yaml`. The days of a year are shuffled, so without it a rebuild on a later day would pick different 2026 papers.
- **Cache:** with `data/raw/` present, a re-run gives identical output. It only asks arXiv again for papers that have no HTML version, because errors are not cached.
- **Paper texts are not redistributed.** `data/` is never committed; the manifests contain only IDs, categories and years.

## 9. Outputs

| File | Committed? | Content |
|---|---|---|
| `data/raw/arxiv/`, `data/raw/pubmed/`, `data/raw/fulltext_arxiv/`, `data/raw/fulltext_pmc/` | no | Every raw API response |
| `data/processed/main_corpus.parquet` | no | One row per paper: `id, source, domain, category, year, v1_date, last_date, title, abstract` plus `abstract_raw`, `structured`, and source-specific fields (PubMed: `pmcid, journal, mesh`) |
| `data/processed/main_fulltext.parquet` | no | One row per section: `id, section_idx, section_title, section_type, n_words, text` |
| `configs/manifests/main_ids.csv` | **yes** | `id, source, domain, category, year` |
| `configs/manifests/main_fulltext.csv` | **yes** | Per paper: number of sections, words, status (`ok` / `missing`) |
| `configs/manifests/benchmark_ids.csv` | **yes** | IDs of the held-out set |

## 10. Result

Collected on 11.12.2026, corrected on 20.12.2026 (v1 abstracts, language check; 16 of the 17 cs.CV papers of 2022 changed because replacing one paper shifts the random draws of its cell, all other cells are the same). The run made about 7,000 API requests, all cached under `data/raw/` (arXiv listings 988, PubMed searches and records 1,656, arXiv HTML 749, PMC XML 3,588; more pages than papers, because candidates without usable full text were also downloaded and checked). Rebuilding from the cache gives the same IDs.

**Size and balance**

| | Main corpus | Held-out benchmark set |
|---|---|---|
| Papers | **1,428** (714 CS, 714 biomed) | **108** (54 CS, 54 biomed) |
| Per cell | exactly 17 in each of the 84 cells (12 subdomains × 7 years) | 3 in each of the 36 cells (12 subdomains × 3 years) |
| Before / after ChatGPT (by first public date) | 600 / 828 | 105 / 3 (the 3 from December 2022 are dropped before the experiment) |
| With full text | **1,428 / 1,428** | not required |
| Overlap between the two sets | 0 | |
| Duplicate papers | 0 | 0 |

**Abstracts**

| | CS | Biomed |
|---|---|---|
| Words per abstract (median, range) | 175 (88–346; the 100-word minimum applies to the latest version) | 245 (100–399) |
| Structured originals (BACKGROUND / METHODS / …) | – | 51% |
| Distinct journals | – | 359 |
| arXiv papers revised after v1 (all within 180 days; v1 abstract used for 184) | 187 (26%) | – |

**Cleaning effect.** 198 of 1,428 abstracts (14%) changed: 147 CS, 51 biomed. 952 words were removed in total, a median of 3 words per changed abstract. Reasons, by what the raw abstract contained (one abstract can have several):

| Reason | Abstracts |
|---|---|
| LaTeX (math, commands, escapes) | 97 |
| URL note (code/data/project page) | 76 |
| Trial or review registration note | 37 |
| Copyright trailer | 1 |
| None of these: only a space before punctuation removed | 13 |

**Full texts**

| | CS | Biomed |
|---|---|---|
| Words per paper (median, range) | 4,177 (1,032–20,991) | 3,751 (1,139–18,620) |
| Sections per paper (median) | 6 | 5 |

Share of all full-text words by section type: methods 25%, results 25%, introduction 15%, discussion 15%, related work 4%, conclusion 3%, other 14% (headings such as *Case studies* or *Threats to validity*, and text before the first heading). 1,373 of 1,428 papers (96%) have a section recognised as the introduction.

**Remaining leftovers** (scan of all full texts after cleaning): LaTeX commands 0 papers; URLs 1; empty figure references 2; empty citations 14; © signs 3 (mostly product names such as *EpiTrack©*). Before the extra cleaning in §6, these were found in 35, 257, 292, 27 and 7 papers.

**Dates.** The sampling year is the arXiv v1 date or the PubMed publication date. For 6 PubMed papers the online-first date (stored as `v1_date`) lies in the previous year, by up to 324 days. Every before/after-ChatGPT comparison uses `v1_date`, not the sampling year. That is why 13 papers sampled for 2022 count as "after" (posted in December 2022), and one paper sampled for 2023 counts as "before".

## 11. Known limitations

- **Open-access bias (biomed).** Only PMC open-access articles can be analysed in full, and open-access journals may differ from paywalled ones (field, country, publisher). The bias is the same in every year, so it affects levels more than trends.
- **arXiv HTML bias (CS).** arXiv renders HTML only when the LaTeX converts cleanly; papers without HTML are replaced by another paper of the same day. Papers written in Word or with unusual LaTeX packages are under-represented.
- **Review detection on arXiv is by title only.** A survey whose title does not say so can slip through.
- **Last year is not complete.** 2026 papers were sampled up to 10.12.2026, so December 2026 is missing; seasonal effects are small, but the 2026 cell is not a full year.
- **Publication date vs. writing date.** A PubMed article published in early 2023 was mostly written in 2022. The before/after comparison therefore treats 2023 as a transition year.
- **Cleaning is heuristic.** It removes unambiguous boilerplate only; rare boilerplate forms remain.

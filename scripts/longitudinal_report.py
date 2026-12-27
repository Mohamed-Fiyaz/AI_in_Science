"""RQ1 report: how papers changed over the years, in real units first, then as effect sizes.

    .venv/bin/python scripts/longitudinal_report.py --corpus main

Reads the output of scripts/compute_metrics.py. Writes:
  reports/<corpus>_longitudinal.md                   tables: yearly values, effects, tests
  reports/figures/<corpus>_yearly_<level>.png        yearly mean per metric with 95 % CI
  reports/figures/<corpus>_convergence.png           semantic dispersion and typicality
  reports/figures/<corpus>_ai_direction.png          abstracts along the AI-editing direction

The AI direction needs the benchmark embeddings from scripts/benchmark_report.py; without
them that section is left out.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aiscience.analysis.calibration import grouped_folds  # noqa: E402
from aiscience.analysis.convergence import dispersion_shift, edit_direction, project  # noqa: E402
from aiscience.analysis.figures import DOMAIN_COLORS, INK, INK_2, clean_axes  # noqa: E402
from aiscience.analysis.markdown import num, p_text, rows, signed, size  # noqa: E402
from aiscience.analysis.stats import (  # noqa: E402
    bootstrap_ci,
    cliffs_delta,
    cliffs_delta_ci,
    holm,
    mann_whitney_p,
)
from aiscience.metrics import KEY_METRICS, semantic  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

#: Everything else is exploratory and corrected as its own family of tests.
OTHER_METRICS = {
    "is_are_rate": "is / are per 1,000 words",
    "mtld": "Lexical diversity (MTLD)",
    "sent_len_std": "Sentence length spread (std)",
    "dep_depth_mean": "Syntactic depth",
    "nominalisation_rate": "Nominalisations (share of nouns)",
    "participle_clause_rate": "Participial clauses per 1,000 words",
    "phrasal_coord_rate": "Phrasal coordination per 1,000 words",
    "agentless_passive_rate": "Agentless passive (share of sentences)",
    "downtoner_rate": "Downtoners per 1,000 words",
    "hedge_rate": "Hedges per 1,000 words",
    "booster_rate": "Boosters per 1,000 words",
    "pos_adj": "Adjectives (share of words)",
    "pos_adv": "Adverbs (share of words)",
    "knn_similarity": "Similarity to 5 nearest papers",
    "coherence": "Local coherence",
    "spread": "Semantic spread",
    # Only present once scripts/benchmark_report.py has derived the list.
    "derived_marker_rate": "Benchmark-derived AI words per 1,000 words",
}
DOMAINS = {"cs": "CS", "biomed": "Biomed"}
LEVELS = {"abstract": "abstracts", "fulltext": "full papers"}
COLORS = DOMAIN_COLORS
#: Marker-word lists compared in their own figure (fixed list vs. benchmark-derived).
MARKER_LISTS = {
    "marker_rate": "Fixed list",
    "derived_marker_rate": "Benchmark-derived list",
}
CHATGPT_X = 2022.5  # between the yearly points 2022 and 2023


def compare(table: pd.DataFrame, metrics: dict, before, after) -> pd.DataFrame:
    """One test per level, domain and metric; Holm-corrected over the whole table."""
    out = []
    for level in LEVELS:
        for dom in DOMAINS:
            sub = table[(table.level == level) & (table.domain == dom)]
            b, a = sub[before(sub)], sub[after(sub)]
            for metric in metrics:
                if sub[metric].isna().all():
                    continue
                lo, hi = cliffs_delta_ci(a[metric], b[metric])
                out.append(
                    {"level": level, "domain": dom, "metric": metric,
                     "before": b[metric].mean(), "after": a[metric].mean(),
                     "delta": cliffs_delta(a[metric], b[metric]), "lo": lo, "hi": hi,
                     "p": mann_whitney_p(a[metric], b[metric]),
                     "n_before": len(b), "n_after": len(a)}
                )  # fmt: skip
    res = pd.DataFrame(out)
    res["p_holm"] = holm(res["p"])
    return res


def effect_rows(res: pd.DataFrame, labels: dict) -> list[list]:
    return [
        [labels[r.metric], DOMAINS[r.domain], f"{num(r.before)} → {num(r.after)}",
         f"{signed(r.delta)} [{signed(r.lo)}, {signed(r.hi)}]", size(r.delta), p_text(r.p_holm),
         "**yes**" if r.p_holm < 0.05 else "no"]
        for r in res.itertuples()
    ]  # fmt: skip


def style_axes(ax, years) -> None:
    clean_axes(ax)
    ax.set_xticks(years)
    ax.axvline(CHATGPT_X, color=INK_2, linewidth=1, linestyle="--", zorder=1)


def finish(fig, title: str, out: Path) -> None:
    handles = [plt.Line2D([], [], color=COLORS[d], linewidth=2, marker="o", label=DOMAINS[d])
               for d in DOMAINS]  # fmt: skip
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_yearly(ax, sub: pd.DataFrame, metric: str, label: str) -> None:
    """One panel: yearly mean per domain with a 95 % bootstrap CI band."""
    years = sorted(sub.year.unique())
    for dom, color in COLORS.items():
        groups = [sub[(sub.domain == dom) & (sub.year == y)][metric] for y in years]
        lo, hi = zip(*(bootstrap_ci(g) for g in groups), strict=True)
        ax.fill_between(years, lo, hi, color=color, alpha=0.18, linewidth=0)
        ax.plot(years, [g.mean() for g in groups], color=color, linewidth=2, marker="o",
                markersize=5)  # fmt: skip
    ax.set_title(label, fontsize=10, color=INK, loc="left")
    style_axes(ax, years)


def label_chatgpt(ax) -> None:
    ax.annotate("ChatGPT", xy=(CHATGPT_X, 1), xycoords=("data", "axes fraction"),
                xytext=(-3, -2), textcoords="offset points", fontsize=8, color=INK_2,
                va="top", ha="right")  # fmt: skip


def fig_yearly(table: pd.DataFrame, level: str, out: Path) -> None:
    """Yearly mean of each key metric in its own unit, with a 95 % bootstrap CI band."""
    sub = table[table.level == level]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    for ax, (metric, label) in zip(axes.flat, KEY_METRICS.items(), strict=True):
        plot_yearly(ax, sub, metric, label)
    label_chatgpt(axes.flat[0])
    n = sub.groupby(["domain", "year"]).size().min()
    finish(fig, f"{LEVELS[level].capitalize()}: yearly mean, band = 95% CI "
                f"(n = {n} papers per domain and year)", out)  # fmt: skip


def fig_markers(table: pd.DataFrame, out: Path) -> None:
    """Fixed vs. benchmark-derived marker words per year, for abstracts and full papers.

    Each panel has its own y-scale: the two lists differ in size, so compare the shapes
    of the curves (rise after ChatGPT, the 2026 values), not their heights.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
    for row, (level, level_label) in zip(axes, LEVELS.items(), strict=True):
        sub = table[table.level == level]
        for ax, (metric, label) in zip(row, MARKER_LISTS.items(), strict=True):
            plot_yearly(ax, sub, metric, f"{level_label.capitalize()} · {label.lower()}")
            ax.set_ylim(bottom=0)
        row[0].set_ylabel("per 1,000 words", color=INK_2, fontsize=9)
    label_chatgpt(axes[0, 0])
    n = table[table.level == "fulltext"].groupby(["domain", "year"]).size().min()
    finish(fig, f"Marker words per 1,000 words (band = 95% CI, n ≥ {n} papers "
                "per domain and year)", out)  # fmt: skip


def marker_section(table: pd.DataFrame, name: str) -> list[str]:
    """Yearly table and figure: fixed vs. benchmark-derived marker words."""
    years = sorted(table.year.unique())
    means = table.groupby(["level", "domain", "year"])[list(MARKER_LISTS)].mean()
    md = ["## 2b. Marker words: fixed list vs. benchmark-derived list", "",
          "The fixed list holds 36 stems known from the literature on ChatGPT vocabulary. The "
          "derived list was learned on the held-out benchmark (words that the AI versions use "
          "far more often than their originals; `reports/benchmark.md` §5) and is never fitted "
          "to these papers. Per 1,000 words.", ""]  # fmt: skip
    md += rows(["List", "Text", "Domain", *years],
               [[label, LEVELS[lv], DOMAINS[d],
                 *(num(means.loc[(lv, d, y), m]) for y in years)]
                for m, label in MARKER_LISTS.items()
                for lv in LEVELS for d in DOMAINS])  # fmt: skip
    return md + [f"![Marker words](figures/{name}_markers.png)", ""]


def convergence(table: pd.DataFrame, vectors: dict) -> pd.DataFrame:
    """Dispersion and Vendi score within each subdomain and year (equal n per cell)."""
    out = []
    for level in LEVELS:
        sub = table[table.level == level].reset_index(drop=True)
        for (dom, cat, year), idx in sub.groupby(["domain", "category", "year"]).indices.items():
            emb = vectors[level][idx]
            out.append({"level": level, "domain": dom, "category": cat, "year": year,
                        "dispersion": semantic.dispersion(emb),
                        "vendi": semantic.vendi_score(emb) / len(emb)})  # fmt: skip
    return pd.DataFrame(out)


def fig_convergence(conv: pd.DataFrame, out: Path) -> None:
    """Mean dispersion over the six subdomains (thick) and each subdomain (thin)."""
    years = sorted(conv.year.unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (level, label) in zip(axes, LEVELS.items(), strict=True):
        for dom, color in COLORS.items():
            wide = conv[(conv.level == level) & (conv.domain == dom)].pivot(
                index="year", columns="category", values="dispersion"
            )
            ax.plot(years, wide, color=color, linewidth=0.8, alpha=0.3)
            ax.plot(years, wide.mean(axis=1), color=color, linewidth=2.2, marker="o", markersize=5)
        ax.set_title(label.capitalize(), fontsize=10, color=INK, loc="left")
        style_axes(ax, years)
    axes[0].set_ylabel("Mean cosine distance between papers", color=INK_2, fontsize=9)
    finish(fig, "Semantic dispersion within a subdomain (lower = papers more alike; "
                "thin = one subdomain, n = 17 per year)", out)  # fmt: skip


#: Permutations for the dispersion test; benchmark conditions that define the AI direction
#: (the same as the calibration's AI class).
N_PERM = 2000
AI_CONDITIONS = ("rewrite", "generate")
#: Embedding arrays used by the semantic tests: key in <corpus>_embeddings.npz -> (text level,
#: model). Abstracts are embedded with both models; a semantic result counts only if both
#: agree (docs/metrics.md §3). Full papers: MiniLM only.
EMBEDDINGS = {
    "abstract": ("abstract", "MiniLM"),
    "abstract_large": ("abstract", "Qwen3-Embedding"),
    "fulltext": ("fulltext", "MiniLM"),
}
ABSTRACT_MODELS = {k: v[1] for k, v in EMBEDDINGS.items() if v[0] == "abstract"}


def dispersion_tests(table: pd.DataFrame, vectors: dict) -> pd.DataFrame:
    """Within-subdomain dispersion before vs. after ChatGPT, and the 2020 vs. 2022 placebo."""
    out = []
    for key, (level, model) in EMBEDDINGS.items():
        if key not in vectors:
            continue
        sub = table[table.level == level].reset_index(drop=True)
        for dom in DOMAINS:
            for test, keep, post in [
                ("main", sub.domain == dom, sub.post_chatgpt),
                ("placebo", (sub.domain == dom) & sub.year.isin([2020, 2022]) & ~sub.post_chatgpt,
                 sub.year == 2022),
            ]:  # fmt: skip
                m = keep.to_numpy()
                change, p = dispersion_shift(vectors[key][m], sub.category[m], sub.year[m],
                                             post[m].to_numpy(), n_perm=N_PERM)  # fmt: skip
                out.append({"key": key, "level": level, "model": model, "domain": dom,
                            "test": test, "change": change, "p": p})  # fmt: skip
    res = pd.DataFrame(out)
    res["p_holm"] = res.groupby("test")["p"].transform(lambda p: holm(p.to_numpy()))
    return res


def ai_direction(root: Path, key: str) -> dict | None:
    """The AI-editing direction from the benchmark, with an out-of-fold check.

    Direction = mean of (AI version − its own original) over rewrite and generate, so the
    content of the abstracts cancels out. Validation: 5-fold cross-validation grouped by
    original; the direction is learned on four folds and the held-out texts are projected.
    """
    path = root / "data" / "processed" / "benchmark_embeddings.npz"
    if not path.exists() or key not in np.load(path):
        return None
    bm = pd.read_parquet(root / "data" / "processed" / "benchmark_metrics.parquet")
    emb = np.load(path)[key]
    if len(bm) != len(emb):
        raise SystemExit("benchmark_embeddings.npz is out of date: rerun benchmark_report.py")
    row_of = {i: k for k, i in enumerate(bm.id) if i == bm.orig_id.iloc[k]}

    def fit(mask: np.ndarray):
        ai = bm[mask & bm.condition.isin(AI_CONDITIONS).to_numpy()]
        originals = [row_of[i] for i in ai.orig_id]
        origin = emb[[row_of[i] for i in bm[mask].orig_id.unique()]].mean(axis=0)
        return edit_direction(emb[originals], emb[ai.index]), origin

    folds = grouped_folds(bm.orig_id.to_numpy(), 5, 2026)
    oof = np.empty(len(bm))
    for k in np.unique(folds):
        direction, origin = fit(folds != k)
        oof[folds == k] = project(emb[folds == k], direction, origin)
    direction, origin = fit(np.ones(len(bm), bool))
    oof = pd.Series(oof)
    base = oof[(bm.condition == "original").to_numpy()]
    conds = ["proofread", "rewrite", "rewrite_avoid", "generate"]
    cond_scores = {c: oof[(bm.condition == c).to_numpy()] for c in conds}
    return {"direction": direction, "origin": origin,
            "shift": {c: v.mean() - base.mean() for c, v in cond_scores.items()},
            "auc": {c: cliffs_delta(v, base) / 2 + 0.5 for c, v in cond_scores.items()}}


def fig_ai_direction(rel: dict, cis: dict, shifts: dict, out: Path) -> None:
    """Abstracts along the AI direction, one panel per embedding model (own units)."""
    fig, axes = plt.subplots(1, len(rel), figsize=(6 * len(rel), 4.4))
    for ax, key in zip(np.atleast_1d(axes), rel, strict=True):
        years = sorted(rel[key]["cs"].index)
        for cond, ls in (("rewrite", ":"), ("generate", "--")):
            ax.axhline(shifts[key][cond], color=INK_2, linewidth=1, linestyle=ls, zorder=1)
            ax.annotate(f"one AI {cond} (benchmark)", xy=(years[0], shifts[key][cond]),
                        xytext=(0, 3), textcoords="offset points", fontsize=8,
                        color=INK_2)  # fmt: skip
        ax.axhline(0, color=INK_2, linewidth=0.8, zorder=1)
        for dom, color in COLORS.items():
            lo, hi = cis[key][dom]
            ax.fill_between(years, lo, hi, color=color, alpha=0.18, linewidth=0)
            ax.plot(years, rel[key][dom].to_numpy(), color=color, linewidth=2, marker="o",
                    markersize=5)  # fmt: skip
        ax.set_title(ABSTRACT_MODELS[key], fontsize=10, color=INK, loc="left")
        style_axes(ax, years)
    label_chatgpt(np.atleast_1d(axes)[0])
    np.atleast_1d(axes)[0].set_ylabel("Shift along the AI direction\nvs. 2020–22 mean",
                                      color=INK_2, fontsize=9)  # fmt: skip
    finish(fig, "Abstracts along the AI-editing direction (n = 102 per domain and year)", out)


def semantic_section(table, vectors, disp, name: str, figs: Path) -> list[str]:
    """Markdown: the dispersion test, and abstracts along the AI direction (section 4b)."""
    d_ = disp.set_index(["test", "key", "domain"])
    md = ["**Test.** Mean dispersion of the cells after ChatGPT minus before, in cosine "
          "distance. The p-value comes from shuffling the years of papers *within* their "
          f"subdomain ({N_PERM} permutations), so a changing topic mix cannot cause the "
          f"effect; Holm over the {(disp.test == 'main').sum()} tests. Placebo: 2022 vs. 2020, "
          "both before ChatGPT. Abstracts are embedded with two models (docs/metrics.md §3); "
          "the table and figure above use MiniLM.", ""]  # fmt: skip
    keys = list(dict.fromkeys(disp.key))
    md += rows(["Text", "Embedding", "Domain", "Change after ChatGPT", "Holm p",
                "Placebo change", "Holm p"],
               [[LEVELS[EMBEDDINGS[k][0]], EMBEDDINGS[k][1], DOMAINS[d],
                 signed(d_.loc[("main", k, d), "change"], 3),
                 p_text(d_.loc[("main", k, d), "p_holm"]),
                 signed(d_.loc[("placebo", k, d), "change"], 3),
                 p_text(d_.loc[("placebo", k, d), "p_holm"])]
                for k in keys for d in DOMAINS])  # fmt: skip

    def verdict(k: str, d: str) -> int:  # +1 / −1 significant change, 0 none
        r = d_.loc[("main", k, d)]
        return int(np.sign(r.change)) if r.p_holm < 0.05 else 0

    if all(k in keys for k in ABSTRACT_MODELS):
        a, b = ABSTRACT_MODELS
        agree = [d for d in DOMAINS if verdict(a, d) == verdict(b, d)]
        differ = [DOMAINS[d] for d in DOMAINS if d not in agree]
        md += ["**Do the two embedding models agree (abstracts)?** "
               + (f"No, for {' and '.join(differ)}: the models give different answers, so "
                  "there is no robust evidence that these abstracts became more alike."
                  if differ else "Yes, for both domains.")
               + " Dispersion also reacts to how an embedding model weighs topic against "
               "wording, which is why the rule asks for two models.", ""]  # fmt: skip

    results = {k: ai_direction(ROOT, k) for k in ABSTRACT_MODELS if k in vectors}
    results = {k: v for k, v in results.items() if v is not None}
    if not results:
        return md
    ab = table[table.level == "abstract"].reset_index(drop=True)
    years = sorted(ab.year.unique())
    rel, cis, tests = {}, {}, []
    for k, r in results.items():
        proj = pd.Series(project(vectors[k], r["direction"], r["origin"]))
        rel[k], cis[k] = {}, {}
        for d in DOMAINS:
            g = proj[(ab.domain == d).to_numpy()]
            meta = ab[ab.domain == d]
            base = g[~meta.post_chatgpt.to_numpy()].mean()
            per_year = [g[(meta.year == y).to_numpy()] - base for y in years]
            rel[k][d] = pd.Series([v.mean() for v in per_year], index=years)
            cis[k][d] = tuple(zip(*(bootstrap_ci(v.to_numpy()) for v in per_year), strict=True))
            pre, post = g[~meta.post_chatgpt.to_numpy()], g[meta.post_chatgpt.to_numpy()]
            p20, p22 = g[(meta.year == 2020).to_numpy()], g[(meta.year == 2022).to_numpy()]
            tests.append({"key": k, "domain": d, "delta": cliffs_delta(post, pre),
                          "p": mann_whitney_p(post, pre), "placebo": cliffs_delta(p22, p20),
                          "p_placebo": mann_whitney_p(p22, p20)})  # fmt: skip
    tests = pd.DataFrame(tests)
    for col in ("p", "p_placebo"):
        tests[col] = holm(tests[col].to_numpy())
    tests = tests.set_index(["key", "domain"])
    fig_ai_direction(rel, cis, {k: r["shift"] for k, r in results.items()},
                     figs / f"{name}_ai_direction.png")  # fmt: skip

    order = ["proofread", "rewrite", "rewrite_avoid", "generate"]
    md += ["## 4b. Do abstracts move in the direction of AI editing?", "",
           "On the benchmark, every AI version is compared with its own original: the mean "
           "difference of their embeddings (rewrite and generate, all four models) is the "
           "*AI direction*. Because each pair has the same content, the topic cancels out and "
           "what is left is how AI editing changes an abstract. Every abstract of the corpus is "
           "then placed on this axis. The direction is learned on the benchmark only "
           "(abstracts only, because the benchmark has abstracts only), once per embedding "
           "model; the two models have their own units.", "",
           "**Check on the benchmark** (out-of-fold: 5-fold cross-validation, the versions of "
           "one abstract in the same fold). *Shift*: how far the AI versions lie along the axis "
           "beyond the originals. *AUC*: how often an AI version lies further along than an "
           "original (0.5 = chance).", ""]  # fmt: skip
    md += rows(["Condition", *(f"{ABSTRACT_MODELS[k]}: {c}" for k in results
                               for c in ("shift", "AUC"))],
               [[c, *(v for k in results for v in (signed(results[k]["shift"][c], 3),
                                                   f"{results[k]['auc'][c]:.2f}"))]
                for c in order])  # fmt: skip
    md += ["Proofread does not move along the axis. Single abstracts overlap a lot, so the axis "
           "is used for group means, not to classify one abstract.", "",
           "**The corpus.** Change of the yearly mean along the axis since 2020–2022, in the "
           "units of the shifts above. δ and p: abstracts after vs. before ChatGPT "
           "(Mann–Whitney, Holm over all rows); placebo: 2022 vs. 2020.", ""]  # fmt: skip
    md += rows(["Embedding", "Domain", *years, "δ after vs. before", "Holm p", "Placebo δ",
                "Holm p"],
               [[ABSTRACT_MODELS[k], DOMAINS[d], *(signed(rel[k][d][y], 3) for y in years),
                 signed(tests.delta[(k, d)]), p_text(tests.p[(k, d)]),
                 signed(tests.placebo[(k, d)]), p_text(tests.p_placebo[(k, d)])]
                for k in results for d in DOMAINS])  # fmt: skip

    rises = [ABSTRACT_MODELS[k] for k in results
             if all(tests.delta[(k, d)] > 0 and tests.p[(k, d)] < 0.05 for d in DOMAINS)]
    over = [DOMAINS[d] for d in DOMAINS
            if any(rel[k][d].max() > results[k]["shift"]["rewrite"] for k in results)]
    pre_trend = [f"{ABSTRACT_MODELS[k]}, {DOMAINS[d]}: δ {signed(tests.placebo[(k, d)])}"
                 for k in results for d in DOMAINS if abs(tests.placebo[(k, d)]) >= 0.1]
    last, prev = years[-1], years[-2]
    split = [DOMAINS[d] for d in DOMAINS
             if len({rel[k][d][last] < rel[k][d][prev] for k in results}) > 1]
    notes = []
    if len(rises) == len(results):
        notes.append("Both embedding models show the move after ChatGPT in both domains, so "
                     "this result is robust.")
    if pre_trend:
        notes.append(f"Not every placebo is zero ({'; '.join(pre_trend)}; not significant), so "
                     "a small part of the move may have begun before ChatGPT.")
    if over:
        notes.append(f"In {' and '.join(over)} the move exceeds what one AI rewrite of *every* "
                     "abstract would cause, while the calibration finds only part of the "
                     "abstracts AI-edited, so other change of the period contributes too (e.g. "
                     "new topics within a subdomain that point the same way).")
    if split:
        notes.append(f"From {prev} to {last} the models differ ({' and '.join(split)}): one "
                     f"keeps rising, the other falls back, so the {last} value is not robust.")
    md += [f"![AI direction](figures/{name}_ai_direction.png)", "",
           "**How to read.** A rise after ChatGPT with a flat placebo means the abstracts "
           "change in the way AI editing changes a text. The size of the move is *not* an "
           "estimate of AI use. " + " ".join(notes) + " The share of AI-edited abstracts comes "
           "from the calibration (`reports/calibration.md`).", ""]  # fmt: skip
    return md


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default="main")
    name = parser.parse_args().corpus
    table = pd.read_parquet(ROOT / "data" / "processed" / f"{name}_metrics.parquet")
    vectors = dict(np.load(ROOT / "data" / "processed" / f"{name}_embeddings.npz"))
    figs = ROOT / "reports" / "figures"
    for level in LEVELS:
        fig_yearly(table, level, figs / f"{name}_yearly_{level}.png")
    has_derived = "derived_marker_rate" in table
    if has_derived:
        fig_markers(table, figs / f"{name}_markers.png")
    conv = convergence(table, vectors)
    fig_convergence(conv, figs / f"{name}_convergence.png")
    disp = dispersion_tests(table, vectors)

    def before(t):
        return ~t.post_chatgpt

    key = compare(table, KEY_METRICS, before, lambda t: t.post_chatgpt)
    other_metrics = {k: v for k, v in OTHER_METRICS.items() if k in table}
    other = compare(table, other_metrics, before, lambda t: t.post_chatgpt)
    # Placebo: did the metric already move before ChatGPT existed?
    placebo = compare(table, KEY_METRICS, lambda t: t.year == 2020,
                      lambda t: (t.year == 2022) & ~t.post_chatgpt)  # fmt: skip
    late = compare(table, KEY_METRICS, before, lambda t: t.year >= 2024)

    n = key.groupby("domain")[["n_before", "n_after"]].first()
    md = [
        f"# RQ1: how papers changed, 2020–2026 ({name} corpus)",
        "",
        "Generated by `scripts/longitudinal_report.py`. Before / after = first public version "
        "before / after the release of ChatGPT (30.11.2022). "
        + "; ".join(f"{DOMAINS[d]}: {n.n_before[d]} papers before, {n.n_after[d]} after"
                    for d in DOMAINS) + ".",  # fmt: skip
        "",
        "**How to read the tables.** The *before → after* column shows the average paper in real "
        "units. **Cliff's δ** says how big the difference is: take a random later paper and "
        "a random earlier one; δ is how often the later one is higher minus how often it is lower "
        "(0 = no difference, ±1 = always). *Holm p* is the Mann–Whitney p-value after correcting "
        "for all tests of the table; below 0.05 counts as significant.",
        "",
        "## 1. Yearly means in real units",
        "",
    ]  # fmt: skip
    for level, label in LEVELS.items():
        means = table[table.level == level].groupby(["domain", "year"])[list(KEY_METRICS)].mean()
        years = sorted(table.year.unique())
        md += [f"### {label.capitalize()}", ""]
        md += rows(["Metric", "Domain", *years],
                   [[lab, DOMAINS[d], *(num(means.loc[(d, y), m]) for y in years)]
                    for m, lab in KEY_METRICS.items() for d in DOMAINS])  # fmt: skip
        md += [f"![{label}](figures/{name}_yearly_{level}.png)", ""]
    head = ["Metric", "Domain", "Before → after", "Cliff's δ [95% CI]", "Size", "Holm p",
            "Significant"]  # fmt: skip
    md += ["## 2. Before vs. after ChatGPT: the six key metrics", "",
           f"Fixed in the pilot, before this corpus was collected. {len(key)} tests in one "
           "Holm family.", ""]  # fmt: skip
    for level, label in LEVELS.items():
        md += [f"### {label.capitalize()}", ""]
        md += rows(head, effect_rows(key[key.level == level], KEY_METRICS))
    if has_derived:
        md += marker_section(table, name)
    md += ["## 3. Checks", "",
           "**Placebo.** The same test inside the pre-ChatGPT period (2020 vs. January–November "
           "2022). A metric that already moved here was changing for other reasons. It compares "
           "fewer papers than the main test, so small earlier trends can go unnoticed: look at "
           "the size of the placebo δ too, not only its p-value. "
           "**2024–2026 only** leaves out 2023, when many published papers were still written "
           "before ChatGPT.", ""]  # fmt: skip
    md += rows(
        ["Metric", "Domain", "Text", "Main δ", "Placebo δ (Holm p)", "δ 2024–2026 (Holm p)"],
        [[KEY_METRICS[k.metric], DOMAINS[k.domain], LEVELS[k.level], signed(k.delta),
          f"{signed(p.delta)} ({p_text(p.p_holm)})", f"{signed(x.delta)} ({p_text(x.p_holm)})"]
         for k, p, x in zip(key.itertuples(), placebo.itertuples(), late.itertuples(),
                            strict=True)],
    )  # fmt: skip
    md += ["## 4. Do papers become more alike?", "",
           "Mean cosine distance between papers of the same subdomain and year, averaged over "
           "the six subdomains (lower = more alike). In brackets: Vendi score / n, the share of "
           "effectively distinct papers.", ""]  # fmt: skip
    avg = conv.groupby(["level", "domain", "year"])[["dispersion", "vendi"]].mean()
    md += rows(["Text", "Domain", *sorted(conv.year.unique())],
               [[LEVELS[lv], DOMAINS[d], *(f"{r.dispersion:.3f} ({r.vendi:.2f})"
                                           for r in avg.loc[(lv, d)].itertuples())]
                for lv in LEVELS for d in DOMAINS])  # fmt: skip
    md += [f"![Convergence](figures/{name}_convergence.png)", ""]
    md += semantic_section(table, vectors, disp, name, figs)
    md += ["## 5. All other metrics (exploratory)", "",
           f"{len(other)} tests, Holm-corrected as their own family. Papers of one cell "
           "share neighbours, so the p-values of *similarity to 5 nearest papers* are somewhat "
           "too optimistic.", ""]  # fmt: skip
    for level, label in LEVELS.items():
        md += [f"### {label.capitalize()}", ""]
        md += rows(head, effect_rows(other[other.level == level], other_metrics))
    out = ROOT / "reports" / f"{name}_longitudinal.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print("->", out.relative_to(ROOT))


if __name__ == "__main__":
    main()

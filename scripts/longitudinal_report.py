"""RQ1 report: how papers changed over the years, in real units first, then as effect sizes.

    .venv/bin/python scripts/longitudinal_report.py --corpus main

Reads the output of scripts/compute_metrics.py. Writes:
  reports/<corpus>_longitudinal.md                   tables: yearly values, effects, tests
  reports/figures/<corpus>_yearly_<level>.png        yearly mean per metric with 95 % CI
  reports/figures/<corpus>_convergence.png           semantic dispersion and typicality
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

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
    md += [f"![Convergence](figures/{name}_convergence.png)", "",
           "## 5. All other metrics (exploratory)", "",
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

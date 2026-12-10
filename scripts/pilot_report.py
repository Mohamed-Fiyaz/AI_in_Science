"""Compute all metrics for the pilot and write figures + a markdown summary.

    .venv/bin/python scripts/pilot_report.py [--corpus pilot]

Reads data/processed/<corpus>_corpus.parquet (abstracts), and if present
data/processed/<corpus>_fulltext.parquet (sections, from fetch_fulltext.py) and
data/interim/intervention/<corpus>.jsonl (AI conditions, abstracts only).
Metrics are computed at three text levels: ``abstract``, ``fulltext`` (all
prose sections) and ``intro`` (introduction-type sections). Writes:
  data/processed/<corpus>_metrics.parquet   per-text metric table with a ``level`` column
  reports/figures/<corpus>_*.png            figures
  reports/<corpus>_summary.md               all summary tables (raw)
  reports/<corpus>_tables.md                curated results tables for presenting
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aiscience.analysis.stats import bootstrap_ci, cliffs_delta, cliffs_delta_ci  # noqa: E402
from aiscience.data.schema import CHATGPT_RELEASE  # noqa: E402
from aiscience.intervention.runner import CONDITIONS, load_outputs  # noqa: E402
from aiscience.metrics import semantic, text_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Key metrics shown in figures: one or two per dimension (docs/metrics.md).
KEY_METRICS = {
    "marker_rate": "Marker words / 1k tokens",
    "mattr": "Lexical diversity (MATTR)",
    "sent_len_mean": "Mean sentence length (words)",
    "flesch_kincaid_grade": "Flesch–Kincaid grade",
    "passive_rate": "Share of passive sentences",
    "noun_verb_ratio": "Noun / verb ratio",
}
DOMAIN_LABEL = {"cs": "CS (arXiv)", "biomed": "Biomed (PubMed)"}
LEVEL_LABEL = {"abstract": "abstracts", "fulltext": "full papers", "intro": "introductions"}

# Validated categorical slots 1-3 (dataviz reference palette, light mode).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"


def style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def strip(ax, groups: list[np.ndarray], positions: list[float], color: str, rng) -> None:
    """Individual points (jittered) plus a short mean bar per group."""
    for pos, vals in zip(positions, groups, strict=True):
        vals = vals[~np.isnan(vals)]
        jitter = rng.uniform(-0.06, 0.06, len(vals))
        ax.scatter(pos + jitter, vals, s=42, color=color, edgecolor="white", linewidth=1.5,
                   zorder=3)  # fmt: skip
        if len(vals):
            ax.hlines(vals.mean(), pos - 0.1, pos + 0.1, color=INK, linewidth=2, zorder=4)


def fig_longitudinal(orig: pd.DataFrame, out: Path, level: str = "abstract") -> None:
    """Trajectory per metric: yearly mean per domain (line) over individual abstracts (dots)."""
    rng = np.random.default_rng(0)
    years = sorted(orig["year"].unique())
    colors = {"cs": BLUE, "biomed": ORANGE}
    offsets = {"cs": -0.12, "biomed": 0.12}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    for ax, (metric, label) in zip(axes.flat, KEY_METRICS.items(), strict=True):
        ax.axvline(2022.9, color=INK_2, linewidth=1, linestyle="--", zorder=1)
        for dom, color in colors.items():
            sub = orig[orig.domain == dom]
            x = sub["year"].to_numpy(float) + offsets[dom] + rng.uniform(-0.05, 0.05, len(sub))
            ax.scatter(x, sub[metric], s=16, color=color, alpha=0.35, linewidth=0, zorder=2)
            means = sub.groupby("year")[metric].mean().reindex(years)
            ax.plot(np.array(years) + offsets[dom], means.to_numpy(), color=color, linewidth=2,
                    marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.5,
                    zorder=3)  # fmt: skip
        ax.set_xticks(years, [str(y) if y % 2 == 0 else "" for y in years])
        ax.set_title(label, fontsize=10, color=INK, loc="left")
        style_axes(ax)
    axes.flat[0].annotate("ChatGPT", xy=(2022.9, 1), xycoords=("data", "axes fraction"),
                          xytext=(3, -2), textcoords="offset points", fontsize=8, color=INK_2,
                          va="top")  # fmt: skip
    handles = [
        plt.Line2D([], [], color=c, linewidth=2, marker="o", markersize=6, label=DOMAIN_LABEL[d])
        for d, c in colors.items()
    ]
    unit = "single abstract" if level == "abstract" else "single paper"
    handles.append(plt.Line2D([], [], marker="o", linestyle="", color=INK_2, alpha=0.35,
                              markersize=4, label=unit))  # fmt: skip
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, fontsize=9)
    n = orig.groupby(["domain", "year"]).size().min()
    fig.suptitle(
        f"Pilot: {LEVEL_LABEL[level]} {years[0]}–{years[-1]}, yearly mean per domain "
        f"(n = {n} per domain and year)",
        x=0.01, ha="left", fontsize=12, color=INK,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_semantic(orig: pd.DataFrame, emb: np.ndarray, out: Path) -> None:
    centered = emb - emb.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    xy = centered @ vt[:2].T
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    markers = {"cs": "o", "biomed": "^"}
    post = orig["post_chatgpt"].to_numpy()
    for is_post, color, name in ((False, BLUE, "pre-ChatGPT"), (True, ORANGE, "post-ChatGPT")):
        for dom, mk in markers.items():
            m = (post == is_post) & (orig.domain == dom).to_numpy()
            ax.scatter(xy[m, 0], xy[m, 1], s=40, marker=mk, color=color, edgecolor="white",
                       linewidth=1.2, label=f"{name} · {DOMAIN_LABEL[dom]}")  # fmt: skip
    style_axes(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_xlabel("PC 1", color=INK_2, fontsize=9)
    ax.set_ylabel("PC 2", color=INK_2, fontsize=9)
    ax.set_title("Abstract embeddings (MiniLM), first two principal components",
                 fontsize=10, color=INK, loc="left")  # fmt: skip
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_levels(effects: pd.DataFrame, out: Path) -> None:
    """Cliff's δ (post- vs. pre-ChatGPT) per metric, abstract vs. full paper, per domain."""
    levels = {"abstract": BLUE, "fulltext": ORANGE}
    metrics = list(KEY_METRICS)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, dom in zip(axes, ("cs", "biomed"), strict=True):
        ax.axvline(0, color=INK_2, linewidth=1)
        for k, (level, color) in enumerate(levels.items()):
            sub = effects[(effects.domain == dom) & (effects.level == level)].set_index("metric")
            y = np.arange(len(metrics)) + (k - 0.5) * 0.28
            ax.scatter(sub.loc[metrics, "Cliff's δ"], y, s=60, color=color, edgecolor="white",
                       linewidth=1.5, zorder=3)  # fmt: skip
        ax.set_yticks(range(len(metrics)), [KEY_METRICS[m] for m in metrics])
        ax.set_xlim(-1, 1)
        n = effects[(effects.domain == dom) & (effects.level == "abstract")].iloc[0]
        ax.set_title(f"{DOMAIN_LABEL[dom]} · n = {n['n pre']} before, {n['n post']} after",
                     fontsize=10, color=INK, loc="left")  # fmt: skip
        ax.set_xlabel("Cliff's δ, post- vs. pre-ChatGPT (> 0: higher after)", color=INK_2,
                      fontsize=9)  # fmt: skip
        style_axes(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    axes[0].invert_yaxis()  # shared y: invert once, first metric on top
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=7,
                          label=LEVEL_LABEL[lv]) for lv, c in levels.items()]  # fmt: skip
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=9)
    title = "Same papers, two text levels: change after ChatGPT"
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_intervention(delta: pd.DataFrame, models: list[str], out: Path) -> None:
    rng = np.random.default_rng(0)
    conds = [c for c in CONDITIONS if c in set(delta.condition)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    colors = dict(zip(models, (BLUE, ORANGE, AQUA), strict=False))
    for ax, (metric, label) in zip(axes.flat, KEY_METRICS.items(), strict=True):
        ax.axhline(0, color=INK_2, linewidth=1)
        for k, model in enumerate(models):
            groups = [
                delta.loc[(delta.condition == c) & (delta.model == model), metric].to_numpy(float)
                for c in conds
            ]
            offset = (k - (len(models) - 1) / 2) * 0.27
            strip(ax, groups, [i + offset for i in range(len(conds))], colors[model], rng)
        ax.set_xticks(range(len(conds)), conds)
        ax.set_title(f"Δ {label}", fontsize=10, color=INK, loc="left")
        style_axes(ax)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=colors[m], markersize=7, label=m)
        for m in models
    ]
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, fontsize=9)
    per_model = delta.groupby("model").orig_id.nunique()
    n = (
        f"{per_model.min()}–{per_model.max()}"
        if per_model.min() != per_model.max()
        else per_model.min()
    )
    fig.suptitle(
        f"Change vs. original abstract (n = {n} per model)",
        x=0.01, ha="left", fontsize=12, color=INK,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_preservation(sim: pd.DataFrame, models: list[str], out: Path) -> None:
    rng = np.random.default_rng(0)
    conds = [c for c in CONDITIONS if c in set(sim.condition)]
    colors = dict(zip(models, (BLUE, ORANGE, AQUA), strict=False))
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for k, model in enumerate(models):
        groups = [
            sim.loc[(sim.condition == c) & (sim.model == model), "similarity"].to_numpy(float)
            for c in conds
        ]
        offset = (k - (len(models) - 1) / 2) * 0.27
        strip(ax, groups, [i + offset for i in range(len(conds))], colors[model], rng)
    ax.set_xticks(range(len(conds)), conds)
    ax.set_ylim(min(0.5, sim.similarity.min() - 0.05), 1.01)
    ax.set_ylabel("Cosine similarity to original", color=INK_2, fontsize=9)
    ax.set_title("Content preservation by condition", fontsize=10, color=INK, loc="left")
    style_axes(ax)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=colors[m], markersize=7, label=m)
        for m in models
    ]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3g}") -> str:
    def fmt(v):
        return floatfmt.format(v) if isinstance(v, float) else str(v)

    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


# ---- curated results tables (reports/<corpus>_tables.md) ----------------------------

METRIC_INFO = [  # characteristic, column, what it measures, expected under AI assistance
    (
        "Statistical",
        "marker_rate",
        "Words per 1,000 tokens from a frozen list of 36 "
        "LLM-associated stems (delve, intricate, pivotal, showcase, underscore, …)",
        "↑",
    ),
    (
        "Statistical",
        "mattr",
        "Lexical diversity: share of distinct words in a sliding "
        "50-word window (length-independent)",
        "↑",
    ),
    ("Statistical", "mtld", "Lexical diversity, second length-independent measure", "↑"),
    ("Linguistic", "sent_len_mean", "Mean words per sentence (and spread)", "more uniform"),
    (
        "Linguistic",
        "flesch_kincaid_grade",
        "Readability: school grade needed to read the text (also Flesch Reading Ease, Gunning Fog)",
        "↑",
    ),
    ("Linguistic", "passive_rate", "Share of sentences in passive voice", "↓"),
    (
        "Linguistic",
        "noun_verb_ratio",
        "Part-of-speech profile: nouns per verb (also noun/verb/adjective/adverb shares)",
        "↑",
    ),
    ("Linguistic", "nominalisation_rate", "Share of -tion/-ment/-ity nouns", "↑"),
    ("Linguistic", "dep_depth_mean", "Syntactic depth: mean depth of the dependency tree", "↑"),
    (
        "Linguistic",
        "hedge_rate",
        "Hedges (may, suggest) and boosters (clearly, crucial) per 1,000 tokens",
        "boosters ↑",
    ),
    (
        "Semantic",
        "similarity",
        "Cosine similarity of an AI version to its original "
        "(MiniLM sentence embeddings; long texts embedded in chunks)",
        "proofread > rewrite > generate",
    ),
    (
        "Semantic",
        "dispersion",
        "Mean pairwise cosine distance between the papers of one domain and year",
        "↓ = papers converge",
    ),
]
SHORT = {
    "marker_rate": "Marker words / 1k", "mattr": "Lexical diversity (MATTR)",
    "sent_len_mean": "Sentence length", "flesch_kincaid_grade": "Reading grade (FK)",
    "passive_rate": "Passive share", "noun_verb_ratio": "Noun / verb ratio",
}  # fmt: skip
MODEL_LABEL = {
    "gemini-3.6-flash": "Gemini 3.6 Flash",
    "openai/gpt-oss-120b": "gpt-oss-120b",
    "qwen/qwen3.8-27b": "Qwen 3.8 27B",
}
# Marker-word check on a larger CS sample (scripts/check_markers.py; docs/metrics.md §6).
MARKER_CHECK = [
    (2022, "1.93 [0.91, 3.07]", "25%"),
    (2024, "4.42 [2.56, 6.59]", "48%"),
    (2025, "4.79 [2.83, 7.15]", "48%"),
    (2026, "1.07 [0.31, 2.01]", "15%"),
]


def _signed(v: float, digits: int = 2) -> str:
    return f"{v:+.{digits}f}".replace("-", "−")


def _ci(est: float, lo: float, hi: float, digits: int = 2) -> str:
    star = " *" if (lo > 0 or hi < 0) else ""
    return f"{_signed(est, digits)} [{_signed(lo, digits)}, {_signed(hi, digits)}]{star}"


def _rows(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def results_tables(name, originals, effects, disp, delta, today) -> str:
    """Curated tables for presenting the pilot (regenerated with the report)."""
    md = [f"# Pilot results: tables ({name})", "",
          f"Generated by `scripts/pilot_report.py` on {today}. The pilot is small: read the "
          "numbers as directions, not findings. Figures: `reports/figures/`; all raw tables: "
          f"`reports/{name}_summary.md`.", ""]  # fmt: skip

    # 1. studies
    abs_o = originals[originals.level == "abstract"]
    n_pre = int((~abs_o.post_chatgpt).sum())
    n_ft = int((originals.level == "fulltext").sum())
    md += ["## Table 1. What the pilot did", ""]
    rows = [
        [
            "A. Papers over time",
            "RQ1",
            f"{len(abs_o)} real papers, 2020–2026 (CS: arXiv cs.CL + cs.LG; biomed: PubMed "
            f"Central open access), each as abstract, full text ({n_ft}) and introduction",
            "Papers first published before vs. after ChatGPT (30.11.2022); yearly means",
        ]
    ]
    if delta is not None:
        n_ai = delta.orig_id.nunique()
        rows.append(["B. Controlled AI experiment", "RQ2",
                     f"{n_pre} pre-ChatGPT abstracts (certainly human-written) × 3 conditions "
                     f"× {delta.model.nunique()} models; compared on the {n_ai} abstracts "
                     "every model has completed",
                     "Each AI version vs. its own original abstract"])  # fmt: skip
    rows.append(["C. Marker-word check", "side study", "40 CS abstracts per year (2022, "
                 "2024–2026)", "Marker-word rate per year"])  # fmt: skip
    md += _rows(["Study", "Question", "Data", "Comparison"], rows)

    # 2. sample
    md += [
        "## Table 2. Sample: papers per year",
        "",
        "Before ChatGPT = first version published before 30.11.2022.",
        "",
    ]
    ft = originals[originals.level == "fulltext"].groupby(["year", "domain"]).size()
    rows = []
    for year, g in abs_o.groupby("year"):
        cs, bio = int((g.domain == "cs").sum()), int((g.domain == "biomed").sum())
        n_post = int(g.post_chatgpt.sum())
        period = ("before" if n_post == 0 else "after" if n_post == len(g)
                  else f"{len(g) - n_post} before / {n_post} after")  # fmt: skip
        rows.append([year, cs, bio, int(ft.get((year, "cs"), 0) + ft.get((year, "biomed"), 0)),
                     period])  # fmt: skip
    rows.append(["**Total**", int((abs_o.domain == "cs").sum()),
                 int((abs_o.domain == "biomed").sum()), n_ft, f"{n_pre} before / "
                 f"{len(abs_o) - n_pre} after"])  # fmt: skip
    md += _rows(["Year", "CS", "Biomed", "With full text", "Period"], rows)

    # 3. metrics
    md += ["## Table 3. Metrics (the three characteristics)", "",
           "All metrics are computed on the real papers (Study A) and on every AI version "
           "(Study B). Full definitions: `docs/metrics.md`.", ""]  # fmt: skip
    md += _rows(["Characteristic", "Metric", "What it measures", "Expected with AI"],
                [[c, f"`{k}`", d, e] for c, k, d, e in METRIC_INFO])  # fmt: skip

    # 4./5. RQ1
    cols = [("abstract", "cs"), ("fulltext", "cs"), ("abstract", "biomed"), ("fulltext", "biomed")]
    lab = {"abstract": "abstract", "fulltext": "full paper"}
    head = ["Metric"] + [f"{DOMAIN_LABEL[d].split()[0]} {lab[lv]}" for lv, d in cols]
    first = effects.groupby(["level", "domain"])[["n pre", "n post"]].first()
    md += ["## Table 4. RQ1: change after ChatGPT in real papers", "",
           "Cliff's δ with 95% bootstrap CI: share of after-papers scoring higher than "
           "before-papers minus the share scoring lower (−1 to +1; |δ| ≥ 0.47 is "
           "conventionally large). * CI excludes 0. Different papers before and after "
           "(not two versions of one paper); abstract and full paper are two views of the "
           "same papers. n: "
           + ", ".join(f"{DOMAIN_LABEL[d].split()[0]} {int(first.loc[('abstract', d), 'n pre'])}"
                       f" before / {int(first.loc[('abstract', d), 'n post'])} after"
                       for d in ("cs", "biomed"))
           + ".", ""]  # fmt: skip
    rows = []
    for metric, label in SHORT.items():
        row = [label]
        for lv, d in cols:
            e = effects[(effects.level == lv) & (effects.domain == d) & (effects.metric == metric)]
            r = e.iloc[0]
            row.append(_ci(r["Cliff's δ"], r["ci low"], r["ci high"]))
        rows.append(row)
    md += _rows(head, rows)
    rows = []
    for metric, label in SHORT.items():
        row = [label]
        for lv, d in cols:
            r = effects[(effects.level == lv) & (effects.domain == d)
                        & (effects.metric == metric)].iloc[0]  # fmt: skip
            row.append(f"{r['mean pre']:.3g} → {r['mean post']:.3g}")
        rows.append(row)
    md += ["## Table 5. RQ1: mean before → after ChatGPT", ""] + _rows(head, rows)

    if delta is not None:
        # 6. similarity
        models = sorted(delta.model.unique())
        md += ["## Table 6. RQ2: how much of the original each AI version keeps", "",
               "Mean cosine similarity to the original abstract [95% bootstrap CI]; 1 = same "
               f"meaning. n = {delta.orig_id.nunique()} abstracts per model.", ""]  # fmt: skip
        rows = []
        for m in models:
            row = [MODEL_LABEL.get(m, m)]
            for c in CONDITIONS:
                v = delta[(delta.model == m) & (delta.condition == c)]["similarity"]
                lo, hi = bootstrap_ci(v)
                row.append(f"{v.mean():.3f} [{lo:.3f}, {hi:.3f}]")
            rows.append(row)
        md += _rows(["Model", *CONDITIONS], rows)

        # 7. metric change
        md += ["## Table 7. RQ2: mean change caused by the AI (AI version − original)", ""]
        rows = []
        for c in CONDITIONS:
            for m in models:
                g = delta[(delta.model == m) & (delta.condition == c)]
                rows.append([c, MODEL_LABEL.get(m, m)]
                            + [_signed(g[k].mean(), 3 if k in ("mattr", "passive_rate") else 2)
                               for k in SHORT])  # fmt: skip
        md += _rows(["Condition", "Model", *SHORT.values()], rows)

        # 8. bridge RQ2 -> RQ1
        md += [
            "## Table 8. Do real papers move like AI-edited text?",
            "",
            "Direction of the mean change under rewriting and generation (how many models "
            "agree) next to the change in real full papers after ChatGPT (Cliff's δ; "
            "|δ| < 0.1 counts as no change). yes = same direction in both domains; partly "
            "= same direction in one, no change in the other.",
            "",
        ]
        rows = []
        for k, label in SHORT.items():
            ai = delta[delta.condition.isin(["rewrite", "generate"])]
            per_model = ai.groupby("model")[k].mean()
            up = int((per_model > 0).sum())
            sign = "↑" if up > len(per_model) / 2 else "↓"
            agree = up if sign == "↑" else len(per_model) - up
            real = []
            for d in ("cs", "biomed"):
                r = effects[(effects.level == "fulltext") & (effects.domain == d)
                            & (effects.metric == k)].iloc[0]  # fmt: skip
                dlt = r["Cliff's δ"]
                real.append(f"≈ 0 ({_signed(dlt)})" if abs(dlt) < 0.1
                            else f"{'↑' if dlt > 0 else '↓'} {_signed(dlt)}")  # fmt: skip
            opposite = any(x[0] in "↑↓" and x[0] != sign for x in real)
            matches = sum(x[0] == sign for x in real)
            verdict = "no" if opposite else "yes" if matches == 2 else "partly" if matches else "—"
            rows.append([label, f"{sign} ({agree}/{len(per_model)} models)", *real,
                         verdict])  # fmt: skip
        md += _rows(["Metric", "AI rewrite + generate", "CS full papers", "Biomed full papers",
                     "Same direction"], rows)  # fmt: skip

    # 9. dispersion
    md += [
        "## Table 9. Semantic dispersion per year (lower = papers more alike)",
        "",
        "Mean pairwise cosine distance between the papers of one domain and year (n = 4 "
        "per cell in the pilot, so year-to-year changes are mostly noise).",
        "",
    ]
    d = disp.pivot_table(index="year", columns=["domain", "level"], values="dispersion")
    rows = [[y] + [f"{d.loc[y, (dom, lv)]:.2f}" for dom in ("cs", "biomed")
                   for lv in ("abstract", "fulltext")] for y in d.index]  # fmt: skip
    md += _rows(["Year", "CS abstract", "CS full paper", "Biomed abstract",
                 "Biomed full paper"], rows)  # fmt: skip

    # 10. marker check
    md += [
        "## Table 10. Side study: marker words in CS abstracts (larger sample)",
        "",
        "40 CS abstracts per year (cs.CL + cs.LG), from `scripts/check_markers.py` "
        "(frozen result, docs/metrics.md §6). Rate per 1,000 tokens [95% bootstrap CI].",
        "",
    ]
    md += _rows(["Year", "Marker words / 1k", "Abstracts with ≥ 1 marker"],
                [list(r) for r in MARKER_CHECK])  # fmt: skip
    return "\n".join(md)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default="pilot")
    args = parser.parse_args()
    name = args.corpus

    corpus = pd.read_parquet(ROOT / "data" / "processed" / f"{name}_corpus.parquet")
    corpus["post_chatgpt"] = corpus["v1_date"] >= pd.Timestamp(CHATGPT_RELEASE)
    orig = corpus.assign(condition="original", model="human", orig_id=corpus["id"])

    jsonl = ROOT / "data" / "interim" / "intervention" / f"{name}.jsonl"
    outputs = load_outputs(jsonl) if jsonl.exists() else pd.DataFrame()
    if len(outputs):
        outputs = outputs[
            outputs["orig_id"].isin(corpus["id"])
        ]  # outputs of the current corpus only
    if len(outputs):
        # Compare models on the same abstracts: keep abstracts that every model has
        # processed under every condition (an older base abstract may lack some).
        pairs = outputs.groupby("orig_id").apply(
            lambda g: len(set(zip(g.model, g.condition, strict=True)))
        )
        full = pairs[pairs == outputs.model.nunique() * outputs.condition.nunique()].index
        outputs = outputs[outputs["orig_id"].isin(full)]
    if len(outputs):
        meta = corpus.set_index("id")[["domain", "year"]]
        outputs = outputs.join(meta, on="orig_id").rename(columns={"text": "abstract"})
        outputs["id"] = outputs["orig_id"] + "|" + outputs["model"] + "|" + outputs["condition"]
        # Label by the version that actually answered when it differs from the request
        # (e.g. AI Studio served gemini-3.6-flash for a gemini-3.5-flash request).
        served = outputs.groupby("model")["model_version"].agg(lambda v: sorted(set(v)))
        # Records may carry the ID originally sent (when it differs from the config's).
        requested = outputs.get("requested_model", pd.Series(index=outputs.index, dtype=object))
        outputs["requested_model"] = requested.fillna(outputs["model"])
        outputs["model"] = outputs["model"].map(
            lambda m: served[m][0] if len(served[m]) == 1 else m
        )

    cols = ["id", "orig_id", "domain", "year", "condition", "model", "post_chatgpt"]
    if len(outputs):
        outputs["post_chatgpt"] = False  # all base abstracts are pre-ChatGPT
    abstracts = pd.concat([orig, outputs] if len(outputs) else [orig], ignore_index=True)
    abstracts = abstracts[[*cols, "abstract"]].rename(columns={"abstract": "text"})
    abstracts["level"] = "abstract"
    levels = [abstracts]

    ft_path = ROOT / "data" / "processed" / f"{name}_fulltext.parquet"
    sections = pd.read_parquet(ft_path) if ft_path.exists() else pd.DataFrame()
    if len(sections):
        sections = sections[sections["id"].isin(corpus["id"])]
        is_intro = sections["section_type"] == "intro"
        for level, part in (("fulltext", sections), ("intro", sections[is_intro])):
            joined = part.groupby("id")["text"].apply("\n\n".join)
            lv = orig[orig["id"].isin(joined.index)][cols].copy()
            lv["text"] = lv["id"].map(joined)
            lv["level"] = level
            levels.append(lv)

    texts = pd.concat(levels, ignore_index=True)
    print(f"computing metrics for {len(texts)} texts {texts.level.value_counts().to_dict()} ...")
    feats = text_features(texts["text"].tolist())
    table = pd.concat([texts.reset_index(drop=True), feats], axis=1)
    is_abs = (table.level == "abstract").to_numpy()
    emb = np.zeros((len(table), 384), dtype=np.float32)
    emb[is_abs] = semantic.embed(table.loc[is_abs, "text"].tolist())
    if (~is_abs).any():  # long texts: chunked embeddings (docs/metrics.md §3)
        emb[~is_abs] = semantic.embed_long(table.loc[~is_abs, "text"].tolist())
    table.drop(columns="text").to_parquet(
        ROOT / "data" / "processed" / f"{name}_metrics.parquet", index=False
    )

    figs = ROOT / "reports" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    md = [
        f"# Pilot summary ({name})",
        "",
        "Generated by `scripts/pilot_report.py`. Text levels: `abstract`, `fulltext` (all "
        "prose sections of the paper) and `intro` (introduction sections). The AI "
        "intervention uses abstracts only.",
        "",
    ]
    n_by = table[table.condition == "original"].groupby(["domain", "year", "level"]).size()
    md += ["## Corpus (papers per domain, year and text level)", "",
           md_table(n_by.unstack("level", fill_value=0).reset_index()), ""]  # fmt: skip
    if len(sections):
        cov = sections.assign(domain=sections["id"].map(corpus.set_index("id")["domain"]))
        per_paper = cov.groupby(["domain", "id"]).agg(
            words=("n_words", "sum"), sections=("section_idx", "count")
        )
        cov_tab = per_paper.groupby("domain").agg(
            papers=("words", "size"),
            median_words=("words", "median"),
            median_sections=("sections", "median"),
        )
        cov_tab["with_intro"] = cov[cov.section_type == "intro"].groupby("domain")["id"].nunique()
        md += ["## Full-text coverage", "", md_table(cov_tab.reset_index()), ""]
        types = pd.crosstab(cov["section_type"], cov["domain"]).reset_index()
        md += ["Sections by type:", "", md_table(types), ""]

    effects, disp = [], []
    for level in [lv for lv in LEVEL_LABEL if lv in set(table.level)]:
        sel = ((table.level == level) & (table.condition == "original")).to_numpy()
        o = table[sel].reset_index(drop=True)
        o_emb = emb[sel]
        if level in ("abstract", "fulltext"):
            fig_longitudinal(o, figs / f"{name}_longitudinal_{level}.png", level)
        if level == "abstract":
            fig_semantic(o, o_emb, figs / f"{name}_embeddings.png")
        for dom in ("cs", "biomed"):
            sub = o[o.domain == dom]
            pre, post = sub[~sub.post_chatgpt], sub[sub.post_chatgpt]
            for metric in KEY_METRICS:
                effects.append(
                    {
                        "level": level,
                        "domain": dom,
                        "metric": metric,
                        "mean pre": pre[metric].mean(),
                        "mean post": post[metric].mean(),
                        "Cliff's δ": cliffs_delta(post[metric], pre[metric]),
                        **dict(
                            zip(
                                ("ci low", "ci high"),
                                cliffs_delta_ci(post[metric], pre[metric]),
                                strict=True,
                            )
                        ),
                        "n pre": len(pre),
                        "n post": len(post),
                    }
                )
        for (dom, year), idx in o.groupby(["domain", "year"]).groups.items():
            disp.append(
                {"level": level, "domain": dom, "year": year,
                 "dispersion": semantic.dispersion(o_emb[list(idx)])}
            )  # fmt: skip
        yearly = o.groupby(["domain", "year"])[list(KEY_METRICS)].mean().reset_index()
        md += [f"## Yearly means: {LEVEL_LABEL[level]}", "", md_table(yearly), ""]
    effects = pd.DataFrame(effects)
    if {"abstract", "fulltext"} <= set(effects.level):
        fig_levels(effects, figs / f"{name}_levels.png")
    md += ["## Pre- vs. post-ChatGPT (first version before / after 30.11.2022; "
           "Cliff's δ > 0: higher after)", "",
           md_table(effects.drop(columns=["n pre", "n post", "ci low", "ci high"])),
           ""]  # fmt: skip
    disp_tab = (
        pd.DataFrame(disp)
        .pivot_table(index=["domain", "year"], columns="level", values="dispersion")
        .reset_index()
    )
    md += ["## Semantic dispersion (mean pairwise cosine distance; lower = more similar)", "",
           md_table(disp_tab), ""]  # fmt: skip

    originals = table[table.condition == "original"]
    disp_df = pd.DataFrame(disp)

    # ---- intervention (abstracts only) ----------------------------------------------
    delta = None
    table = table[is_abs].reset_index(drop=True)
    emb = emb[is_abs]
    is_orig = (table.condition == "original").to_numpy()

    if len(outputs):
        base = table[is_orig].set_index("orig_id")
        inter = table[~is_orig].reset_index(drop=True)
        delta = inter.copy()
        for metric in KEY_METRICS:
            delta[metric] = inter[metric].to_numpy() - base.loc[inter.orig_id, metric].to_numpy()
        orig_emb = {oid: emb[i] for i, oid in enumerate(table.orig_id) if is_orig[i]}
        inter_emb = emb[~is_orig]
        delta["similarity"] = [float(inter_emb[i] @ orig_emb[oid])
                               for i, oid in enumerate(inter.orig_id)]  # fmt: skip
        models = sorted(inter.model.unique())
        fig_intervention(delta, models, figs / f"{name}_intervention.png")
        fig_preservation(delta, models, figs / f"{name}_preservation.png")

        summ = (delta.groupby(["model", "condition"])[[*KEY_METRICS, "similarity"]].mean()
                .reset_index())  # fmt: skip
        md += ["## Intervention: mean change vs. original (similarity = cosine to original)", "",
               md_table(summ), ""]  # fmt: skip
        usage = outputs.groupby("model")[["input_tokens", "output_tokens"]].sum().reset_index()
        md += ["## Token usage", "", md_table(usage), ""]
        versions = (outputs.groupby("requested_model")["model_version"].unique()
                    .map(", ".join).reset_index(name="served by"))  # fmt: skip
        md += ["## Requested vs. served model versions", "", md_table(versions), ""]
    else:
        md += ["## Intervention", "", "No intervention outputs yet. Run "
               "`scripts/run_intervention.py` and re-run this script.", ""]  # fmt: skip

    (ROOT / "reports" / f"{name}_summary.md").write_text("\n".join(md), encoding="utf-8")
    today = pd.Timestamp.now().strftime("%d.%m.%Y")
    tables = results_tables(name, originals, effects, disp_df, delta, today)
    (ROOT / "reports" / f"{name}_tables.md").write_text(tables, encoding="utf-8")
    print("figures ->", figs.relative_to(ROOT))
    print("summary ->", f"reports/{name}_summary.md", "| tables ->", f"reports/{name}_tables.md")


if __name__ == "__main__":
    main()

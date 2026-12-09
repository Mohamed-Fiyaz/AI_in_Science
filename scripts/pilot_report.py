"""Compute all metrics for the pilot and write figures + a markdown summary.

    .venv/bin/python scripts/pilot_report.py [--corpus pilot]

Reads data/processed/<corpus>_corpus.parquet (abstracts), and if present
data/processed/<corpus>_fulltext.parquet (sections, from fetch_fulltext.py) and
data/interim/intervention/<corpus>.jsonl (AI conditions, abstracts only).
Metrics are computed at three text levels: ``abstract``, ``fulltext`` (all
prose sections) and ``intro`` (introduction-type sections). Writes:
  data/processed/<corpus>_metrics.parquet   per-text metric table with a ``level`` column
  reports/figures/<corpus>_*.png            figures
  reports/<corpus>_summary.md               summary tables
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aiscience.analysis.stats import cliffs_delta  # noqa: E402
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
        ax.set_title(DOMAIN_LABEL[dom], fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Cliff's δ, post- vs. pre-ChatGPT (> 0: higher after)", color=INK_2,
                      fontsize=9)  # fmt: skip
        style_axes(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    axes[0].invert_yaxis()  # shared y: invert once, first metric on top
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=7,
                          label=LEVEL_LABEL[lv]) for lv, c in levels.items()]  # fmt: skip
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=9)
    n_pre, n_post = effects["n pre"].iloc[0], effects["n post"].iloc[0]
    title = (f"Same papers, two text levels: change after ChatGPT "
             f"(n = {n_pre} pre, {n_post} post per domain)")  # fmt: skip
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
           md_table(effects.drop(columns=["n pre", "n post"])), ""]  # fmt: skip
    disp_tab = (
        pd.DataFrame(disp)
        .pivot_table(index=["domain", "year"], columns="level", values="dispersion")
        .reset_index()
    )
    md += ["## Semantic dispersion (mean pairwise cosine distance; lower = more similar)", "",
           md_table(disp_tab), ""]  # fmt: skip

    # ---- intervention (abstracts only) ----------------------------------------------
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
    print("figures ->", figs.relative_to(ROOT))
    print("summary ->", f"reports/{name}_summary.md")


if __name__ == "__main__":
    main()

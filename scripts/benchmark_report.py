"""RQ2 report: what each AI condition does to each metric, per model, in real units first.

    .venv/bin/python scripts/benchmark_report.py
    .venv/bin/python scripts/benchmark_report.py --inputs data/interim/intervention/x.jsonl

Reads the benchmark outputs (default: every data/interim/intervention/benchmark*.jsonl,
one file per model run) and the held-out originals (data/processed/benchmark_corpus.parquet).
Writes:
  reports/benchmark.md            tables: sanity checks, metric changes, direction check,
                                  marker words named / not named in the prompt, derived list
  reports/benchmark_markers.csv   the word list derived from the benchmark (applied to the
                                  longitudinal corpus by scripts/compute_metrics.py)
"""

import argparse
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from aiscience.analysis.benchmark import (
    combine_outputs,
    derive_markers,
    direction_agreement,
    drop_non_answers,
)
from aiscience.analysis.figures import INK, INK_2, clean_axes, model_styles
from aiscience.analysis.markdown import num, rows, signed
from aiscience.analysis.stats import bootstrap_ci, cliffs_delta, holm, wilcoxon_p
from aiscience.data.schema import CHATGPT_RELEASE
from aiscience.metrics import KEY_METRICS, semantic, text_features
from aiscience.metrics.change import edit_ratio, number_recall
from aiscience.metrics.statistical import (
    MARKER_STEMS,
    marker_rate,
    named_stems,
    tokenize,
    word_rate,
)

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ["proofread", "rewrite", "generate", "rewrite_avoid"]
#: Conditions the derived word list is learned from. proofread barely changes a text, and
#: rewrite_avoid was told which words to avoid, so neither describes "AI wording".
DERIVE_FROM = ["rewrite", "generate"]


def short(model: str) -> str:
    return model.split("/")[-1]


def prompt_texts(cfg: dict) -> list[str]:
    """Every prompt template and the system prompt, as plain strings."""
    out = [cfg["system"]]
    for templates in cfg["conditions"].values():
        out += templates if isinstance(templates, list) else [templates]
    return out


def features(texts: pd.Series, named: tuple[str, ...], derived: dict[str, set]) -> pd.DataFrame:
    """Key metrics plus marker rates split into stems named / not named in the prompt."""
    unnamed = tuple(s for s in MARKER_STEMS if s not in named)
    table = text_features(texts.tolist())
    tokens = [tokenize(t) for t in texts]
    table["marker_named"] = [marker_rate(t, named) for t in tokens]
    table["marker_unnamed"] = [marker_rate(t, unnamed) for t in tokens]
    for part, words in derived.items():
        table[f"derived_{part}"] = [word_rate(t, words) for t in tokens]
    table.index = texts.index
    return table


def save_text_metrics(
    orig: pd.DataFrame,
    out: pd.DataFrame,
    f_orig: pd.DataFrame,
    f_out: pd.DataFrame,
    embeddings: dict[str, tuple[np.ndarray, np.ndarray]],
) -> Path:
    """One row per text (originals and AI versions) in the layout of <corpus>_metrics.parquet.

    Read by the viewer (scripts/view_interventions.py) for the per-version metric changes,
    and by the longitudinal report (AI direction), which also reads the embeddings saved
    alongside in benchmark_embeddings.npz (same row order; MiniLM and Qwen3-Embedding).
    Both live in data/ (not committed) like the other per-paper tables.
    """
    cols = [*KEY_METRICS, "marker_named", "marker_unnamed"]

    def table(f: pd.DataFrame) -> pd.DataFrame:
        t = f[cols].copy()
        t["derived_marker_rate"] = f.filter(like="derived_").sum(axis=1)
        return t.reset_index(drop=True)

    originals = pd.DataFrame({
        "id": orig.index, "orig_id": orig.index, "domain": orig["domain"].to_numpy(),
        "year": orig["year"].to_numpy(), "condition": "original", "model": "human",
    })  # fmt: skip
    versions = pd.DataFrame({
        "id": out["orig_id"] + "|" + out["model"] + "|" + out["condition"],
        "orig_id": out["orig_id"], "domain": orig.loc[out["orig_id"], "domain"].to_numpy(),
        "year": orig.loc[out["orig_id"], "year"].to_numpy(), "condition": out["condition"],
        "model": out["model"],
    })  # fmt: skip
    rows_ = pd.concat(
        [
            pd.concat([originals, table(f_orig.loc[orig.index])], axis=1),
            pd.concat([versions, table(f_out.loc[out.index])], axis=1),
        ],
        ignore_index=True,
    )
    rows_["level"] = "abstract"
    path = ROOT / "data" / "processed" / "benchmark_metrics.parquet"
    rows_.to_parquet(path, index=False)
    np.savez_compressed(path.with_name("benchmark_embeddings.npz"),
                        **{k: np.vstack(v) for k, v in embeddings.items()})  # fmt: skip
    return path


#: Order on the x-axis of the figure: the light edit, the two rewrites, then generation.
FIG_CONDITIONS = ["proofread", "rewrite", "rewrite_avoid", "generate"]


def fig_conditions(
    out: pd.DataFrame, f_orig: pd.DataFrame, f_out: pd.DataFrame, models: list[str], path: Path
) -> None:
    """Each key metric per condition: one dot per model (mean, 95 % CI) against the originals.

    The grey line and band are the mean of the original abstracts with its 95 % CI, so a
    dot away from the band means the condition moved the metric.
    """
    styles = model_styles(models)
    conds = [c for c in FIG_CONDITIONS if c in set(out["condition"])]
    offsets = np.linspace(-0.24, 0.24, len(models)) if len(models) > 1 else [0.0]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
    for ax, (metric, label) in zip(axes.flat, KEY_METRICS.items(), strict=True):
        base = f_orig[metric]
        lo, hi = bootstrap_ci(base)
        ax.axhspan(lo, hi, color=INK_2, alpha=0.12, linewidth=0)
        ax.axhline(base.mean(), color=INK_2, linewidth=1.2, linestyle="--")
        for model, dx in zip(models, offsets, strict=True):
            for x, cond in enumerate(conds):
                cell = (out.model == model) & (out.condition == cond)
                values = f_out.loc[out.index[cell], metric]
                if values.empty:
                    continue
                c_lo, c_hi = bootstrap_ci(values)
                mean = values.mean()
                ax.errorbar(x + dx, mean, yerr=[[mean - c_lo], [c_hi - mean]], fmt="none",
                            ecolor=styles[model]["color"], elinewidth=1.5, capsize=0)
                ax.plot(x + dx, mean, linestyle="none", markersize=7,
                        markeredgecolor="white", markeredgewidth=1, **styles[model])  # fmt: skip
        ax.set_xticks(range(len(conds)), [c.replace("_", "\n") for c in conds])
        ax.set_xlim(-0.55, len(conds) - 0.45)
        ax.set_title(label, fontsize=10, color=INK, loc="left")
        clean_axes(ax)
    axes.flat[0].annotate("originals", xy=(1, f_orig["marker_rate"].mean()),
                          xycoords=("axes fraction", "data"), xytext=(-2, 3),
                          textcoords="offset points", ha="right", va="bottom", fontsize=8,
                          color=INK_2)  # fmt: skip
    handles = [plt.Line2D([], [], linestyle="none", markersize=7, label=short(m), **styles[m])
               for m in models]  # fmt: skip
    handles.append(plt.Line2D([], [], color=INK_2, linestyle="--", label="original abstracts"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.955),
               ncol=len(handles), frameon=False, fontsize=9)  # fmt: skip
    n = out.groupby(["model", "condition"]).size().min()
    fig.suptitle(f"What each condition does to the key metrics (mean, 95% CI; n = {n} "
                 "abstracts per dot)", x=0.01, y=0.99, ha="left", fontsize=12,
                 color=INK)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "intervention_main.yaml")
    parser.add_argument("--longitudinal", default="main", help="corpus for the direction check")
    args = parser.parse_args()

    inputs = args.inputs or sorted(
        (ROOT / "data" / "interim" / "intervention").glob("benchmark*.jsonl")
    )
    out = combine_outputs(pd.read_json(p, lines=True) for p in inputs)
    corpus = pd.read_parquet(ROOT / "data" / "processed" / "benchmark_corpus.parquet")
    corpus = corpus[corpus["last_date"] < pd.Timestamp(CHATGPT_RELEASE)].set_index("id")
    out = out[out["orig_id"].isin(corpus.index)].reset_index(drop=True)
    out, dropped = drop_non_answers(out, corpus["abstract"])
    orig = corpus.loc[sorted(out["orig_id"].unique())]
    models = sorted(out["model"].unique())
    cfg = yaml.safe_load(args.config.read_text())
    named = named_stems(" ".join(cfg["conditions"]["rewrite_avoid"]))
    print(f"{len(out)} outputs ({len(dropped)} non-answers left out), {len(orig)} originals, "
          f"models: {', '.join(models)}")

    # 1. Word list derived from rewrite + generate, without words the prompts contain.
    learn = out[out["condition"].isin(DERIVE_FROM)]
    derived = derive_markers(
        orig["abstract"].tolist(),
        {m: g["text"].tolist() for m, g in learn.groupby("model")},
        exclude={w for t in prompt_texts(cfg) for w in tokenize(t)},
    )
    derived["named_in_prompt"] = [w.startswith(named) for w in derived["word"]]
    derived["in_v0_list"] = [w.startswith(MARKER_STEMS) for w in derived["word"]]
    markers_csv = ROOT / "reports" / "benchmark_markers.csv"
    derived.round(4).to_csv(markers_csv, index=False)
    derived_sets = {
        "named": set(derived.loc[derived.named_in_prompt, "word"]),
        "unnamed": set(derived.loc[~derived.named_in_prompt, "word"]),
    }

    # 2. Metrics for originals and outputs; change measures against each output's original.
    f_orig = features(orig["abstract"], named, derived_sets)
    f_out = features(out["text"], named, derived_sets)
    out["length_ratio"] = (
        out["text"].str.split().str.len()
        / orig.loc[out["orig_id"], "abstract"].str.split().str.len().to_numpy()
    )
    out["edit_ratio"] = [
        edit_ratio(orig.at[i, "abstract"], t) for i, t in zip(out.orig_id, out.text, strict=True)
    ]
    out["number_recall"] = [
        number_recall(orig.at[i, "abstract"], t) for i, t in zip(out.orig_id, out.text, strict=True)
    ]
    emb_o = pd.DataFrame(semantic.embed(orig["abstract"].tolist()), index=orig.index)
    emb_x = semantic.embed(out["text"].tolist())
    out["similarity"] = semantic.rowwise_similarity(emb_x, emb_o.loc[out["orig_id"]].to_numpy())
    large = semantic.LARGE_EMBEDDING_MODEL  # robustness check (docs/metrics.md §3)
    embeddings = {
        "abstract": (emb_o.to_numpy(), emb_x),
        "abstract_large": (semantic.embed(orig["abstract"].tolist(), large),
                           semantic.embed(out["text"].tolist(), large)),
    }  # fmt: skip
    save_text_metrics(orig, out, f_orig, f_out, embeddings)
    figure = ROOT / "reports" / "figures" / "benchmark_conditions.png"
    fig_conditions(out, f_orig, f_out, models, figure)

    # 3. Paired tests: each output against its own original, Holm over all key tests.
    tests = []
    for (model, cond), g in out.groupby(["model", "condition"]):
        after, before = f_out.loc[g.index], f_orig.loc[g["orig_id"]]
        for m in KEY_METRICS:
            a, b = after[m].to_numpy(), before[m].to_numpy()
            tests.append({"model": model, "condition": cond, "metric": m, "n": len(g),
                          "before": np.nanmean(b), "after": np.nanmean(a),
                          "change": np.nanmean(a - b), "delta": cliffs_delta(a, b),
                          "p": wilcoxon_p(a, b)})  # fmt: skip
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests["p"])

    # RQ1 direction (abstracts, before vs. after ChatGPT, both domains pooled).
    reference = {}
    long_path = ROOT / "data" / "processed" / f"{args.longitudinal}_metrics.parquet"
    if long_path.exists():
        lt = pd.read_parquet(long_path)
        lt = lt[lt["level"] == "abstract"]
        reference = {m: cliffs_delta(lt[lt.post_chatgpt][m], lt[~lt.post_chatgpt][m])
                     for m in KEY_METRICS}  # fmt: skip

    # ---------------------------------------------------------------- report
    n_cell = out.groupby(["model", "condition"]).size()
    md = [
        "# RQ2: what AI editing does to the metrics (benchmark)",
        "",
        f"Generated by `scripts/benchmark_report.py` on {date.today():%d.%m.%Y}. "
        f"{len(orig)} held-out abstracts written before ChatGPT; {len(models)} model(s): "
        + ", ".join(f"`{m}`" for m in models)
        + f". {len(out)} outputs (at most {n_cell.max()} per model and condition).",
        "",
        "**Conditions.** *proofread*: fix grammar and spelling only. *rewrite*: improve the "
        "writing, keep the content. *generate*: write a new abstract from the title and key "
        'facts. *rewrite_avoid*: rewrite while avoiding 14 named "AI words".',
        "",
        "**How to read the tables.** *Original → AI* is the average abstract in real units. "
        "**Cliff's δ** says how big the change is (−1 to +1; 0 = no change; |δ| ≥ 0.33 is "
        "medium). **p** comes from the Wilcoxon signed-rank test, which compares each AI "
        "version with its own original; it is Holm-corrected over all "
        f"{len(tests)} tests of section 2, and p < 0.05 counts as significant (*).",
        "",
        "## 1. Sanity checks",
        "",
        "Length: AI words / original words. Edit ratio: changed characters / original "
        "characters (0 = unchanged). Similarity: cosine similarity of the meaning "
        "(MiniLM embeddings; 1 = same). Numbers kept: share of the original's numbers that "
        "are still in the text.",
        "",
    ]
    if len(dropped):
        md += [f"**Left out: {len(dropped)} non-answer(s)**, shorter than a fifth of the "
               "original: the model replied with a comment instead of the abstract. They are "
               "not versions of the text, so they are in no table or figure.", ""]
        md += rows(["Model", "Condition", "Abstract", "Reply"],
                   [[short(r.model), r.condition, f"`{r.orig_id}`", f'"{r.text}"']
                    for r in dropped.itertuples()])  # fmt: skip
    sanity = out.groupby(["model", "condition"])[
        ["length_ratio", "edit_ratio", "similarity", "number_recall"]
    ].mean()
    md += rows(
        ["Model", "Condition", "n", "Length", "Edit ratio", "Similarity", "Numbers kept"],
        [[short(m), c, n_cell[(m, c)], *(num(v) for v in sanity.loc[(m, c)])]
         for m in models for c in CONDITIONS if (m, c) in sanity.index],
    )  # fmt: skip

    md += ["## 2. Key metrics: original → AI version", "",
           "Grey line and band: the original abstracts (mean, 95 % CI). Each dot: one model "
           "under one condition. The tables below give the same numbers.", "",
           f"![Key metrics per condition](figures/{figure.name})", ""]  # fmt: skip
    for metric, label in KEY_METRICS.items():
        t = tests[tests.metric == metric].set_index(["model", "condition"])
        md += [f"### {label}", ""]
        body = []
        for c in CONDITIONS:
            cells = []
            for m in models:
                if (m, c) not in t.index:
                    cells.append("–")
                    continue
                r = t.loc[(m, c)]
                star = "*" if r.p_holm < 0.05 else ""
                cells.append(f"{num(r.before)} → {num(r.after)} (δ {signed(r.delta)}{star})")
            body.append([c, *cells])
        md += rows(["Condition", *map(short, models)], body)

    md += [
        "## 3. Direction check: do the models move each metric the way the real papers moved?",
        "",
        "Reference: abstracts of the longitudinal corpus, after vs. before ChatGPT (Cliff's δ). "
        "A cell counts the models whose average change has the same sign. This decides which "
        "metrics can be calibrated: a metric whose AI direction disagrees with the change in "
        "real papers cannot measure AI use. Where the papers barely moved (|δ| < 0.15, marked "
        "≈), agreement says little.",
        "",
    ]
    if reference:
        body = []
        for metric, label in KEY_METRICS.items():
            cells = []
            for c in CONDITIONS:
                ch = tests[(tests.metric == metric) & (tests.condition == c)].set_index("model")
                agree, total = direction_agreement(ch["change"], reference[metric])
                unchanged = total and (ch["change"].dropna() == 0).all()
                cells.append("no change" if unchanged else f"{agree}/{total}" if total else "–")
            ref = reference[metric]
            body.append([label, signed(ref) + (" ≈" if abs(ref) < 0.147 else ""), *cells])
        md += rows(["Metric", "Papers δ", *CONDITIONS], body)
    else:
        md += [f"(No `{long_path.name}`: run scripts/compute_metrics.py first.)", ""]

    unnamed_n = len(MARKER_STEMS) - len(named)
    md += [
        "## 4. Marker words: named in the prompt vs. not named",
        "",
        f"The rewrite_avoid prompt names {len(named)} of the {len(MARKER_STEMS)} marker stems "
        f"({', '.join(named)}). A drop in those was requested and is no evidence; the "
        f'{unnamed_n} unnamed stems show whether a model avoids "AI wording" in general. '
        "Per 1,000 words, original → AI.",
        "",
    ]
    body = []
    for m in models:
        for c in CONDITIONS:
            g = out[(out.model == m) & (out.condition == c)]
            if g.empty:
                continue
            a, b = f_out.loc[g.index], f_orig.loc[g["orig_id"]]
            body.append([short(m), c] + [f"{num(b[k].mean())} → {num(a[k].mean())}"
                                         for k in ("marker_named", "marker_unnamed")])  # fmt: skip
    md += rows(["Model", "Condition", f"Named ({len(named)})", f"Not named ({unnamed_n})"], body)

    md += [
        "## 5. Word list derived from the benchmark",
        "",
        f"Words that the {', '.join(DERIVE_FROM)} versions use far more often than the "
        "originals (same abstracts, so topic words cancel out): in at least 5 % of the AI "
        "texts, at least twice as often as in the originals, and favoured by at least 3 "
        "models (all, if fewer). Words that occur verbatim in the prompts are excluded; "
        "inflected forms of the named words (e.g. *enhancing*) can still appear and are "
        "flagged in the CSV column `named_in_prompt`. "
        f"{len(derived)} words; {int(derived.in_v0_list.sum())} of them are already covered "
        f"by the fixed list. Full list: `reports/{markers_csv.name}`.",
        "",
    ]
    if len(models) < 3:
        md += ["**Only " + str(len(models)) + " model(s) so far: this list is a placeholder, "
               "not a result.**", ""]  # fmt: skip
    md += rows(
        ["Word", "In originals", "In AI texts", "Ratio", "Models", "In fixed list"],
        [[r.word, f"{r.share_human:.0%}", f"{r.share_ai:.0%}", f"{r.ratio:.1f}", r.n_models,
          "yes" if r.in_v0_list else ""] for r in derived.head(30).itertuples()],
    )  # fmt: skip
    md += [
        "Rate of the derived words (per 1,000 words, original → AI), split into words the "
        "rewrite_avoid prompt names and the rest. For rewrite and generate this is in-sample "
        "(the list was learned from them); proofread and rewrite_avoid are out-of-sample.",
        "",
    ]
    body = []
    for c in CONDITIONS:
        g = out[out.condition == c]
        if g.empty:
            continue
        a, b = f_out.loc[g.index], f_orig.loc[g["orig_id"]]
        body.append([c] + [f"{num(b[k].mean())} → {num(a[k].mean())}"
                           for k in ("derived_named", "derived_unnamed")])  # fmt: skip
    md += rows(["Condition (all models)", "Named", "Not named"], body)

    report = ROOT / "reports" / "benchmark.md"
    report.write_text("\n".join(md))
    print(f"-> {report.relative_to(ROOT)}, {markers_csv.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

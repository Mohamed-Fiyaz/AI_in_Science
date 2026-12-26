"""Calibration: how many abstracts per year look AI-edited (links RQ2 to RQ1).

    .venv/bin/python scripts/calibrate.py

Needs scripts/benchmark_report.py (benchmark metrics + derived word list) and
scripts/compute_metrics.py (longitudinal metrics) to have run. Writes:
  reports/calibration.md                      score model, error rates, AI share per year
  reports/calibration_prevalence.csv          the yearly estimates (no texts)
  reports/figures/calibration_scores.png      score per benchmark condition
  reports/figures/calibration_prevalence.png  estimated AI share per year

Everything is fitted on the held-out benchmark only; the longitudinal papers are only
scored. Their pre-ChatGPT years (2020-2022) are therefore an independent check: the
estimate there should be close to zero. Abstracts only, because the benchmark has
abstracts only.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_report import prompt_texts  # noqa: E402

from aiscience.analysis.benchmark import combine_outputs, derive_markers  # noqa: E402
from aiscience.analysis.calibration import (  # noqa: E402
    bootstrap,
    fit_score_model,
    fit_standardiser,
    grouped_folds,
    rates,
    score,
    score_mixture_alpha,
    standardise,
    youden_threshold,
)
from aiscience.analysis.figures import DOMAIN_COLORS, INK, INK_2, clean_axes  # noqa: E402
from aiscience.analysis.markdown import num, rows  # noqa: E402
from aiscience.analysis.prevalence import fit_alpha, rogan_gladen  # noqa: E402
from aiscience.data.schema import CHATGPT_RELEASE  # noqa: E402
from aiscience.metrics import KEY_METRICS  # noqa: E402
from aiscience.metrics.statistical import tokenize, word_rate  # noqa: E402

#: The AI side of the score model: substantial AI editing. proofread changes too little
#: to be measurable, and rewrite_avoid is deliberately adversarial; both are only scored.
AI_CONDITIONS = ["rewrite", "generate"]
CONDITIONS = ["original", "proofread", "rewrite", "rewrite_avoid", "generate"]
DERIVED = "derived_marker_rate"
#: Metric sets: the main score and two variants that show what drives it.
FEATURE_SETS = {
    "all": [*KEY_METRICS, DERIVED],
    "no word lists": [m for m in KEY_METRICS if m != "marker_rate"],
    "word lists only": ["marker_rate", DERIVED],
}
LABELS = {**KEY_METRICS, DERIVED: "Benchmark-derived AI words per 1,000 words"}
DOMAINS = {"cs": "CS", "biomed": "Biomed"}
FOLDS = 5


def load_benchmark(args) -> pd.DataFrame:
    """Benchmark metrics (one row per text) with the text and its tokens attached."""
    bench = pd.read_parquet(ROOT / "data" / "processed" / "benchmark_metrics.parquet")
    corpus = pd.read_parquet(ROOT / "data" / "processed" / "benchmark_corpus.parquet")
    corpus = corpus[corpus["last_date"] < pd.Timestamp(CHATGPT_RELEASE)].set_index("id")
    files = sorted((ROOT / "data" / "interim" / "intervention").glob("benchmark-*.jsonl"))
    out = combine_outputs(pd.read_json(p, lines=True) for p in files)
    texts = dict(zip(out["orig_id"] + "|" + out["model"] + "|" + out["condition"], out["text"],
                     strict=True))  # fmt: skip
    texts.update(corpus["abstract"].to_dict())
    bench["text"] = bench["id"].map(texts)
    if bench["text"].isna().any():
        raise SystemExit("benchmark_metrics.parquet and the output files disagree: "
                         "rerun scripts/benchmark_report.py")  # fmt: skip
    bench["tokens"] = bench["text"].map(tokenize)
    return bench


def fold_word_list(train: pd.DataFrame, exclude: set[str]) -> set[str]:
    """The derived word list, re-learned on the training abstracts of one fold."""
    human = train.loc[train.condition == "original", "text"].tolist()
    ai = train[train.condition.isin(AI_CONDITIONS)]
    table = derive_markers(human, {m: g["text"].tolist() for m, g in ai.groupby("model")},
                           exclude=exclude)  # fmt: skip
    return set(table["word"])


def out_of_fold_scores(bench: pd.DataFrame, cols: list[str], exclude: set[str]) -> np.ndarray:
    """Score of every benchmark text from a model that never saw its abstract.

    In each fold the word list, the z-score reference and the regression are all
    fitted on the other folds, so the error rates below are honest.
    """
    folds = grouped_folds(bench["orig_id"].tolist(), k=FOLDS, seed=2026)
    oof = np.full(len(bench), np.nan)
    for f in range(FOLDS):
        test, train = folds == f, folds != f
        data = bench[cols].copy()
        if DERIVED in cols:
            words = fold_word_list(bench[train], exclude)
            data[DERIVED] = [word_rate(t, words) for t in bench["tokens"]]
        data["domain"] = bench["domain"]
        fit = train & bench.condition.isin(["original", *AI_CONDITIONS]).to_numpy()
        stats = fit_standardiser(data[train & (bench.condition == "original").to_numpy()], cols)
        model = fit_score_model(
            standardise(data[fit], cols, stats),
            bench.loc[fit, "condition"].ne("original").to_numpy(),
        )
        oof[test] = score(model, standardise(data[test], cols, stats))
    return oof


def final_model(bench: pd.DataFrame, cols: list[str]):
    """Score model on the whole benchmark, with the committed word list (as in RQ1)."""
    fit = bench.condition.isin(["original", *AI_CONDITIONS])
    stats = fit_standardiser(bench[bench.condition == "original"], cols)
    model = fit_score_model(
        standardise(bench[fit], cols, stats), bench.loc[fit, "condition"].ne("original").to_numpy()
    )
    return model, stats


def estimate(papers: pd.DataFrame, s: np.ndarray, human: np.ndarray, ai: np.ndarray,
             threshold: float, spec: float, sens: float, ci: bool) -> pd.DataFrame:  # fmt: skip
    """Per domain and year: share above the threshold, corrected, and the mixture alpha."""
    out = []
    for (dom, year), idx in papers.groupby(["domain", "year"]).indices.items():
        x = s[idx]

        def corrected(v):
            return rogan_gladen(float((v >= threshold).mean()), sens, spec)

        row = {"domain": dom, "year": int(year), "n": len(x), "mean_score": x.mean(),
               "apparent": (x >= threshold).mean(), "corrected": corrected(x),
               "alpha": score_mixture_alpha(x, human, ai)}  # fmt: skip
        if ci:
            row["corrected_lo"], row["corrected_hi"] = bootstrap(x, corrected)
            row["alpha_lo"], row["alpha_hi"] = bootstrap(
                x, lambda v: score_mixture_alpha(v, human, ai)
            )
        out.append(row)
    return pd.DataFrame(out)


def pct(v: float) -> str:
    return "–" if pd.isna(v) else f"{100 * v:.0f} %"


def pct_ci(v: float, lo: float, hi: float) -> str:
    return f"{pct(v)} [{100 * lo:.0f}, {100 * hi:.0f}]"


def fig_scores(bench: pd.DataFrame, oof: np.ndarray, threshold: float, path: Path) -> None:
    """Out-of-fold score per condition: every text a dot, the median a bar."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    rng = np.random.default_rng(0)
    for x, cond in enumerate(CONDITIONS):
        s = oof[(bench.condition == cond).to_numpy()]
        ax.scatter(x + rng.uniform(-0.28, 0.28, len(s)), s, s=8, color=INK_2, alpha=0.35,
                   linewidths=0)  # fmt: skip
        ax.plot([x - 0.32, x + 0.32], [np.median(s)] * 2, color=INK, linewidth=2.5)
    ax.axhline(threshold, color=INK, linewidth=1.2, linestyle="--")
    ax.annotate("threshold", xy=(1, threshold), xycoords=("axes fraction", "data"),
                xytext=(-2, 3), textcoords="offset points", ha="right", va="bottom",
                fontsize=8, color=INK_2)  # fmt: skip
    ax.set_xticks(range(len(CONDITIONS)), [c.replace("_", " ") for c in CONDITIONS])
    ax.set_ylabel("Score (log-odds of AI-edited)", color=INK_2, fontsize=9)
    clean_axes(ax)
    n = (bench.condition == "original").sum()
    fig.suptitle(f"AI score of the benchmark texts, out-of-fold (n = {n} abstracts; "
                 "AI conditions: 4 models each; bar = median)", x=0.01, ha="left",
                 fontsize=11, color=INK)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_prevalence(est: pd.DataFrame, path: Path) -> None:
    """Estimated AI share per year: mixture estimate and corrected threshold rate."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    panels = {"alpha": "Mixture estimate (score distributions)",
              "corrected": "Share above the threshold, corrected (Rogan–Gladen)"}  # fmt: skip
    years = sorted(est.year.unique())
    for ax, (key, title) in zip(axes, panels.items(), strict=True):
        for dom, color in DOMAIN_COLORS.items():
            e = est[est.domain == dom].sort_values("year")
            ax.fill_between(e.year, 100 * e[f"{key}_lo"], 100 * e[f"{key}_hi"], color=color,
                            alpha=0.18, linewidth=0)  # fmt: skip
            ax.plot(e.year, 100 * e[key], color=color, linewidth=2, marker="o", markersize=5,
                    label=DOMAINS[dom])  # fmt: skip
        ax.axvline(2022.5, color=INK_2, linewidth=1, linestyle="--", zorder=1)
        ax.set_xticks(years)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        clean_axes(ax)
    axes[0].set_ylabel("Abstracts that look AI-edited (%)", color=INK_2, fontsize=9)
    axes[0].set_ylim(bottom=0)
    axes[0].annotate("ChatGPT", xy=(2022.5, 1), xycoords=("data", "axes fraction"),
                     xytext=(-3, -2), textcoords="offset points", fontsize=8, color=INK_2,
                     va="top", ha="right")  # fmt: skip
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2,
               frameon=False, fontsize=9)  # fmt: skip
    n = est.n.min()
    fig.suptitle(f"Estimated share of AI-edited abstracts (band = 95% CI, n ≥ {n} per "
                 "domain and year)", x=0.01, ha="left", fontsize=12, color=INK)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default="main")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "intervention_main.yaml")
    args = parser.parse_args()

    bench = load_benchmark(args)
    cfg = yaml.safe_load(args.config.read_text())
    exclude = {w for t in prompt_texts(cfg) for w in tokenize(t)}
    long = pd.read_parquet(ROOT / "data" / "processed" / f"{args.corpus}_metrics.parquet")
    papers = long[long.level == "abstract"].reset_index(drop=True)
    if DERIVED not in papers:
        raise SystemExit("No derived_marker_rate: run benchmark_report.py, then compute_metrics.py")
    is_orig = (bench.condition == "original").to_numpy()
    is_ai = bench.condition.isin(AI_CONDITIONS).to_numpy()

    results, summary = {}, {}
    for name, cols in FEATURE_SETS.items():
        print(f"score '{name}': {len(cols)} metrics, {FOLDS}-fold cross-validation")
        oof = out_of_fold_scores(bench, cols, exclude)
        human, ai = oof[is_orig], oof[is_ai]
        threshold = youden_threshold(human, ai)
        spec, sens = rates(human, ai, threshold)
        model, stats = final_model(bench, cols)
        s = score(model, standardise(papers, cols, stats))
        results[name] = estimate(papers, s, human, ai, threshold, spec, sens, ci=name == "all")
        summary[name] = {"oof": oof, "threshold": threshold, "spec": spec, "sens": sens,
                         "auc": roc_auc_score(np.r_[np.zeros(len(human)), np.ones(len(ai))],
                                              np.r_[human, ai]),
                         "coef": dict(zip(cols, model.coef_[0], strict=True))}  # fmt: skip

    # Cross-check with a different estimator: Liang et al.'s word-occurrence mixture,
    # on the committed derived word list (no score model involved).
    corpus = pd.read_parquet(ROOT / "data" / "processed" / f"{args.corpus}_corpus.parquet")
    abstracts = corpus.set_index("id")["abstract"]
    vocab = pd.read_csv(ROOT / "reports" / "benchmark_markers.csv")["word"].tolist()
    human_txt = bench.loc[is_orig, "text"].tolist()
    ai_txt = bench.loc[is_ai, "text"].tolist()
    words = {(d, int(y)): fit_alpha(human_txt, ai_txt, abstracts.loc[g.id].tolist(), vocab)
             for (d, y), g in papers.groupby(["domain", "year"])}  # fmt: skip

    est = results["all"]
    est["alpha_words"] = [words[(r.domain, r.year)] for r in est.itertuples()]
    for name in FEATURE_SETS:
        if name != "all":
            est[f"alpha ({name})"] = results[name]["alpha"].to_numpy()
    est.round(4).to_csv(ROOT / "reports" / "calibration_prevalence.csv", index=False)

    figs = ROOT / "reports" / "figures"
    main = summary["all"]
    fig_scores(bench, main["oof"], main["threshold"], figs / "calibration_scores.png")
    fig_prevalence(est, figs / "calibration_prevalence.png")
    write_report(bench, est, summary, papers, is_orig)


def write_report(bench, est, summary, papers, is_orig) -> None:
    main = summary["all"]
    years = sorted(est.year.unique())
    md = [
        "# Calibration: how many abstracts look AI-edited?",
        "",
        f"Generated by `scripts/calibrate.py` on {date.today():%d.%m.%Y}. Links RQ2 (benchmark) "
        "to RQ1 (papers over time). Abstracts only, because the benchmark has abstracts only.",
        "",
        "**What it does, in three steps.** (1) Each metric is turned into a *z-score*: how many "
        "standard deviations a text lies from human abstracts of its domain (the benchmark "
        "originals, written before ChatGPT). (2) A logistic regression on the benchmark learns "
        "to tell original abstracts from their AI rewrites and AI-generated versions; its output "
        "is one *AI score* per text. (3) The score is computed for every paper of the "
        "longitudinal corpus, and the share of papers per year that look AI-edited is estimated "
        "from the score distribution. Nothing is fitted on the longitudinal papers, so their "
        "pre-ChatGPT years (2020–2022) are an independent check: the estimate there should be "
        "close to 0.",
        "",
        "## 1. The score model",
        "",
        "Weights of the logistic regression (fitted on all benchmark abstracts). A weight is the "
        "change in log-odds of *AI-edited* per standard deviation of the metric; the sign says "
        "in which direction AI editing moves it. The metrics are correlated (e.g. reading grade "
        "and sentence length), so in a score with many metrics one weight can take the opposite "
        "sign of the metric's own effect: it then corrects for another metric. The *no word "
        "lists* column shows the style metrics' own directions; the per-metric effects in real "
        "units are in `reports/benchmark.md`.",
        "",
    ]
    md += rows(["Metric", *FEATURE_SETS],
               [[LABELS[m], *(num(summary[n]["coef"][m]) if m in summary[n]["coef"] else "–"
                              for n in FEATURE_SETS)]
                for m in FEATURE_SETS["all"]])  # fmt: skip
    md += [
        "",
        f"**How well it separates** (out-of-fold: {FOLDS}-fold cross-validation, the versions of "
        "one abstract always in the same fold, the word list re-learned in each fold). AUC = "
        "probability that a random AI text scores higher than a random original (0.5 = chance, "
        "1 = perfect). Threshold = the cut-off with the best detection rate minus false-positive "
        "rate.",
        "",
    ]
    md += rows(["Score", "AUC", "False positives (originals)", "Detected (rewrite + generate)"],
               [[n, f"{s['auc']:.2f}", pct(1 - s["spec"]), pct(s["sens"])]
                for n, s in summary.items()])  # fmt: skip
    oof, t = main["oof"], main["threshold"]
    md += ["", "Detection rate per model and condition (main score, out-of-fold):", ""]
    models = sorted(bench.loc[~is_orig, "model"].unique())
    md += rows(["Condition", *(m.split("/")[-1] for m in models)],
               [[c, *(pct((oof[((bench.condition == c) & (bench.model == m)).to_numpy()] >= t)
                          .mean()) for m in models)]
                for c in CONDITIONS[1:]])  # fmt: skip
    md += [
        "",
        "![Scores per condition](figures/calibration_scores.png)",
        "",
        "## 2. Estimated share of AI-edited abstracts per year",
        "",
        "Two estimates from the same score. **Mixture**: the share α that best explains a year's "
        "score distribution as a blend of the human and the AI distribution from the benchmark "
        "(Liang et al. 2024, applied to the score). **Corrected**: the share of papers above the "
        "threshold, corrected for the false positives and missed detections measured on the "
        "benchmark (Rogan–Gladen). 95 % bootstrap CIs over the papers of each year.",
        "",
    ]
    md += rows(["Domain", "Year", "n", "Mean score", "Above threshold", "Corrected [95% CI]",
                "Mixture α [95% CI]"],
               [[DOMAINS[r.domain], r.year, r.n, num(r.mean_score), pct(r.apparent),
                 pct_ci(r.corrected, r.corrected_lo, r.corrected_hi),
                 pct_ci(r.alpha, r.alpha_lo, r.alpha_hi)]
                for r in est.sort_values(["domain", "year"]).itertuples()])  # fmt: skip
    md += ["", "![AI share per year](figures/calibration_prevalence.png)", "",
           "## 3. Robustness: what drives the estimate?", "",
           "Mixture α per year with the variant scores, and with a different estimator: Liang et "
           "al.'s word-occurrence mixture on the derived word list (no score model).",
           ""]  # fmt: skip
    variants = ["alpha", *(f"alpha ({n})" for n in FEATURE_SETS if n != "all"), "alpha_words"]
    names = ["Main score", *(f"Score: {n}" for n in FEATURE_SETS if n != "all"), "Word mixture"]
    wide = est.set_index(["domain", "year"])
    md += rows(["Estimate", "Domain", *years],
               [[lab, DOMAINS[d], *(pct(wide.loc[(d, y), v]) for y in years)]
                for v, lab in zip(variants, names, strict=True) for d in DOMAINS])  # fmt: skip
    md += [
        "",
        "## 4. How to read the estimate",
        "",
        "- α is the share of abstracts whose metrics look like a **substantial AI rewrite or an "
        "AI-generated abstract by current open models**. Proofreading leaves no measurable trace "
        "(see the detection table), so the estimate is a lower bound on *any* AI use.",
        "- The AI side comes from four 2025/26 open models. Authors used other models (often "
        "ChatGPT), whose style differs; a mismatch shifts the estimate in either direction.",
        "- Values in 2020–2022 are the false-positive check. Values clearly above 0 there would "
        "mean the score also reacts to changes that have nothing to do with AI.",
        "- The score without word lists separates worst (see the AUC) and gives the highest "
        "estimates after 2024. With overlapping distributions, any drift of the human writing "
        "style is attributed to AI, so that variant overestimates; it shows that the style "
        "metrics rise too, not how much.",
        "- Estimates are per corpus and year, never per paper.",
    ]
    (ROOT / "reports" / "calibration.md").write_text("\n".join(md), encoding="utf-8")
    print("-> reports/calibration.md, reports/calibration_prevalence.csv, "
          "reports/figures/calibration_*.png")  # fmt: skip


if __name__ == "__main__":
    main()

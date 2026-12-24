"""Apply the AI-intervention conditions to pre-ChatGPT abstracts of a corpus.

    .venv/bin/python scripts/run_intervention.py --corpus pilot   # all pre-ChatGPT abstracts
    .venv/bin/python scripts/run_intervention.py --corpus pilot --per-domain 2
    .venv/bin/python scripts/run_intervention.py --corpus benchmark \
        --config configs/intervention_main.yaml --only vllm --model Qwen/Qwen3.8-27B
    .venv/bin/python scripts/run_intervention.py --list-gemini-models
    .venv/bin/python scripts/run_intervention.py --list-groq-models

Needs in .env, depending on the providers in the config: GROQ_API_KEY, GEMINI_API_KEY (both
free), VLLM_BASE_URL (self-hosted server, e.g. http://localhost:8000/v1). Outputs are appended to
data/interim/intervention/<corpus>.jsonl; re-running only fills in what is missing.
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from aiscience.data.schema import CHATGPT_RELEASE
from aiscience.intervention import providers, runner

ROOT = Path(__file__).resolve().parents[1]
KEYS = {"groq": "GROQ_API_KEY", "google": "GEMINI_API_KEY", "vllm": "VLLM_BASE_URL"}


def select_base(corpus: pd.DataFrame, per_domain: int | None, seed: int) -> pd.DataFrame:
    """Pre-ChatGPT abstracts (certainly human-written), deterministically.

    ``per_domain=None`` takes all of them; a number takes a random, domain-balanced
    subset (useful when a model's free tier allows only a few requests per day).
    """
    human = corpus[corpus["last_date"] < pd.Timestamp(CHATGPT_RELEASE)]
    shuffled = human.sort_values("id").sample(frac=1, random_state=seed)
    if per_domain is not None:
        shuffled = shuffled.groupby("domain").head(per_domain)
    return shuffled.sort_values(["domain", "id"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default="pilot")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "intervention.yaml")
    parser.add_argument(
        "--per-domain",
        type=int,
        default=None,
        help="random subset per domain (default: all pre-ChatGPT abstracts)",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--only", choices=sorted(KEYS), help="run a single provider")
    parser.add_argument("--model", help="run a single model (its name in the config)")
    parser.add_argument(
        "--out", type=Path, help="output file (default: data/interim/intervention/<corpus>.jsonl)"
    )
    parser.add_argument("--list-gemini-models", action="store_true")
    parser.add_argument("--list-groq-models", action="store_true")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")

    if args.list_gemini_models:
        print("\n".join(providers.list_gemini_models()))
        return
    if args.list_groq_models:
        print("\n".join(providers.list_groq_models()))
        return

    cfg = runner.load_config(args.config)
    if args.only:
        cfg["models"] = [m for m in cfg["models"] if m["provider"] == args.only]
    if args.model:
        cfg["models"] = [m for m in cfg["models"] if m["model"] == args.model]
    if not cfg["models"]:
        sys.exit("No model in the config matches --only/--model")
    missing = {KEYS[m["provider"]] for m in cfg["models"]} - set(os.environ)
    if missing:
        sys.exit(f"Missing in .env: {', '.join(sorted(missing))} (or use --only)")

    corpus = pd.read_parquet(ROOT / "data" / "processed" / f"{args.corpus}_corpus.parquet")
    base = select_base(corpus, args.per_domain, args.seed)
    print(f"{len(base)} base abstracts: {', '.join(base['id'])}")

    out = args.out or ROOT / "data" / "interim" / "intervention" / f"{args.corpus}.jsonl"
    df = runner.run(base, cfg, out)
    # The output file may also hold outputs for abstracts no longer in the corpus
    # (e.g. after a re-sample); progress counts only the current base abstracts.
    df = df[df["orig_id"].isin(base["id"])]
    print(f"\nOutputs for the {len(base)} base abstracts -> {out}")
    table = df.groupby(["model", "condition"]).size().unstack(fill_value=0)
    n_cond = df.groupby(["model", "orig_id"])["condition"].nunique()
    done = (n_cond == df["condition"].nunique()).groupby("model").sum()
    table["abstracts done"] = [f"{done.get(m, 0)}/{len(base)}" for m in table.index]
    print(table.to_string())


if __name__ == "__main__":
    main()

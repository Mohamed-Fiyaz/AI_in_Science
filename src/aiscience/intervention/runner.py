"""Run the AI-intervention conditions over a set of human abstracts.

Outputs are appended to a JSONL file, one record per (abstract, condition, model).
Re-running skips records that already succeeded, so an interrupted or partially
failed run can simply be started again without paying twice.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from .providers import PROVIDERS

CONDITIONS = ("proofread", "rewrite", "generate")


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def prompt_id(template: str) -> str:
    """Short content hash of a prompt template, stored with every output."""
    return hashlib.sha256(template.encode()).hexdigest()[:10]


def _done_keys(out_path: Path) -> set[tuple[str, str, str]]:
    if not out_path.exists():
        return set()
    keys = set()
    for line in out_path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("text") and not rec.get("error"):
            keys.add((rec["orig_id"], rec["condition"], rec["model"]))
    return keys


# Stop a model for this run after this many failures in a row (e.g. the provider
# answers "503 overloaded" for a while). The failed records are retried next run.
MAX_CONSECUTIVE_FAILURES = 3


def is_daily_quota_error(exc: Exception) -> bool:
    """True if a provider refused because a *daily* free-tier quota is used up.

    Further calls to that model would fail until the quota resets, so the runner
    stops the model and the next run resumes it. Per-minute limits are not
    matched here; the providers' own retries handle those.
    """
    msg = str(exc)
    return "RESOURCE_EXHAUSTED" in msg and "PerDay" in msg


#: How a domain is named inside prompts (``{field}``).
FIELD_NAMES = {"cs": "computer science", "biomed": "biomedical"}


def _stable_hash(*parts: str) -> int:
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:12], 16)


def choose_template(templates: str | list[str], orig_id: str, condition: str) -> tuple[int, str]:
    """Pick the prompt variant for one abstract: ``(variant index, template)``.

    A condition may list several phrasings of the same request, because results
    from one fixed prompt may reflect that prompt's quirks rather than the
    condition (Kobak et al. 2025; Geng & Trotta 2025). The variant is a stable
    hash of abstract and condition, so it is spread evenly, never changes between
    runs, and is the same for every model (models stay comparable).
    """
    if isinstance(templates, str):
        return 0, templates
    i = _stable_hash(orig_id, condition) % len(templates)
    return i, templates[i]


def run_one(row: pd.Series, condition: str, model_cfg: dict, cfg: dict, call: Callable) -> dict:
    """Apply one condition to one abstract with one model; return the output record."""
    system = cfg["system"]
    templates = cfg["conditions"]
    variant, template = choose_template(templates[condition], row["id"], condition)
    context = {
        "abstract": row["abstract"],
        "title": row.get("title", ""),
        "field": FIELD_NAMES.get(row.get("domain", ""), "scientific"),
        "n_words": len(row["abstract"].split()),
    }
    record = {
        "orig_id": row["id"],
        "condition": condition,
        "provider": model_cfg["provider"],
        "model": model_cfg["model"],
        "effort": model_cfg.get("effort"),
        "sampling": "provider default",
        "prompt_id": prompt_id(template),
        "prompt_variant": variant,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    effort = model_cfg.get("effort")
    if condition == "generate":
        _, facts_template = choose_template(templates["extract_facts"], row["id"], "extract_facts")
        facts = call(model_cfg["model"], system, facts_template.format(**context), effort)
        record["facts"] = facts["text"]
        record["facts_prompt_id"] = prompt_id(facts_template)
        context["facts"] = facts["text"]
    prompt = template.format(**context)
    result = call(model_cfg["model"], system, prompt, effort)
    if (cleaned := clean_output(result["text"])) != result["text"]:
        result = result | {"text": cleaned, "text_raw": result["text"]}
    return record | result


_PREAMBLE = re.compile(
    r"^\s*(?:(?:here is|here's|sure)[^\n]*:\s*\n|\**\s*#*\s*abstract\s*\**\s*:?\s*\**\s*\n)",
    re.IGNORECASE,
)
_TAGS = re.compile(r"</?abstract>", re.IGNORECASE)


def clean_output(text: str) -> str:
    """Strip what a model wraps around the requested text despite the instructions:
    a leading "Abstract:" label or "Here is ...:" line, <abstract> tags, and quotes
    around the whole text. The raw answer is kept in ``text_raw`` when it differs."""
    out = _TAGS.sub("", _PREAMBLE.sub("", text)).strip()
    if len(out) > 1 and out[0] == out[-1] == '"':
        out = out[1:-1].strip()
    return out


def conditions_of(cfg: dict) -> tuple[str, ...]:
    """Conditions to run: ``run_conditions`` from the config, else the three standard ones."""
    return tuple(cfg.get("run_conditions", CONDITIONS))


def model_subset(abstracts: pd.DataFrame, max_per_domain: int | None) -> pd.DataFrame:
    """At most ``max_per_domain`` abstracts per domain, chosen by a stable hash of the ID.

    For models whose free tier allows only a few requests per day (Gemini). The
    subset is pseudo-random but fixed, so every run continues the same abstracts.
    """
    if max_per_domain is None or "domain" not in abstracts:
        return abstracts
    order = abstracts["id"].map(lambda i: _stable_hash(i))
    picked = abstracts.assign(_o=order).sort_values("_o").groupby("domain").head(max_per_domain)
    return abstracts.loc[abstracts.index.isin(picked.index)]


def run(
    abstracts: pd.DataFrame,
    cfg: dict,
    out_path: Path,
    conditions: tuple[str, ...] | None = None,
    providers: dict[str, Callable] = PROVIDERS,
    log: Callable[[str], None] = print,
) -> pd.DataFrame:
    """Run every condition × model over ``abstracts`` (columns id, title, abstract)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _done_keys(out_path)
    conditions = conditions or conditions_of(cfg)
    for model_cfg in cfg["models"]:
        call = providers[model_cfg["provider"]]
        # Free tiers allow only a few requests per minute; one "call" may be 2 requests.
        interval = float(model_cfg.get("min_interval_s", 0))
        stop, failures = None, 0
        for _, row in model_subset(abstracts, model_cfg.get("max_per_domain")).iterrows():
            for condition in conditions:
                key = (row["id"], condition, model_cfg["model"])
                if key in done or stop:
                    continue
                if interval:
                    time.sleep(interval * (2 if condition == "generate" else 1))
                started = time.monotonic()
                try:
                    record = run_one(row, condition, model_cfg, cfg, call)
                    failures = 0
                except Exception as exc:  # keep going; the failed record is retried next run
                    failures += 1
                    if is_daily_quota_error(exc):
                        stop = "daily quota used up"
                    elif failures >= MAX_CONSECUTIVE_FAILURES:
                        stop = f"{failures} failures in a row (provider unavailable?)"
                    record = {
                        "orig_id": row["id"],
                        "condition": condition,
                        "model": model_cfg["model"],
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                status = record.get("error") or record.get("stop_reason")
                took = time.monotonic() - started
                name = model_cfg["model"]
                log(f"{name:<22} {condition:<13} {row['id']:<22} {took:5.0f}s  {status}")
                if stop:
                    log(f"{model_cfg['model']}: stopped, {stop}; re-run later to continue")
    return load_outputs(out_path)


def load_outputs(out_path: Path) -> pd.DataFrame:
    """Latest successful record per (abstract, condition, model)."""
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    df = pd.DataFrame(rows)
    if "error" in df:
        df = df[df["error"].isna()]
    if "text" not in df:  # every call so far failed
        return pd.DataFrame(columns=["orig_id", "condition", "model", "text"])
    df = df[df["text"].fillna("").str.len() > 0]
    return df.drop_duplicates(["orig_id", "condition", "model"], keep="last").reset_index(drop=True)

from pathlib import Path

import pandas as pd

from aiscience.intervention import runner

CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "intervention.yaml"


def fake_call(model, system, prompt, effort=None):
    return {
        "text": f"[{model}] " + prompt.splitlines()[0],
        "model_version": f"{model}-2026",
        "stop_reason": "end_turn",
        "input_tokens": 10,
        "output_tokens": 5,
        "request_id": "req_test",
    }


ABSTRACTS = pd.DataFrame(
    [{"id": "arxiv:1", "title": "A title", "abstract": "We study things. It works well."}]
)


def no_throttle(cfg):
    for m in cfg["models"]:
        m["min_interval_s"] = 0
    return cfg


def test_config_has_all_conditions():
    cfg = runner.load_config(CFG_PATH)
    assert set(runner.CONDITIONS) | {"extract_facts"} <= set(cfg["conditions"])
    assert {m["provider"] for m in cfg["models"]} == {"groq", "google"}


def test_run_writes_provenance_and_resumes(tmp_path):
    cfg = no_throttle(runner.load_config(CFG_PATH))
    providers = {"groq": fake_call, "google": fake_call}
    out = tmp_path / "out.jsonl"

    df = runner.run(ABSTRACTS, cfg, out, providers=providers, log=lambda _: None)
    assert len(df) == 3 * len(cfg["models"])
    gen = df[df.condition == "generate"].iloc[0]
    assert gen["facts"] and gen["facts_prompt_id"]
    assert {"prompt_id", "model_version", "timestamp", "effort"} <= set(df.columns)

    n_lines = len(out.read_text().splitlines())
    runner.run(ABSTRACTS, cfg, out, providers=providers, log=lambda _: None)
    assert len(out.read_text().splitlines()) == n_lines  # nothing re-run


def test_failed_calls_are_retried(tmp_path):
    cfg = no_throttle(runner.load_config(CFG_PATH))
    out = tmp_path / "out.jsonl"

    def boom(*args, **kwargs):
        raise RuntimeError("rate limited")

    runner.run(ABSTRACTS, cfg, out, providers={"groq": boom, "google": boom}, log=lambda _: None)
    df = runner.run(
        ABSTRACTS, cfg, out, providers={"groq": fake_call, "google": fake_call},
        log=lambda _: None,
    )  # fmt: skip
    assert len(df) == 3 * len(cfg["models"])


def test_groq_strips_inline_reasoning():
    from aiscience.intervention.providers import _THINK_RE

    assert _THINK_RE.sub("", "<think>plan\nsteps</think>\nThe abstract.").strip() == "The abstract."


def test_run_stops_a_model_when_its_daily_quota_is_used_up(tmp_path):
    calls = []

    def quota_provider(model, system, prompt, effort=None):
        calls.append(prompt)
        raise RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel")

    cfg = runner.load_config(CFG_PATH)
    cfg["models"] = [{"provider": "fake", "model": "m"}]
    out = tmp_path / "o.jsonl"
    runner.run(ABSTRACTS, cfg, out, providers={"fake": quota_provider}, log=lambda _: None)
    assert len(calls) == 1  # no further calls after the daily quota error
    assert runner.is_daily_quota_error(RuntimeError("RESOURCE_EXHAUSTED ...PerDay..."))
    assert not runner.is_daily_quota_error(RuntimeError("429 PerMinute"))


def test_run_stops_a_model_after_repeated_failures(tmp_path):
    calls = []

    def overloaded(model, system, prompt, effort=None):
        calls.append(prompt)
        raise RuntimeError("503 UNAVAILABLE")

    two = pd.concat([ABSTRACTS, ABSTRACTS.assign(id="arxiv:2")], ignore_index=True)
    cfg = runner.load_config(CFG_PATH)
    cfg["models"] = [{"provider": "fake", "model": "m"}]
    runner.run(two, cfg, tmp_path / "o.jsonl", providers={"fake": overloaded}, log=lambda _: None)
    assert len(calls) == runner.MAX_CONSECUTIVE_FAILURES  # not all 6 conditions

from pathlib import Path

import pandas as pd
import pytest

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


MAIN_CFG_PATH = CFG_PATH.with_name("intervention_main.yaml")


def test_main_config_runs_all_conditions_with_variants(tmp_path):
    cfg = no_throttle(runner.load_config(MAIN_CFG_PATH))
    conditions = runner.conditions_of(cfg)
    assert "rewrite_avoid" in conditions
    abstracts = ABSTRACTS.assign(domain="cs")
    df = runner.run(
        abstracts, cfg, tmp_path / "o.jsonl",
        providers={"groq": fake_call, "google": fake_call, "vllm": fake_call},
        log=lambda _: None,
    )  # fmt: skip
    assert len(df) == len(conditions) * len(cfg["models"])
    assert "prompt_variant" in df
    # the variant depends on the abstract and condition only, so every model gets the same one
    assert df.groupby("condition")["prompt_variant"].nunique().max() == 1


def test_choose_template_is_stable_and_spread():
    variants = ["a", "b", "c"]
    picks = [runner.choose_template(variants, f"arxiv:{i}", "rewrite")[0] for i in range(300)]
    assert picks == [
        runner.choose_template(variants, f"arxiv:{i}", "rewrite")[0] for i in range(300)
    ]
    assert all(60 < picks.count(k) < 140 for k in range(3))
    assert runner.choose_template("only", "arxiv:1", "rewrite") == (0, "only")


def test_model_subset_takes_a_fixed_number_per_domain():
    df = pd.DataFrame({"id": [f"x:{i}" for i in range(40)], "domain": ["cs", "biomed"] * 20})
    sub = runner.model_subset(df, 5)
    assert sub["domain"].value_counts().to_dict() == {"cs": 5, "biomed": 5}
    assert sub.equals(runner.model_subset(df, 5))
    assert runner.model_subset(df, None) is df


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("Abstract:\nWe study X.", "We study X."),
        ("**Abstract**\nWe study X.", "We study X."),
        ("Here is the revised abstract:\nWe study X.", "We study X."),
        ("<abstract>\nWe study X.\n</abstract>", "We study X."),
        ('"We study X."', "We study X."),
        ("We study abstract: algebra.", "We study abstract: algebra."),
    ],
)
def test_clean_output(raw, clean):
    assert runner.clean_output(raw) == clean


def test_vllm_provider_parses_an_openai_style_answer(monkeypatch):
    from aiscience.intervention import providers

    sent = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "id": "r1",
                "model": "org/model",
                "choices": [
                    {"message": {"content": "plan</think>\nText."}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            }

    def post(url, **kwargs):
        sent.update(url=url, **kwargs)
        return Response()

    monkeypatch.setenv("VLLM_BASE_URL", "http://localhost:8000/v1/")
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.setattr(providers.requests, "post", post)
    out = providers.call_vllm("org/model", "sys", "hello")
    assert sent["url"] == "http://localhost:8000/v1/chat/completions"
    assert "temperature" not in sent["json"] and sent["headers"] == {}
    assert (out["text"], out["model_version"], out["output_tokens"]) == ("Text.", "org/model", 2)


def test_unfinished_reasoning_is_not_an_answer():
    from aiscience.intervention.providers import _strip_reasoning

    assert _strip_reasoning("<think>still thinking") == ""
    assert _strip_reasoning("<think>a</think> Done.") == "Done."


def test_vllm_effort_and_model_version(monkeypatch):
    from aiscience.intervention import providers

    sent = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            msg = {"message": {"content": "Text."}, "finish_reason": "stop"}
            return {"id": "r1", "model": "org/model", "choices": [msg]}

    monkeypatch.setenv("VLLM_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("VLLM_MODEL_VERSION", "org/model@abc123 (vLLM v0.35.0)")
    monkeypatch.setattr(providers.requests, "post", lambda url, **kw: sent.update(kw) or Response())
    out = providers.call_vllm("org/model", "sys", "hi", effort="none")
    assert sent["json"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in sent["json"]
    assert out["model_version"] == "org/model@abc123 (vLLM v0.35.0)"
    providers.call_vllm("org/model", "sys", "hi", effort="low")
    assert sent["json"]["reasoning_effort"] == "low"

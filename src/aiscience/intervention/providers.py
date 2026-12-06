"""Thin wrappers around the LLM APIs used in the benchmark.

Each call returns a plain dict with the generated text plus provenance (the model
version that actually answered, stop reason, token usage), so the runner can
store it without knowing which provider produced it.

No refusal fallback is configured on purpose: a fallback would silently answer
with a different model and mislabel the benchmark data. A refusal is recorded as
such and the output is left empty.
"""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _anthropic_client():
    import anthropic

    return anthropic.Anthropic()  # ANTHROPIC_API_KEY or an `ant auth login` profile


@lru_cache(maxsize=1)
def _google_client():
    from google import genai

    return genai.Client()  # GEMINI_API_KEY (or GOOGLE_API_KEY)


def call_anthropic(model: str, system: str, prompt: str, effort: str | None = None) -> dict:
    kwargs = {"output_config": {"effort": effort}} if effort else {}
    resp = _anthropic_client().messages.create(
        model=model,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        **kwargs,
    )
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    return {
        "text": text if resp.stop_reason != "refusal" else "",
        "model_version": resp.model,
        "stop_reason": resp.stop_reason,
        "input_tokens": resp.usage.input_tokens,
        "output_tokens": resp.usage.output_tokens,
        "request_id": resp._request_id,
    }


def call_google(model: str, system: str, prompt: str, effort: str | None = None) -> dict:
    from google.genai import types

    resp = _google_client().models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=system),
    )
    candidate = resp.candidates[0] if resp.candidates else None
    usage = resp.usage_metadata
    return {
        "text": (resp.text or "").strip(),
        "model_version": resp.model_version,
        "stop_reason": str(candidate.finish_reason) if candidate else "no_candidate",
        "input_tokens": usage.prompt_token_count if usage else None,
        "output_tokens": usage.candidates_token_count if usage else None,
        "request_id": resp.response_id,
    }


PROVIDERS = {"anthropic": call_anthropic, "google": call_google}


def list_gemini_models() -> list[str]:
    return [
        m.name
        for m in _google_client().models.list()
        if "generateContent" in (m.supported_actions or [])
    ]

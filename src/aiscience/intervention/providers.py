"""Thin wrappers around the LLM APIs used in the benchmark.

Each call returns a plain dict with the generated text plus provenance (the model
version that actually answered, stop reason, token usage), so the runner can
store it without knowing which provider produced it.

Groq (open-weight models) and Google AI Studio (Gemini) have free tiers; ``vllm`` talks
to a model served on our own GPUs. Calls are never routed to a different model on
failure: that would mislabel the benchmark data. Failures are recorded and retried on the next run.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache

import requests

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


@lru_cache(maxsize=1)
def _groq_client():
    from groq import Groq

    return Groq(max_retries=5)  # GROQ_API_KEY; retries back off on 429 rate limits


@lru_cache(maxsize=1)
def _google_client():
    from google import genai
    from google.genai import types

    # GEMINI_API_KEY (or GOOGLE_API_KEY). Time out a call after 3 minutes instead of
    # waiting indefinitely when the service is overloaded; the runner retries later.
    return genai.Client(http_options=types.HttpOptions(timeout=180_000))


def call_groq(model: str, system: str, prompt: str, effort: str | None = None) -> dict:
    """Open-weight models served by Groq (free tier). ``effort`` maps to reasoning_effort."""
    kwargs = {"reasoning_effort": effort, "include_reasoning": False} if effort else {}
    resp = _groq_client().chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        max_completion_tokens=8000,
        **kwargs,
    )
    choice = resp.choices[0]
    return {
        # Some reasoning models (e.g. Qwen) inline their reasoning in <think> tags.
        "text": _THINK_RE.sub("", choice.message.content or "").strip(),
        "model_version": resp.model,
        "stop_reason": choice.finish_reason,
        "input_tokens": resp.usage.prompt_tokens if resp.usage else None,
        "output_tokens": resp.usage.completion_tokens if resp.usage else None,
        "request_id": resp.id,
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


def _strip_reasoning(text: str) -> str:
    """Answer without the model's reasoning; "" if it never got past the reasoning.

    Some chat templates put the opening ``<think>`` in the prompt, so only the closing
    tag shows up in the output.
    """
    answer = text.rsplit("</think>", 1)[-1]
    return "" if "<think>" in answer else answer.strip()


def call_vllm(model: str, system: str, prompt: str, effort: str | None = None) -> dict:
    """A self-hosted model behind an OpenAI-compatible server (``vllm serve <model>``).

    VLLM_BASE_URL is the server address including ``/v1`` (e.g. http://localhost:8000/v1
    through an SSH tunnel); VLLM_API_KEY is needed only if the server was started with one.
    Sampling parameters are not sent, so the model's own recommended defaults apply.
    """
    key = os.environ.get("VLLM_API_KEY")
    resp = requests.post(
        os.environ["VLLM_BASE_URL"].rstrip("/") + "/chat/completions",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 8000,
            **({"reasoning_effort": effort} if effort else {}),
        },
        headers={"Authorization": f"Bearer {key}"} if key else {},
        timeout=600,
    )
    resp.raise_for_status()
    data = resp.json()
    choice, usage = data["choices"][0], data.get("usage") or {}
    return {
        "text": _strip_reasoning(choice["message"].get("content") or ""),
        "model_version": data.get("model"),
        "stop_reason": choice.get("finish_reason"),
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "request_id": data.get("id"),
    }


PROVIDERS = {"groq": call_groq, "google": call_google, "vllm": call_vllm}


def list_groq_models() -> list[str]:
    return sorted(m.id for m in _groq_client().models.list().data)


def list_gemini_models() -> list[str]:
    return [
        m.name
        for m in _google_client().models.list()
        if "generateContent" in (m.supported_actions or [])
    ]

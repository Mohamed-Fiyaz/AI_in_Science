"""Rate-limited HTTP GET with an on-disk cache.

Every response is stored under ``data/raw/<namespace>/`` keyed by a hash of the
URL and parameters, so re-running a collection script never hits the API again
and the raw data behind every corpus stays inspectable.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import requests

RAW_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"

_last_call: dict[str, float] = {}

#: Status codes worth retrying: rate limiting and temporary server errors.
RETRY_STATUS = (429, 500, 502, 503)


def _backoff(resp: requests.Response, min_interval: float, attempt: int) -> float:
    """Seconds to wait before retrying: the server's Retry-After if given, else
    exponential. 429 (too many requests) waits longer, at least 30 s, because
    arXiv answers sustained crawling with 429s that clear only after a pause."""
    retry_after = resp.headers.get("Retry-After", "")
    if retry_after.isdigit():
        return float(retry_after)
    wait = min_interval * 2 ** (attempt + 1)
    return max(wait, 30.0 * (attempt + 1)) if resp.status_code == 429 else wait


def cached_get(
    url: str,
    params: dict,
    namespace: str,
    min_interval: float,
    cache_dir: Path = RAW_DIR,
    timeout: float = 60.0,
    retries: int = 5,
    extra_params: dict | None = None,
    retry_status: tuple[int, ...] = RETRY_STATUS,
) -> str:
    """Return the response body for ``url?params``, from cache if available.

    ``min_interval`` is the minimum number of seconds between two live requests
    to the same ``namespace`` (arXiv asks for 3 s, NCBI for ~0.34 s).
    ``extra_params`` are sent but are not part of the cache key (API keys, contact
    details), so the cache is shared across users and never stores credentials.
    ``retry_status`` lists the HTTP codes that are retried before giving up.
    """
    key_src = json.dumps({"url": url, "params": params}, sort_keys=True)
    key = hashlib.sha256(key_src.encode()).hexdigest()[:24]
    path = cache_dir / namespace / f"{key}.txt"
    if path.exists():
        return path.read_text(encoding="utf-8")

    for attempt in range(retries):
        wait = _last_call.get(namespace, 0.0) + min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call[namespace] = time.monotonic()
        try:
            resp = requests.get(url, params={**params, **(extra_params or {})}, timeout=timeout)
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(min_interval * 2 ** (attempt + 1))
            continue
        if resp.status_code == 200:
            break
        if resp.status_code in retry_status and attempt < retries - 1:
            time.sleep(_backoff(resp, min_interval, attempt))
            continue
        resp.raise_for_status()

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(resp.text, encoding="utf-8")
    return resp.text

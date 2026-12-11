"""cached_get: caching and retry behaviour, offline (requests.get is replaced)."""

import pytest
import requests

from aiscience.data import http


class FakeResponse:
    def __init__(self, status: int, text: str = "ok"):
        self.status_code = status
        self.text = text
        self.headers = {}

    def raise_for_status(self):
        if self.status_code != 200:
            raise requests.HTTPError(f"{self.status_code}", response=self)


def _fake_get(statuses: list[int]):
    calls = []

    def get(url, params, timeout):
        calls.append(url)
        return FakeResponse(statuses[len(calls) - 1])

    return get, calls


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(http.time, "sleep", lambda s: None)


def test_retries_listed_status_then_caches(monkeypatch, tmp_path):
    get, calls = _fake_get([400, 200])
    monkeypatch.setattr(http.requests, "get", get)
    kw = dict(namespace="t", min_interval=0, cache_dir=tmp_path, retry_status=(400,))
    assert http.cached_get("https://x", {"a": 1}, **kw) == "ok"
    assert http.cached_get("https://x", {"a": 1}, **kw) == "ok"  # second call: cache
    assert len(calls) == 2


def test_unlisted_status_raises_without_retry(monkeypatch, tmp_path):
    get, calls = _fake_get([400, 200])
    monkeypatch.setattr(http.requests, "get", get)
    with pytest.raises(requests.HTTPError):
        http.cached_get("https://x", {}, namespace="t", min_interval=0, cache_dir=tmp_path)
    assert len(calls) == 1
    assert not any(tmp_path.rglob("*.txt"))  # errors are never cached

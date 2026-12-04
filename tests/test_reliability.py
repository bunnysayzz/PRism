"""Reliability + observability tests: webhook error classification, background-review
timeout, Sentry gating, and the /readyz provider probe."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import sys
from collections.abc import Callable
from types import ModuleType
from typing import Any

import pytest
from fastapi.testclient import TestClient

import prism.main as main_module
from prism.config import Settings
from prism.github.client import GitHubAPIError
from prism.logging import setup_logging
from prism.review.backends import BackendError

SECRET = "test-webhook-secret-for-reliability"
BODY = json.dumps(
    {
        "action": "opened",
        "installation": {"id": 424242},
        "repository": {"name": "myrepo", "owner": {"login": "myorg"}},
        "pull_request": {"number": 7},
    }
).encode()


def _sign(body: bytes, secret: str = SECRET) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def _headers(body: bytes) -> dict[str, str]:
    return {
        "X-Hub-Signature-256": _sign(body),
        "X-GitHub-Event": "pull_request",
    }


@pytest.fixture(autouse=True)
def _restore_logging() -> Any:
    """Some tests reconfigure structlog; restore the default JSON config after."""
    yield
    setup_logging(force=True)


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "github_app_id": 123456,
        "github_webhook_secret": SECRET,
        "github_private_key_path": "",
        "redis_url": None,  # no Redis: review runs as a background task
        "review_backend": "stub",
        "rate_limit_webhook_per_min": 30,
    }
    base.update(overrides)
    return Settings(**base)


def _settings_with_dsn(dsn: str) -> Settings:
    # config.py owns the sentry_dsn field; set it via __dict__ so this works
    # whether or not the field is already declared there (extra="ignore"
    # drops unknown constructor kwargs until then).
    settings = _settings()
    settings.__dict__["sentry_dsn"] = dsn
    return settings


def _client_with_review_error(
    monkeypatch: pytest.MonkeyPatch, error: Exception | None
) -> TestClient:
    """TestClient whose review_pr raises `error` (None = succeeds).

    The webhook now acks first and runs the review as a background task,
    so the failure shows up in /webhooks/stats, not in the response.
    TestClient awaits background tasks, so the counters are updated by
    the time the client call returns.
    """
    settings = _settings()
    monkeypatch.setattr(main_module, "get_settings", lambda: settings)

    async def _fake_review_pr(*args: Any, **kwargs: Any) -> dict[str, Any]:
        if error is not None:
            raise error
        return {"status": "ok"}

    monkeypatch.setattr(main_module, "review_pr", _fake_review_pr)
    main_module._buckets.clear()
    main_module._WEBHOOK_STATS.clear()
    return TestClient(main_module.create_app())


def _post_webhook(client: TestClient) -> Any:
    return client.post("/webhooks/github", content=BODY, headers=_headers(BODY))


def _failed_count() -> int:
    return main_module._WEBHOOK_STATS.get("failed", 0)


# ---------------------------------------------------------------------------
# Item 1: webhook error classification
#
# The response is always 200 {"status": "accepted"} now: GitHub gives a
# delivery 10 seconds and never retries a failed one, so the review runs
# after the ack. Classification surfaces in the stats counters instead.
# ---------------------------------------------------------------------------


def test_transient_backend_error_counts_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client_with_review_error(monkeypatch, BackendError("provider blew up"))
    resp = _post_webhook(client)
    assert resp.status_code == 200
    assert resp.json() == {"status": "accepted", "pr": 7}
    assert _failed_count() == 1


def test_github_api_error_422_not_counted_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client_with_review_error(monkeypatch, GitHubAPIError("unprocessable", status=422))
    resp = _post_webhook(client)
    assert resp.status_code == 200
    assert resp.json() == {"status": "accepted", "pr": 7}
    assert _failed_count() == 0


@pytest.mark.parametrize("status", [401, 403])
def test_auth_github_errors_count_failed(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    """401/403 from GitHub must NOT be absorbed silently.

    A token-mint failure (wrong private key, wrong App ID, suspended app)
    used to return 200, so GitHub marked the delivery successful and the
    review was silently lost with no trace anywhere. It now bumps the
    failed counter and logs the error type, so it shows up in
    /webhooks/stats.
    """
    client = _client_with_review_error(monkeypatch, GitHubAPIError("nope", status=status))
    resp = _post_webhook(client)
    assert resp.status_code == 200
    assert _failed_count() == 1


@pytest.mark.parametrize("status", [404])
def test_permanent_github_errors_not_counted_failed(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    client = _client_with_review_error(monkeypatch, GitHubAPIError("nope", status=status))
    resp = _post_webhook(client)
    assert resp.status_code == 200
    assert _failed_count() == 0


@pytest.mark.parametrize("status", [None, 429, 500, 502, 503])
def test_transient_github_errors_count_failed(
    monkeypatch: pytest.MonkeyPatch, status: int | None
) -> None:
    client = _client_with_review_error(monkeypatch, GitHubAPIError("retry me", status=status))
    resp = _post_webhook(client)
    assert resp.status_code == 200
    assert _failed_count() == 1


def test_timeout_error_counts_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client_with_review_error(monkeypatch, TimeoutError())
    resp = _post_webhook(client)
    assert resp.status_code == 200
    assert _failed_count() == 1


def test_unclassified_error_counts_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client_with_review_error(monkeypatch, ValueError("something weird"))
    resp = _post_webhook(client)
    assert resp.status_code == 200
    assert _failed_count() == 1


def test_classify_keeps_structured_log_line(monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    setup_logging(force=True)
    client = _client_with_review_error(monkeypatch, BackendError("provider blew up"))
    resp = _post_webhook(client)
    assert resp.status_code == 200
    out = capsys.readouterr().out
    assert "inline_review_failed" in out
    assert "BackendError" in out


# ---------------------------------------------------------------------------
# Item 2: background review bounded by asyncio.wait_for
# ---------------------------------------------------------------------------


def test_background_review_timeout_counts_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A review_pr that sleeps must trip the wait_for timeout in the task.

    The response is still 200 accepted: GitHub already got its ack. The
    timeout shows up in the failed counter instead.
    """
    settings = _settings()
    monkeypatch.setattr(main_module, "get_settings", lambda: settings)

    async def _slow_review_pr(*args: Any, **kwargs: Any) -> dict[str, Any]:
        await asyncio.sleep(1.0)  # longer than the patched wait_for budget
        return {"status": "ok"}

    monkeypatch.setattr(main_module, "review_pr", _slow_review_pr)
    main_module._buckets.clear()
    main_module._WEBHOOK_STATS.clear()

    real_wait_for: Callable[..., Any] = asyncio.wait_for

    async def _fast_wait_for(coro: Any, timeout: float) -> Any:
        del timeout  # the point of the test: force a small budget
        return await real_wait_for(coro, timeout=0.05)

    monkeypatch.setattr(asyncio, "wait_for", _fast_wait_for)
    client = TestClient(main_module.create_app())
    resp = _post_webhook(client)
    assert resp.status_code == 200
    assert resp.json() == {"status": "accepted", "pr": 7}
    assert _failed_count() == 1


def test_inline_review_timeout_is_fifty_seconds() -> None:
    assert main_module.INLINE_REVIEW_TIMEOUT_S == 50.0


# ---------------------------------------------------------------------------
# Item 11: sentry gating
# ---------------------------------------------------------------------------


def test_sentry_not_initialized_without_dsn() -> None:
    assert main_module._init_sentry(_settings()) is False


def test_sentry_initialized_with_dsn(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}
    fake = ModuleType("sentry_sdk")

    def _fake_init(**kwargs: Any) -> None:
        calls.update(kwargs)

    fake.init = _fake_init  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentry_sdk", fake)

    dsn = "https://user@example.ingest.sentry.io/123"
    assert main_module._init_sentry(_settings_with_dsn(dsn)) is True
    assert calls["dsn"] == dsn
    # sentry-sdk 2.x removed send_default_pii; PII is off by default.
    assert "send_default_pii" not in calls
    assert calls["traces_sample_rate"] == 0.0


def test_sentry_missing_package_does_not_crash(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    setup_logging(force=True)
    monkeypatch.setitem(sys.modules, "sentry_sdk", None)  # import -> ImportError
    assert (
        main_module._init_sentry(_settings_with_dsn("https://user@example.ingest.sentry.io/123"))
        is False
    )
    assert "sentry_sdk_not_installed" in capsys.readouterr().out


def test_sentry_dsn_never_logged(monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    setup_logging(force=True)
    dsn = "https://sentry-secret-token-xyz@o1.ingest.sentry.io/4242"
    fake = ModuleType("sentry_sdk")
    fake.init = lambda **kwargs: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentry_sdk", fake)
    assert main_module._init_sentry(_settings_with_dsn(dsn)) is True
    out = capsys.readouterr().out
    assert dsn not in out
    assert "sentry-secret-token-xyz" not in out


def test_create_app_survives_missing_sentry_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentry_sdk", None)
    monkeypatch.setattr(main_module, "get_settings", lambda: _settings_with_dsn("https://x@y/1"))
    app = main_module.create_app()  # must not raise
    assert app.title == "PRism"


# ---------------------------------------------------------------------------
# Item 11: /readyz provider probe
# ---------------------------------------------------------------------------


def _provider_env(monkeypatch: pytest.MonkeyPatch, base_url: str) -> None:
    monkeypatch.setenv(
        "PRISM_PROVIDERS",
        json.dumps(
            [
                {
                    "name": "p1",
                    "base_url": base_url,
                    "api_key": "sk-probe-secret-key",
                    "model": "model-1",
                }
            ]
        ),
    )


class _FakeResponse:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code

    def json(self) -> dict[str, Any]:
        return {"slug": "prism-reviews-bot"}


class _FakeAsyncClient:
    """Minimal stand-in for httpx.AsyncClient recording its calls."""

    last_url: str = ""
    last_headers: dict[str, str] = {}
    status_code: int = 200
    failure: Exception | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def __aenter__(self) -> _FakeAsyncClient:
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        return None

    async def get(self, url: str, headers: dict[str, str] | None = None) -> _FakeResponse:
        type(self).last_url = url
        type(self).last_headers = dict(headers or {})
        if self.failure is not None:
            raise self.failure
        return _FakeResponse(self.status_code)


def _probe(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(main_module.httpx, "AsyncClient", _FakeAsyncClient)
    _FakeAsyncClient.last_url = ""
    _FakeAsyncClient.last_headers = {}
    _FakeAsyncClient.status_code = 200
    _FakeAsyncClient.failure = None
    return asyncio.run(main_module._check_backend(_settings(review_backend="api")))


def test_api_probe_success(monkeypatch: pytest.MonkeyPatch) -> None:
    _provider_env(monkeypatch, "https://api.example.com/v1")
    result = _probe(monkeypatch)
    assert result["ok"] is True
    assert result["probed"] is True
    assert result["backend"] == "api"
    assert _FakeAsyncClient.last_url == "https://api.example.com/v1/models"
    assert _FakeAsyncClient.last_headers.get("Authorization") == "Bearer sk-probe-secret-key"
    # providers list is kept; API key never appears in it
    assert result["providers"] == [
        {"name": "p1", "base_url": "https://api.example.com/v1", "model": "model-1"}
    ]
    assert "sk-probe-secret-key" not in json.dumps(result)


def test_api_probe_normalizes_bare_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    _provider_env(monkeypatch, "https://api.example.com")
    result = _probe(monkeypatch)
    assert result["ok"] is True
    assert _FakeAsyncClient.last_url == "https://api.example.com/v1/models"


def test_api_probe_bad_status(monkeypatch: pytest.MonkeyPatch) -> None:
    _provider_env(monkeypatch, "https://api.example.com/v1")
    _FakeAsyncClient.status_code = 401
    monkeypatch.setattr(main_module.httpx, "AsyncClient", _FakeAsyncClient)
    result = asyncio.run(main_module._check_backend(_settings(review_backend="api")))
    assert result["ok"] is False
    assert result["probed"] is True
    assert "401" in result["detail"]
    assert "sk-probe-secret-key" not in json.dumps(result)


def test_api_probe_transport_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    _provider_env(monkeypatch, "https://api.example.com/v1")
    import httpx

    _FakeAsyncClient.failure = httpx.ConnectError("connection refused")
    monkeypatch.setattr(main_module.httpx, "AsyncClient", _FakeAsyncClient)
    result = asyncio.run(main_module._check_backend(_settings(review_backend="api")))
    assert result["ok"] is False
    assert result["probed"] is True
    assert "ConnectError" in result["detail"]
    assert "sk-probe-secret-key" not in json.dumps(result)


def test_api_probe_no_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PRISM_PROVIDERS", raising=False)
    result = asyncio.run(main_module._check_backend(_settings(review_backend="api")))
    assert result["ok"] is True
    assert result["probed"] is False
    assert result["providers"] == []


def test_api_probe_invalid_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRISM_PROVIDERS", "not-json")
    result = asyncio.run(main_module._check_backend(_settings(review_backend="api")))
    assert result["ok"] is False
    assert result["probed"] is False


# ---------------------------------------------------------------------------
# Item 12: /readyz GitHub App credential check
#
# /readyz used to check only that the App ID / webhook secret / private key
# were non-empty. A wrong private key passes that check, then every token
# mint fails with 401 and no review ever posts. The new check mints a real
# App JWT and calls GET /app, which proves the App ID and key match.
# ---------------------------------------------------------------------------


def _github_app_check(monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> dict[str, Any]:
    monkeypatch.setattr(main_module, "create_app_jwt", lambda s: "fake-jwt")
    monkeypatch.setattr(main_module.httpx, "AsyncClient", _FakeAsyncClient)
    _FakeAsyncClient.last_url = ""
    _FakeAsyncClient.last_headers = {}
    _FakeAsyncClient.status_code = 200
    _FakeAsyncClient.failure = None
    settings = _settings(github_private_key_pem="fake-pem", **overrides)
    return asyncio.run(main_module._check_github_app(settings))


def test_github_app_check_success(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _github_app_check(monkeypatch)
    assert result["ok"] is True
    assert result["probed"] is True
    assert _FakeAsyncClient.last_url == "https://api.github.com/app"
    assert _FakeAsyncClient.last_headers.get("Authorization") == "Bearer fake-jwt"
    assert "fake-pem" not in json.dumps(result)


def test_github_app_check_bad_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_module, "create_app_jwt", lambda s: "fake-jwt")
    monkeypatch.setattr(main_module.httpx, "AsyncClient", _FakeAsyncClient)
    _FakeAsyncClient.status_code = 401
    _FakeAsyncClient.failure = None
    settings = _settings(github_private_key_pem="fake-pem")
    result = asyncio.run(main_module._check_github_app(settings))
    assert result["ok"] is False
    assert result["probed"] is True
    assert "401" in result["detail"]


def test_github_app_check_jwt_signing_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def _bad_jwt(settings: Settings) -> str:
        raise RuntimeError("bad key format")

    monkeypatch.setattr(main_module, "create_app_jwt", _bad_jwt)
    settings = _settings(github_private_key_pem="not-a-real-pem")
    result = asyncio.run(main_module._check_github_app(settings))
    assert result["ok"] is False
    assert result["probed"] is False
    assert "RuntimeError" in result["detail"]


def test_github_app_check_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    result = asyncio.run(main_module._check_github_app(_settings(github_app_id=0)))
    assert result["ok"] is False
    assert result["probed"] is False

"""Acknowledge-first webhook + deadline-aware engine tests.

Root cause this covers: GitHub gives a webhook delivery 10 seconds for a
2xx and never retries a failed one. The old handler awaited the whole LLM
review inline, so every opened/synchronize delivery showed failed in
Recent Deliveries (closed events return in ~0.2s, so they stayed green),
and a review that ran past the 50s cap died with no review posted at all.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

import prism.main as main_module
from prism.config import RepoConfig, Settings
from prism.review.backends import ReviewBackend
from prism.review.engine import (
    EngineDeps,
    apply_confidence_gate,
    make_finding,
    review_pull_request,
)

SECRET = "test-secret"
BODY = json.dumps(
    {
        "action": "opened",
        "installation": {"id": 424242},
        "repository": {"name": "myrepo", "owner": {"login": "myorg"}},
        "pull_request": {"number": 7},
    }
).encode()


def _sign(body: bytes) -> str:
    return "sha256=" + hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()


def _headers(body: bytes) -> dict[str, str]:
    return {
        "X-Hub-Signature-256": _sign(body),
        "X-GitHub-Event": "pull_request",
    }


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "github_app_id": 123456,
        "github_webhook_secret": SECRET,
        "github_private_key_path": "",
        "redis_url": None,
        "review_backend": "stub",
        "rate_limit_webhook_per_min": 30,
    }
    base.update(overrides)
    return Settings(**base)


# ---------------------------------------------------------------------------
# Acknowledge first
# ---------------------------------------------------------------------------


def test_opened_pr_accepted_and_review_runs_in_background(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The webhook acks immediately; the review runs after the response."""
    settings = _settings()
    monkeypatch.setattr(main_module, "get_settings", lambda: settings)
    seen: dict[str, Any] = {}

    async def _slow_review_pr(*args: Any, **kwargs: Any) -> dict[str, Any]:
        seen["kwargs"] = kwargs
        await asyncio.sleep(0.5)
        return {"status": "ok"}

    monkeypatch.setattr(main_module, "review_pr", _slow_review_pr)
    main_module._buckets.clear()
    main_module._WEBHOOK_STATS.clear()

    client = TestClient(main_module.create_app())
    resp = client.post("/webhooks/github", content=BODY, headers=_headers(BODY))
    assert resp.status_code == 200
    assert resp.json() == {"status": "accepted", "pr": 7}
    # The background task ran (TestClient awaits it) and got a deadline.
    assert main_module._WEBHOOK_STATS.get("reviewed") == 1
    deadline = seen["kwargs"].get("deadline")
    assert deadline is not None
    assert deadline > time.monotonic()
    assert deadline <= time.monotonic() + 60.0


# ---------------------------------------------------------------------------
# Deadline-aware engine
# ---------------------------------------------------------------------------


class _FakePrimary(ReviewBackend):
    """Primary double: returns canned findings; answers summary calls too."""

    name = "fake-primary"

    def __init__(self, findings: list[Any] | None = None, summary: str = "Summary text.") -> None:
        self.findings = findings or []
        self.summary = summary

    async def complete(self, system_prompt: str, user_prompt: str) -> tuple[str, dict]:
        if "summarizing a pull request" in system_prompt.lower():
            return json.dumps({"summary": self.summary}), {"backend": self.name}
        payload = {"findings": [f.model_dump(mode="json") for f in self.findings]}
        return json.dumps(payload), {"backend": self.name}


class _CountingVerifier(ReviewBackend):
    name = "fake-verifier"

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, system_prompt: str, user_prompt: str) -> tuple[str, dict]:
        self.calls += 1
        return (
            json.dumps({"verdict": "VALID", "evidence": "a.py:1", "revised_confidence": 0.82}),
            {"backend": self.name},
        )


class _FakeClient:
    def __init__(self, files: list[dict[str, Any]]) -> None:
        self._files = files

    async def get(self, url: str) -> dict[str, Any]:
        if url.endswith("/pulls/1"):
            return {"base": {"sha": "base-sha"}, "head": {"sha": "head-sha"}}
        raise RuntimeError(f"unexpected GET {url}")

    async def paginate(self, url: str) -> list[dict[str, Any]]:
        if url.endswith("/pulls/1/files"):
            return self._files
        if url.endswith("/pulls/1/comments"):
            return []
        raise RuntimeError(f"unexpected paginate {url}")


class _NullFeedbackStore:
    def log_review(self, *args: Any) -> list[str]:
        return []


PATCH = "@@ -1,2 +1,4 @@\n def f():\n+    x = 1\n+    return x\n     return None\n"


def _file_entry(filename: str, patch: str) -> dict[str, Any]:
    return {
        "filename": filename,
        "status": "modified",
        "additions": 3,
        "deletions": 0,
        "patch": patch,
    }


def _engine_settings() -> Settings:
    return Settings(
        github_app_id=123,
        github_webhook_secret=SECRET,
        review_backend="stub",
        confidence_auto_post=0.9,
        confidence_verify=0.7,
    )


async def _run_pipeline(deadline: float | None) -> Any:
    primary = _FakePrimary(findings=[make_finding(confidence=0.95)])
    cfg = RepoConfig({"severity_threshold": "low", "ignore_globs": []})
    return await review_pull_request(
        _engine_settings(),
        cfg,
        _FakeClient([_file_entry("a.py", PATCH)]),  # type: ignore[arg-type]
        "owner",
        "repo",
        1,
        deps=EngineDeps(
            primary=primary,
            verifier=_CountingVerifier(),
            feedback_store=_NullFeedbackStore(),  # type: ignore[arg-type]
        ),
        deadline=deadline,
    )


@pytest.mark.asyncio
async def test_engine_skips_summary_when_deadline_near() -> None:
    """A past deadline drops the optional summary call; findings still post."""
    result = await _run_pipeline(deadline=time.monotonic())
    assert result.pr_summary is None
    assert len(result.findings) == 1


@pytest.mark.asyncio
async def test_engine_keeps_summary_without_deadline() -> None:
    result = await _run_pipeline(deadline=None)
    assert result.pr_summary == "Summary text."
    assert len(result.findings) == 1


@pytest.mark.asyncio
async def test_confidence_gate_skips_verifier_when_deadline_near() -> None:
    """Verify-band findings are dropped without a model call when time is short."""
    verifier = _CountingVerifier()
    findings = [
        make_finding(title="Auto", confidence=0.95),
        make_finding(title="Borderline", confidence=0.75),
    ]
    kept = await apply_confidence_gate(
        findings, verifier, {"a.py": "ctx"}, 0.9, 0.7, deadline=time.monotonic()
    )
    assert verifier.calls == 0
    assert [f.title for f in kept] == ["Auto"]


@pytest.mark.asyncio
async def test_confidence_gate_verifies_without_deadline() -> None:
    verifier = _CountingVerifier()
    findings = [
        make_finding(title="Auto", confidence=0.95),
        make_finding(title="Borderline", confidence=0.75),
    ]
    kept = await apply_confidence_gate(findings, verifier, {"a.py": "ctx"}, 0.9, 0.7)
    assert verifier.calls == 1
    assert [f.title for f in kept] == ["Auto", "Borderline"]

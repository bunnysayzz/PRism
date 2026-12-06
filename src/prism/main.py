"""
FastAPI app: GitHub webhook receiver.

- POST /webhooks/github - rate-limited (in-memory token bucket, per
  installation), HMAC signature verified, event parsed, then enqueued as
  `review_pr` on the arq queue. When REDIS_URL is unset (dev mode), the job
  runs inline as a background task instead of going through Redis.
- GET /healthz - liveness check (always 200 when the process is up).
- GET /readyz - readiness check: settings validity, backend probe, Redis ping.
  Returns 503 with per-check details when not ready.
- GET /readyz/live - opt-in deep probe: runs one tiny chat completion
  through the configured provider chain. Plain /readyz stays cheap and
  never spends LLM allowance; call this only when you want proof that
  a real chat completion works, not just that the models list answers.

Every response carries an ``X-Request-ID`` header (client-supplied value is
echoed, otherwise a generated one); it is also bound into the structlog
context so all logs for the request carry it.

NOTE: the webhook rate limiter is single-process / in-memory. For multi-replica
deployments, move it to Redis (future work).
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
import structlog
from fastapi import BackgroundTasks, FastAPI, Header, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse

from prism.config import Settings, get_settings
from prism.github.auth import create_app_jwt, get_installation_token
from prism.github.client import GitHubAPIError, GitHubClient
from prism.github.commands import handle_fix_command
from prism.github.webhooks import (
    EVENT_HEADER,
    SIGNATURE_HEADER,
    FixCommand,
    ReviewJob,
    parse_command_event,
    parse_event,
    verify_signature,
)
from prism.landing import render_landing
from prism.logging import get_logger, setup_logging
from prism.review.analytics import get_repo_stats
from prism.review.backends import BackendError
from prism.worker import review_pr

log = get_logger(__name__)

_settings = get_settings()
setup_logging(_settings.log_level, log_format=_settings.log_format)


# ---------------------------------------------------------------------------
# Rate limiting: in-memory token bucket, per installation.
# ---------------------------------------------------------------------------


class _TokenBucket:
    """Token bucket: ``capacity`` tokens max, refilled at ``refill_per_sec``."""

    def __init__(self, capacity: int, refill_per_sec: float) -> None:
        self.capacity = float(capacity)
        self.refill_per_sec = refill_per_sec
        self._tokens = float(capacity)
        self._last = time.monotonic()

    def consume(self) -> tuple[bool, float]:
        """Try to take one token.

        Returns ``(allowed, retry_after_seconds)``. ``retry_after_seconds`` is
        0.0 when allowed, otherwise how long until one token is available.
        """
        now = time.monotonic()
        elapsed = now - self._last
        self._last = now
        self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_per_sec)
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return True, 0.0
        return False, (1.0 - self._tokens) / self.refill_per_sec


# Single-process state. Key: "installation:<id>" or "ip:<client>" fallback.
_buckets: dict[str, _TokenBucket] = {}
_MAX_BUCKETS = 10_000


def _check_rate_limit(key: str, settings: Settings) -> float:
    """Return 0.0 if the request is allowed, else seconds until it may retry."""
    per_min = settings.rate_limit_webhook_per_min
    bucket = _buckets.get(key)
    if bucket is None or bucket.capacity != float(per_min):
        bucket = _TokenBucket(capacity=per_min, refill_per_sec=per_min / 60.0)
        _buckets[key] = bucket
        if len(_buckets) > _MAX_BUCKETS:
            # Prune the stalest bucket (least recently refilled).
            oldest = min(_buckets, key=lambda k: _buckets[k]._last)
            del _buckets[oldest]
    allowed, retry_after = bucket.consume()
    return 0.0 if allowed else retry_after


def _rate_limit_key(payload: dict[str, Any], request: Request) -> str:
    """Per-installation key; falls back to client IP for unparsable bodies."""
    try:
        installation_id = payload.get("installation", {}).get("id")
        if installation_id:
            return f"installation:{installation_id}"
    except AttributeError:
        pass
    host = request.client.host if request.client else "unknown"
    return f"ip:{host}"


# ---------------------------------------------------------------------------
# Sentry (optional error reporting)
# ---------------------------------------------------------------------------


def _init_sentry(settings: Settings) -> bool:
    """Initialize Sentry error reporting if a DSN is configured.

    Returns True when Sentry was initialized. The import is lazy and guarded
    so a missing ``sentry-sdk`` package can never crash startup. The DSN
    value is never logged.
    """
    # getattr: config.py owns the sentry_dsn field; tolerate it being absent.
    dsn = getattr(settings, "sentry_dsn", "") or ""
    if not str(dsn).strip():
        return False
    try:
        import sentry_sdk
    except ImportError:
        log.warning("sentry_sdk_not_installed", detail="sentry-sdk is not installed")
        return False
    # sentry-sdk 2.x removed send_default_pii; PII is not sent by default.
    sentry_sdk.init(dsn=str(dsn).strip(), traces_sample_rate=0.0)
    log.info("sentry_initialized")
    return True


# ---------------------------------------------------------------------------
# Readiness probes
# ---------------------------------------------------------------------------


def _check_settings(settings: Settings) -> dict[str, Any]:
    """Settings are valid only if the app can actually authenticate + verify."""
    problems: list[str] = []
    if settings.github_app_id <= 0:
        problems.append("GITHUB_APP_ID is not set")
    if not settings.github_webhook_secret:
        problems.append("GITHUB_WEBHOOK_SECRET is not set")
    if not settings.github_private_key_path and not settings.github_private_key_pem.strip():
        problems.append("GITHUB_PRIVATE_KEY_PATH is not set")
    elif settings.github_private_key_path and not Path(settings.github_private_key_path).exists():
        problems.append("GITHUB_PRIVATE_KEY_PATH does not exist")
    return {"ok": not problems, "problems": problems}


async def _check_backend(settings: Settings) -> dict[str, Any]:
    """Lightweight probe of the review backend. Never leaks credentials."""
    backend = settings.review_backend
    if backend == "stub":
        return {
            "ok": True,
            "backend": backend,
            "probed": False,
            "detail": "stub backend; probe skipped",
        }
    if backend == "vllm":
        url = settings.vllm_base_url.rstrip("/") + "/health"
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(url)
            ok = resp.status_code == 200
            return {
                "ok": ok,
                "backend": backend,
                "probed": True,
                "detail": f"GET {url} -> {resp.status_code}",
            }
        except Exception as exc:  # network errors only; never includes secrets
            return {
                "ok": False,
                "backend": backend,
                "probed": True,
                "detail": f"probe failed: {type(exc).__name__}",
            }
    if backend == "api":
        # Show provider chain config (names/models only, never secrets) so a
        # misconfigured model is visible without guessing. Also probe the
        # first provider's /v1/models endpoint to catch bad keys / dead hosts
        # before a real review hits them.
        from prism.review.providers import describe_specs, provider_specs_from_env

        try:
            raw_specs = provider_specs_from_env()
        except Exception as exc:
            return {
                "ok": False,
                "backend": backend,
                "probed": False,
                "detail": f"PRISM_PROVIDERS invalid: {exc}",
                "providers": [],
            }
        providers = describe_specs(raw_specs)
        if not raw_specs:
            return {
                "ok": True,
                "backend": backend,
                "probed": False,
                "detail": "0 provider(s) configured; nothing to probe",
                "providers": providers,
            }
        first = raw_specs[0]
        # Normalize like backends.py does: strip a trailing "/v1" so we can
        # append "/v1/models" exactly once.
        base = first.base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        url = f"{base}/v1/models"
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(url, headers={"Authorization": f"Bearer {first.api_key}"})
            ok = resp.status_code == 200
            return {
                "ok": ok,
                "backend": backend,
                "probed": True,
                "detail": f"GET {url} -> {resp.status_code}",
                "providers": providers,
            }
        except Exception as exc:  # network errors only; type name never includes secrets
            return {
                "ok": False,
                "backend": backend,
                "probed": True,
                "detail": f"probe failed: {type(exc).__name__}",
                "providers": providers,
            }
    return {
        "ok": True,
        "backend": backend,
        "probed": False,
        "detail": "no probe implemented for this backend",
    }


async def _check_redis(redis_url: str) -> dict[str, Any]:
    try:
        import redis.asyncio as aioredis

        client = aioredis.from_url(redis_url, socket_connect_timeout=2.0, socket_timeout=2.0)
        try:
            await client.ping()
        finally:
            # aclose exists at runtime (redis-py >= 5.0.1); missing from its type stubs
            await client.aclose()  # type: ignore[attr-defined]
        return {"ok": True, "probed": True, "detail": "PING ok"}
    except Exception as exc:
        return {"ok": False, "probed": True, "detail": f"ping failed: {type(exc).__name__}"}


async def _check_github_app(settings: Settings) -> dict[str, Any]:
    """Prove the GitHub App credentials actually work, not just that they exist.

    /readyz used to check only that GITHUB_APP_ID / GITHUB_WEBHOOK_SECRET /
    the private key were non-empty. A wrong private key (key from another app,
    literal "\\n" instead of newlines, truncated PEM) passes that check, then
    every installation-token mint fails with 401 and no review ever posts.
    This check mints a real App JWT and calls GET /app: 200 proves the App ID
    and private key match. Any failure reports only the error type and the
    HTTP status, never key material.
    """
    if settings.github_app_id <= 0:
        return {"ok": False, "probed": False, "detail": "GITHUB_APP_ID is not set"}
    if not settings.github_private_key_path and not settings.github_private_key_pem.strip():
        return {"ok": False, "probed": False, "detail": "GITHUB_PRIVATE_KEY is not set"}
    try:
        app_jwt = create_app_jwt(settings)
    except Exception as exc:  # bad key format, unreadable file, etc.
        return {
            "ok": False,
            "probed": False,
            "detail": f"could not sign App JWT: {type(exc).__name__}",
        }
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                "https://api.github.com/app",
                headers={
                    "Authorization": f"Bearer {app_jwt}",
                    "Accept": "application/vnd.github+json",
                },
            )
        if resp.status_code == 200:
            try:
                slug = resp.json().get("slug") or ""
            except Exception:
                slug = ""
            return {
                "ok": True,
                "probed": True,
                "detail": f"GET /app -> 200 (app slug: {slug})",
            }
        return {
            "ok": False,
            "probed": True,
            "detail": f"GET /app -> {resp.status_code}",
        }
    except Exception as exc:  # network errors only; never includes secrets
        return {
            "ok": False,
            "probed": True,
            "detail": f"probe failed: {type(exc).__name__}",
        }


# ---------------------------------------------------------------------------
# Webhook delivery stats (in-memory counters, counts only, no payloads)
# ---------------------------------------------------------------------------

#: Outcome counters for POST /webhooks/github. Same caveat as the analytics
#: store: in-memory, resets on cold start, not shared across instances.
#: Even so, a live counter answers the question "is GitHub even sending us
#: events?" in one request: all zeros means nothing arrives (wrong webhook
#: URL in the App settings), bad_signature climbing means the webhook
#: secret mismatches, failed climbing means token mint / review failures.
_WEBHOOK_STATS: dict[str, int] = {}


def _bump_webhook_stat(key: str) -> None:
    _WEBHOOK_STATS[key] = _WEBHOOK_STATS.get(key, 0) + 1


# ---------------------------------------------------------------------------
# Webhook error classification
# ---------------------------------------------------------------------------

#: GitHub API statuses a retry can never fix. NOTE: 401/403 are deliberately
#: NOT here. An auth failure (wrong private key, wrong App ID, suspended app)
#: used to return 200, so GitHub marked the delivery successful and the
#: review was silently lost forever with no trace anywhere. A 401/403 now
#: surfaces as a failure (failed counter + error log) instead of being
#: absorbed. Retrying a bad key is harmless, and hiding it cost us every
#: review on every PR.
_PERMANENT_GITHUB_STATUSES = frozenset({404, 422})

#: Vercel's maxDuration is 60s; cap the background review so the timeout
#: lands on our side as asyncio.TimeoutError (failed counter + error log)
#: instead of the function being killed mid-flight. The cap is about
#: finishing the review, not about the delivery: GitHub gives a delivery
#: 10 seconds for a 2xx and never retries a failed one, so no timeout
#: value here can make GitHub wait longer.
INLINE_REVIEW_TIMEOUT_S = 50.0


def _webhook_error_status(exc: Exception) -> int:
    """Map a review failure to a marker status.

    500 -> transient/unknown failure (backend failures, rate limits, 5xx,
    transport errors, timeouts, GitHub auth failures (401/403: a wrong key
    or suspended app must show up, never be absorbed), and anything
    unclassified). It only makes the failure visible in GitHub's Recent
    Deliveries and in /webhooks/stats: GitHub does NOT automatically
    redeliver a failed delivery, so a 500 is a marker, not a retry.
    200 -> absorbed (permanent GitHub errors like 404/422 that a retry
    can't fix, e.g. the PR was deleted).
    A wasted retry is safer than a lost review: dedup makes retries idempotent.
    """
    if isinstance(exc, asyncio.TimeoutError):
        return 500
    if isinstance(exc, BackendError):
        return 500
    if isinstance(exc, GitHubAPIError):
        status = exc.status
        if status is None or status == 429 or status >= 500:
            return 500
        if status in _PERMANENT_GITHUB_STATUSES:
            return 200
    return 500


async def _handle_fix_command_request(settings: Settings, cmd: FixCommand) -> JSONResponse:
    """Run an `@prism fix` command inline and classify the outcome.

    Same contract as the review path: transient/unknown failures -> 500
    so the failure shows up in GitHub's Recent Deliveries (GitHub does
    not redeliver automatically); permanent ones -> 200 with the failure
    as JSON. Error bodies never include secrets: type + short message only.
    """
    log.info(
        "webhook_fix_command",
        repo=f"{cmd.owner}/{cmd.repo}",
        pr=cmd.pr_number,
        requester=cmd.requester,
    )
    try:
        token = await get_installation_token(settings, cmd.installation_id)
        async with GitHubClient(settings, installation_token=token) as client:
            result = await asyncio.wait_for(
                handle_fix_command(client, cmd),
                timeout=INLINE_REVIEW_TIMEOUT_S,
            )
    except Exception as exc:  # noqa: BLE001 - webhook must classify, never crash
        status_code = _webhook_error_status(exc)
        log.error(
            "fix_command_request_failed",
            repo=f"{cmd.owner}/{cmd.repo}",
            pr=cmd.pr_number,
            error_type=type(exc).__name__,
            error=str(exc)[:200],
            http_status=status_code,
        )
        return JSONResponse(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc)[:200],
            },
            status_code=status_code,
        )
    return JSONResponse({"status": "fix_command", "result": result})


async def _run_review_background(job: ReviewJob) -> None:
    """Run one review after the webhook response has been sent.

    Same 50s budget as the old inline path, plus a deadline the engine uses
    to skip optional model calls (PR summary, verifier second passes) when
    time runs short, so a slow review still posts partial results instead
    of dying with nothing. Failures are logged and counted here, not in the
    response: the delivery already got its 200, and GitHub does not
    redeliver failed deliveries automatically, so there is no response
    left to classify them into. Error logs never include secrets: type +
    short message only.
    """
    deadline = time.monotonic() + INLINE_REVIEW_TIMEOUT_S
    try:
        await asyncio.wait_for(
            review_pr(
                {},
                job.installation_id,
                job.owner,
                job.repo,
                job.pr_number,
                deadline=deadline,
            ),
            timeout=INLINE_REVIEW_TIMEOUT_S,
        )
    except Exception as exc:  # noqa: BLE001 - background task must classify, never crash
        status_code = _webhook_error_status(exc)
        if status_code == 500:
            _bump_webhook_stat("failed")
        log.error(
            "inline_review_failed",
            repo=f"{job.owner}/{job.repo}",
            pr=job.pr_number,
            error_type=type(exc).__name__,
            error=str(exc)[:200],
            http_status=status_code,
        )
        return
    _bump_webhook_stat("reviewed")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    _init_sentry(_settings)
    app = FastAPI(title="PRism", version="0.1.0")

    @app.middleware("http")
    async def request_id_middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        structlog.contextvars.bind_contextvars(request_id=request_id)
        try:
            response = await call_next(request)
        finally:
            structlog.contextvars.unbind_contextvars("request_id")
        response.headers["X-Request-ID"] = request_id
        return response

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        """Liveness: 200 as long as the process is up."""
        return {"status": "ok"}

    @app.get("/")
    async def index() -> HTMLResponse:
        """Landing page: install the App, see how it works, check status."""
        settings = get_settings()
        return HTMLResponse(content=render_landing(_check_settings(settings)))

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        """Readiness: 200 only when settings, backend, and Redis are all OK."""
        settings = get_settings()
        checks: dict[str, Any] = {
            "settings": _check_settings(settings),
            "github_app": await _check_github_app(settings),
            "backend": await _check_backend(settings),
        }
        if settings.redis_url:
            checks["redis"] = await _check_redis(settings.redis_url)
        ready = all(bool(check.get("ok", False)) for check in checks.values())
        if not ready:
            log.warning("not_ready", checks=checks)
        return JSONResponse(
            {"status": "ready" if ready else "not_ready", "checks": checks},
            status_code=200 if ready else 503,
        )

    @app.get("/readyz/live")
    async def readyz_live() -> JSONResponse:
        """Deep probe: one tiny chat completion via the provider chain.

        Plain /readyz only GETs the first provider's /v1/models list, a
        static answer that says nothing about whether a completion works,
        so it reported ready while every review failed with 502s. This
        endpoint runs probe_backend() (one short prompt, 20s cap) and
        reports the real result. Opt-in and separate on purpose: every
        call spends a little LLM allowance, so monitoring must not hit it
        the way it hits /readyz. Never includes secrets: the error is the
        probe's truncated error text only.
        """
        # Lazy import: model_router pulls in the backend chain; main.py
        # already imports worker, which pulls in the engine.
        from prism.review.model_router import ModelRouter, probe_backend

        settings = get_settings()
        backend = ModelRouter(settings).primary()
        try:
            result = await probe_backend(backend, timeout_s=20.0)
        finally:
            await backend.aclose()
        body: dict[str, Any] = {
            "status": "ready" if result.ok else "not_ready",
            "probe": "chat",
            "backend": result.backend,
            "latency_s": result.latency_s,
        }
        if result.error:
            body["error"] = result.error
        return JSONResponse(body, status_code=200 if result.ok else 503)

    @app.get("/analytics/{owner}/{repo}")
    async def analytics(owner: str, repo: str) -> JSONResponse:
        """Read-only review aggregates for a repo. No auth: aggregates only,
        no secrets, no code. The store is in-memory and ephemeral."""
        return JSONResponse(get_repo_stats(owner, repo))

    @app.get("/webhooks/stats")
    async def webhook_stats() -> JSONResponse:
        """Webhook delivery counters (counts only, no payloads, no secrets).

        Tells an operator in one request whether events arrive at all and
        where they die: received 0 means GitHub never sends (wrong webhook
        URL in the App settings); bad_signature climbing means the webhook
        secret mismatches; failed climbing means token mint / review errors.
        In-memory like the analytics store: resets on cold start.
        """
        return JSONResponse(
            {
                "stats": dict(_WEBHOOK_STATS),
                "note": "in-memory counters; reset on cold start; counts only",
            }
        )

    @app.post("/webhooks/github")
    async def github_webhook(
        request: Request,
        response: Response,
        background: BackgroundTasks,
        x_hub_signature_256: str | None = Header(default=None),
        x_github_event: str | None = Header(default=None),
    ) -> JSONResponse:
        settings = get_settings()
        body = await request.body()
        client_host = request.client.host if request.client else "unknown"
        _bump_webhook_stat("received")

        # Rate limit BEFORE signature verification (cheap DoS shield). The key
        # is per-installation so one noisy repo can't starve the others.
        try:
            preview: dict[str, Any] = json.loads(body) if body else {}
        except json.JSONDecodeError:
            preview = {}
        retry_after = _check_rate_limit(_rate_limit_key(preview, request), settings)
        if retry_after > 0:
            _bump_webhook_stat("rate_limited")
            log.warning("webhook_rate_limited", client=client_host)
            return JSONResponse(
                {"error": "rate limit exceeded"},
                status_code=429,
                headers={"Retry-After": str(int(retry_after) + 1)},
            )

        # Signature failure logs context only - never the secret or the digest.
        if not verify_signature(settings.github_webhook_secret, body, x_hub_signature_256):
            _bump_webhook_stat("bad_signature")
            log.warning(
                "webhook_bad_signature",
                gh_event=x_github_event or "unknown",
                client=client_host,
            )
            return JSONResponse({"error": "invalid signature"}, status_code=401)

        try:
            payload: dict[str, Any] = json.loads(body)
        except json.JSONDecodeError:
            _bump_webhook_stat("failed")
            return JSONResponse({"error": "invalid JSON"}, status_code=400)

        job = parse_event(
            {SIGNATURE_HEADER: x_hub_signature_256 or "", EVENT_HEADER: x_github_event or ""},
            payload,
        )
        if job is None:
            cmd = parse_command_event(
                {SIGNATURE_HEADER: x_hub_signature_256 or "", EVENT_HEADER: x_github_event or ""},
                payload,
            )
            if cmd is not None:
                _bump_webhook_stat("fix_command")
                return await _handle_fix_command_request(settings, cmd)
            _bump_webhook_stat("ignored")
            return JSONResponse({"status": "ignored"})

        log.info(
            "webhook_review_enqueued",
            repo=f"{job.owner}/{job.repo}",
            pr=job.pr_number,
            installation_id=job.installation_id,
        )
        if settings.redis_url:
            await _enqueue_redis(settings.redis_url, job)
            _bump_webhook_stat("enqueued")
            return JSONResponse({"status": "enqueued"})
        # No Redis (e.g. Vercel serverless): acknowledge first, review in
        # the background. GitHub gives a delivery 10 seconds for a 2xx and
        # never retries a failed one, so awaiting the whole LLM review
        # inline marked every opened/synchronize delivery failed even when
        # the review itself would have finished, and a review that ran past
        # the 50s cap died with no review posted at all. Starlette
        # BackgroundTasks run after the response bytes are sent but before
        # the ASGI app returns, so the invocation stays alive until the
        # task finishes or Vercel's maxDuration (60s) hits. The durable
        # path for reviews that must survive a cold start or a redeploy is
        # still Redis + arq.
        background.add_task(_run_review_background, job)
        return JSONResponse({"status": "accepted", "pr": job.pr_number})

    return app


async def _enqueue_redis(redis_url: str, job: Any) -> None:
    from arq import create_pool
    from arq.connections import RedisSettings

    pool = await create_pool(RedisSettings.from_dsn(redis_url))
    try:
        await pool.enqueue_job("review_pr", job.installation_id, job.owner, job.repo, job.pr_number)
    finally:
        # aclose exists at runtime (arq >= 0.26); missing from arq's type stubs
        await pool.aclose()  # type: ignore[attr-defined]


app = create_app()


def run() -> None:
    """Entrypoint for `PRism` console script."""
    import uvicorn

    uvicorn.run("prism.main:app", host="0.0.0.0", port=8000)


if __name__ == "__main__":
    run()

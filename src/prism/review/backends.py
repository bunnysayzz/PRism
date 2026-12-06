"""
Review backends: LLM providers behind a common interface.

- ReviewBackend.analyze(system_prompt, user_prompt) -> list[Finding]
- VLLMBackend: OpenAI-compatible chat completions (primary, fine-tuned model),
  requests response_format={"type": "json_object"}.
- HFEndpointBackend: Hugging Face Inference Endpoint (text-generation style).
- APIBackend: generic OpenAI-compatible API - also serves as the STRONGER
  fallback model for the second-pass verification in the confidence gate.

All backends: httpx with explicit timeouts, structured BackendError types,
robust JSON extraction (markdown fences stripped by schemas.parse_findings).
"""

from __future__ import annotations

import asyncio
import random
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import httpx

from prism.logging import get_logger
from prism.review.schemas import Finding, parse_findings

log = get_logger(__name__)

#: Statuses worth one more attempt: transient overload (502, e.g. an
#: upstream free tier refusing a parallel burst) and rate limiting (429).
#: Everything else (400/401/403/404 and friends) is permanent for this
#: request and is never retried.
_RETRYABLE_STATUSES = frozenset({429, 502})

#: Max attempts per completion, retries included (1 try + 2 retries).
_MAX_ATTEMPTS = 3

#: First retry waits ~0.5s, second ~1s, plus jitter so parallel retries
#: from many files do not collide again. Worst case added latency is
#: about 2.5s, far inside the per-attempt HTTP timeout.
_RETRY_BASE_DELAY_S = 0.5
_RETRY_JITTER_S = 0.5


def _retry_delay(attempt: int) -> float:
    """Exponential backoff with full jitter for retry number `attempt`."""
    return float(_RETRY_BASE_DELAY_S * (2**attempt) + random.uniform(0, _RETRY_JITTER_S))


class BackendError(RuntimeError):
    """The backend failed (transport, timeout, bad response)."""


class ReviewBackend(ABC):
    name: str = "base"

    @abstractmethod
    async def complete(self, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, Any]]:
        """Return (raw assistant text, usage dict). Raise BackendError on failure."""

    async def analyze(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[list[Finding], dict[str, Any]]:
        """Return (findings, usage dict). Raise BackendError on failure."""
        text, usage = await self.complete(system_prompt, user_prompt)
        findings = parse_findings(text or "")
        log.info("backend_analyze_ok", backend=self.name, findings=len(findings))
        return findings, usage

    async def aclose(self) -> None:
        """Release backend resources (HTTP clients). Default: no-op."""
        return None


def _chat_messages(system_prompt: str, user_prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


class _OpenAICompatibleBackend(ReviewBackend):
    """Shared logic for OpenAI-style /v1/chat/completions endpoints."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None,
        timeout_s: float,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        # Normalize: accept both "https://host" and "https://host/v1" since
        # presets and user config mix the two conventions. complete() always
        # appends "/v1/chat/completions" exactly once.
        base = base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        self.base_url = base
        self.model = model
        self.timeout_s = timeout_s
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if extra_headers:
            headers.update(extra_headers)
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s), headers=headers)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def complete(self, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, Any]]:
        """Raw completion for the OpenAI-compatible chat endpoint.

        Retries 502/429 up to 2 times with exponential backoff and jitter.
        A 502 from a free tier usually means "try again in a moment", not
        "this request is bad", and without a retry every file in a parallel
        burst fails at once. Other error statuses are raised at once.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _chat_messages(system_prompt, user_prompt),
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }
        resp: httpx.Response | None = None
        for attempt in range(_MAX_ATTEMPTS):
            try:
                resp = await self._client.post(f"{self.base_url}/v1/chat/completions", json=payload)
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                raise BackendError(f"{self.name}: request failed: {exc}") from exc
            if resp.status_code in _RETRYABLE_STATUSES and attempt < _MAX_ATTEMPTS - 1:
                delay = _retry_delay(attempt)
                log.warning(
                    "backend_retry",
                    backend=self.name,
                    status=resp.status_code,
                    attempt=attempt + 1,
                    delay_s=round(delay, 2),
                )
                await asyncio.sleep(delay)
                continue
            break
        assert resp is not None  # loop always runs at least once
        if resp.status_code >= 400:
            raise BackendError(f"{self.name}: HTTP {resp.status_code}: {resp.text[:500]}")
        try:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise BackendError(f"{self.name}: malformed response: {exc}") from exc
        usage = data.get("usage", {}) if isinstance(data, dict) else {}
        return content or "", {"backend": self.name, "model": self.model, **usage}


class VLLMBackend(_OpenAICompatibleBackend):
    """Primary backend: fine-tuned model served by vLLM (OpenAI-compatible)."""

    name = "vllm"

    def __init__(self, base_url: str, model: str, timeout_s: float = 120.0) -> None:
        super().__init__(base_url, model, api_key=None, timeout_s=timeout_s)


class APIBackend(_OpenAICompatibleBackend):
    """Generic OpenAI-compatible API backend; used for the stronger fallback."""

    name = "api"

    def __init__(self, base_url: str, model: str, api_key: str, timeout_s: float = 120.0) -> None:
        super().__init__(base_url, model, api_key=api_key, timeout_s=timeout_s)


class HFEndpointBackend(ReviewBackend):
    """Hugging Face Inference Endpoint backend."""

    name = "hf_endpoint"

    def __init__(self, endpoint_url: str, token: str, timeout_s: float = 120.0) -> None:
        self.endpoint_url = endpoint_url.rstrip("/")
        self.timeout_s = timeout_s
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def complete(self, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, Any]]:
        # HF text-generation endpoints take a single prompt string.
        prompt = (
            f"<system>\n{system_prompt}\n</system>\n<user>\n{user_prompt}\n</user>\n<assistant>\n"
        )
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 2048,
                "temperature": 0.1,
                "return_full_text": False,
            },
        }
        try:
            resp = await self._client.post(self.endpoint_url, json=payload)
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            raise BackendError(f"hf_endpoint: request failed: {exc}") from exc
        if resp.status_code >= 400:
            raise BackendError(f"hf_endpoint: HTTP {resp.status_code}: {resp.text[:500]}")
        try:
            data = resp.json()
            if isinstance(data, list):
                content = data[0]["generated_text"]
            else:
                content = data.get("generated_text", "")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise BackendError(f"hf_endpoint: malformed response: {exc}") from exc
        return content or "", {"backend": self.name}


class StubBackend(ReviewBackend):
    """
    Test/eval backend: replays canned findings. Used by the eval runner
    (--backend stub) and unit tests. Not for production.
    """

    name = "stub"

    def __init__(self, canned: dict[str, list[Finding]] | None = None) -> None:
        # canned: path -> findings to return for that file
        self.canned = canned or {}

    async def complete(self, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, Any]]:
        import json as _json

        findings = self.canned.get("__all__", [])
        payload = {
            "findings": [
                {
                    "path": f.path,
                    "line": f.line,
                    "severity": f.severity.value,
                    "category": f.category,
                    "title": f.title,
                    "explanation": f.explanation,
                    "suggestion": f.suggestion,
                    "confidence": f.confidence,
                    "language_hint": f.language_hint,
                }
                for f in findings
            ]
        }
        return _json.dumps(payload), {"backend": self.name, "stub": True}

    async def aclose(self) -> None:  # noqa: D102
        return None


class ChainedBackend(ReviewBackend):
    """Try backends in order; fail over to the next on BackendError.

    Used for the backup API provider chain: N configured providers are tried
    in order per request, so one dead key, quota exhaustion, or outage
    doesn't kill the review - the next provider picks it up. If every
    provider fails, raises BackendError summarizing each failure.
    """

    name = "chain"

    def __init__(self, backends: Sequence[ReviewBackend]) -> None:
        if not backends:
            raise ValueError("ChainedBackend needs at least one backend")
        self.backends = list(backends)

    @property
    def model(self) -> str:
        return "+".join(getattr(b, "model", b.name) for b in self.backends)

    async def complete(self, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, Any]]:
        errors: list[str] = []
        for backend in self.backends:
            try:
                text, meta = await backend.complete(system_prompt, user_prompt)
            except BackendError as exc:
                errors.append(f"{backend.name}: {exc}")
                log.warning("chain_failover", failed_backend=backend.name, error=str(exc)[:200])
                continue
            meta = dict(meta)
            meta["chain_used"] = backend.name
            return text, meta
        raise BackendError("all providers in chain failed: " + " | ".join(errors))

    async def aclose(self) -> None:
        for backend in self.backends:
            await backend.aclose()

    def describe_chain(self) -> list[str]:
        """Backend names in failover order (no secrets)."""
        return [b.name for b in self.backends]


def build_backend(settings: Any, *, for_verification: bool = False) -> ReviewBackend:
    """
    Factory. `for_verification=True` returns the stronger fallback backend
    used for the confidence-gate second pass.

    When PRISM_PROVIDERS is configured (one or more backup API providers),
    both the "api" route and the verifier use a ChainedBackend that fails
    over across providers per request.
    """
    from prism.review.providers import build_provider_backends, provider_specs_from_env

    if for_verification or settings.review_backend == "api":
        specs = provider_specs_from_env()
        if specs:
            if for_verification and len(specs) > 1:
                # Rotate the chain by one for the verifier so it prefers a
                # different provider/model than the reviewer, reducing shared
                # bias. Failover still tries every provider in order.
                specs = specs[1:] + specs[:1]
                log.info(
                    "verifier_provider_chain_rotated",
                    first=specs[0].name,
                    order=[s.name for s in specs],
                )
            return ChainedBackend(build_provider_backends(specs))
        return APIBackend(
            settings.fallback_api_base,
            settings.fallback_model,
            settings.fallback_api_key,
            timeout_s=settings.vllm_timeout_s,
        )
    if settings.review_backend == "hf_endpoint":
        return HFEndpointBackend(
            settings.hf_endpoint_url, settings.hf_token, timeout_s=settings.hf_timeout_s
        )
    if settings.review_backend == "stub":
        return StubBackend()
    return VLLMBackend(
        settings.vllm_base_url, settings.vllm_model, timeout_s=settings.vllm_timeout_s
    )

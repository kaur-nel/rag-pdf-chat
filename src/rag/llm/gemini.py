"""Gemini provider using the google-genai SDK."""
from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from typing import Any

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from rag.config import LLMConfig
from rag.llm.base import (
    LLMPermanentError,
    LLMProvider,
    LLMQuotaExhaustedError,
    LLMTransientError,
    validate_prompt,
)
from rag.llm.ratelimit import RateLimiter
from rag.llm.retry import call_with_backoff, stream_with_backoff

logger = logging.getLogger(__name__)

TRANSIENT_CODES = {429, 500, 502, 503, 504}


def _quota_ids(exc: Exception) -> list[str]:
    """The quotaId of every QuotaFailure violation in a 429 body; empty if the body is odd.

    Shape (seen in public bug reports, not verified against a live daily limit):
    {"error": {"details": [{"violations": [{"quotaId": "...PerDayPerProjectPerModel-FreeTier"}]}]}}
    """
    body = getattr(exc, "details", None)
    if not isinstance(body, dict):
        return []
    error = body.get("error", body)
    items = error.get("details") if isinstance(error, dict) else None
    if not isinstance(items, list):
        return []
    ids: list[str] = []
    for item in items:
        violations = item.get("violations") if isinstance(item, dict) else None
        for violation in violations if isinstance(violations, list) else []:
            quota_id = violation.get("quotaId") if isinstance(violation, dict) else None
            if isinstance(quota_id, str):
                ids.append(quota_id)
    return ids


def _map_error(exc: Exception) -> Exception:
    """Translate SDK and network errors into our transient/permanent error types."""
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code == 429:
            daily = [q for q in _quota_ids(exc) if "perday" in q.lower()]
            if daily:  # waiting a few seconds cannot fix a per-day limit
                return LLMQuotaExhaustedError(
                    "Gemini daily quota is used up (" + ", ".join(daily) + "); it resets at "
                    "midnight Pacific time. Try again after the reset."
                )
        if code in TRANSIENT_CODES:
            return LLMTransientError(f"Gemini API error {code}: {exc}")
        return LLMPermanentError(f"Gemini API error {code}: {exc}")
    return LLMTransientError(f"Network error talking to Gemini: {exc}")


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        cfg: LLMConfig,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        limiter: RateLimiter | None = None,
    ) -> None:
        self._cfg = cfg
        self._sleep = sleep  # used for retry backoff only
        # every attempt, including retries, counts against the provider's per-minute quota
        self.limiter = limiter if limiter is not None else RateLimiter(cfg.requests_per_minute)
        if client is None:
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=int(cfg.timeout_seconds * 1000)),
            )
        self._client = client

    def _gen_config(self, system: str | None) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=self._cfg.max_output_tokens,
            temperature=self._cfg.temperature,
        )

    def generate(self, prompt: str, system: str | None = None) -> str:
        validate_prompt(prompt)

        def _call() -> str:
            self.limiter.acquire()
            try:
                resp = self._client.models.generate_content(
                    model=self._cfg.model, contents=prompt, config=self._gen_config(system)
                )
            except (genai_errors.APIError, httpx.HTTPError) as exc:
                raise _map_error(exc) from exc
            if not resp.text:
                raise LLMPermanentError(
                    "Gemini returned an empty response (it may have been blocked by safety filters)"
                )
            return resp.text

        return call_with_backoff(_call, max_retries=self._cfg.max_retries, sleep=self._sleep)

    def stream(self, prompt: str, system: str | None = None) -> Iterator[str]:
        validate_prompt(prompt)

        def _make() -> Iterator[str]:
            self.limiter.acquire()
            try:
                for chunk in self._client.models.generate_content_stream(
                    model=self._cfg.model, contents=prompt, config=self._gen_config(system)
                ):
                    if chunk.text:
                        yield chunk.text
            except (genai_errors.APIError, httpx.HTTPError) as exc:
                raise _map_error(exc) from exc

        yield from stream_with_backoff(
            _make, max_retries=self._cfg.max_retries, sleep=self._sleep
        )
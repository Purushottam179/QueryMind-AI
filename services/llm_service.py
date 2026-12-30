"""Reusable LLM service powered by the official Groq Python SDK and OpenAI-compatible SDKs."""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from groq import (
    APIConnectionError as GroqAPIConnectionError,
    APIError as GroqAPIError,
    APITimeoutError as GroqAPITimeoutError,
    AuthenticationError as GroqAuthenticationError,
    Groq,
    RateLimitError as GroqRateLimitError,
)
from openai import (
    APIConnectionError as OpenAIAPIConnectionError,
    APIError as OpenAIAPIError,
    APITimeoutError as OpenAIAPITimeoutError,
    AuthenticationError as OpenAIAuthenticationError,
    OpenAI,
    RateLimitError as OpenAIRateLimitError,
)

from utils.exceptions import LLMServiceError
from utils.helpers import extract_json_object
from utils.logger import get_logger

if TYPE_CHECKING:
    from backend.models import LLMMessage, LLMResponse

logger = get_logger(__name__)

_PLACEHOLDER_KEYS = {
    "",
    "your_groq_api_key_here",
    "your_groq_or_openai_api_key_here",
    "your_api_key_here",
    "changeme",
}

_TRANSIENT_ERRORS = (
    GroqRateLimitError,
    GroqAPITimeoutError,
    GroqAPIConnectionError,
    OpenAIRateLimitError,
    OpenAIAPITimeoutError,
    OpenAIAPIConnectionError,
)

_AUTH_ERRORS = (
    GroqAuthenticationError,
    OpenAIAuthenticationError,
)

_API_ERRORS = (
    GroqAPIError,
    OpenAIAPIError,
)


_PREFERRED_CHAT_MODELS: tuple[str, ...] = (
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3-32b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "gpt-4o-mini",
    "gpt-4o",
    "gpt-4.1-mini",
)

_NON_CHAT_MODEL_SUBSTRINGS: tuple[str, ...] = (
    "whisper",
    "tts",
    "dall-e",
    "embedding",
    "moderation",
    "orpheus",
    "prompt-guard",
    "llama-guard",
    "safeguard",
)


def _normalize_groq_sdk_base_url(base_url: str) -> str:
    """Normalize Groq SDK root URL because groq.Groq appends /openai/v1 internally."""
    cleaned = (base_url or "").strip().rstrip("/")
    if not cleaned:
        return "https://api.groq.com"
    if cleaned.endswith("/openai/v1"):
        return cleaned[: -len("/openai/v1")] or "https://api.groq.com"
    return cleaned


class _EmptyCompletionError(LLMServiceError):
    """Internal signal that a model returned no visible text (often due to reasoning token cutoff)."""

    def __init__(
        self,
        message: str,
        *,
        finish_reason: str | None = None,
        has_reasoning: bool = False,
    ) -> None:
        super().__init__(
            message,
            details={"finish_reason": finish_reason, "has_reasoning": has_reasoning},
        )
        self.finish_reason = finish_reason
        self.has_reasoning = has_reasoning


class LLMService:
    """Unified reusable LLM client using Groq SDK for Groq and OpenAI SDK for OpenAI/custom endpoints."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        provider: str = "",
        temperature: float = 0.1,
        max_tokens: int = 1500,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        client: Any | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self._base_url = (base_url or "").strip()
        self._model = (model or "").strip()
        self._provider = self._resolve_provider(provider, self._base_url)
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._has_injected_client = client is not None
        self._client = client if client is not None else self._build_client()

    @staticmethod
    def _resolve_provider(provider: str, base_url: str) -> str:
        explicit = (provider or "").strip().lower()
        if explicit:
            return explicit
        host = (urlparse(base_url).hostname or "").lower()
        if "groq" in host:
            return "groq"
        if "openai.com" in host:
            return "openai"
        return "custom"

    def _is_local_endpoint(self) -> bool:
        try:
            host = (urlparse(self._base_url).hostname or "").lower()
            return host in {"localhost", "127.0.0.1", "0.0.0.0"}
        except ValueError:
            return False

    def _use_groq_sdk(self) -> bool:
        if self._provider == "groq":
            return True
        host = (urlparse(self._base_url).hostname or "").lower()
        return "groq" in host

    def _redact_text(self, text: str) -> str:
        """Remove any accidental API key or bearer secret leakage from error/log messages."""
        redacted = str(text)
        if self._api_key and self._api_key not in _PLACEHOLDER_KEYS:
            redacted = redacted.replace(self._api_key, "***REDACTED_API_KEY***")
        redacted = re.sub(r"gsk_[A-Za-z0-9_-]{6,}", "***REDACTED_GROQ_KEY***", redacted)
        redacted = re.sub(r"sk-[A-Za-z0-9_-]{6,}", "***REDACTED_API_KEY***", redacted)
        redacted = re.sub(
            r"(Bearer\s+)[A-Za-z0-9._-]+",
            r"\1***REDACTED***",
            redacted,
            flags=re.IGNORECASE,
        )
        return redacted

    def _build_client(self) -> Groq | OpenAI | None:
        if not self.is_configured():
            return None

        if self._use_groq_sdk():
            groq_root_url = _normalize_groq_sdk_base_url(self._base_url)
            return Groq(
                api_key=self._api_key,
                base_url=groq_root_url,
                timeout=self._timeout_seconds,
                max_retries=0,
            )

        effective_key = (
            self._api_key
            if self._api_key not in _PLACEHOLDER_KEYS
            else "local-endpoint"
        )
        return OpenAI(
            api_key=effective_key,
            base_url=self._base_url,
            timeout=self._timeout_seconds,
            max_retries=0,
        )

    @property
    def model(self) -> str:
        """Return configured LLM model identifier."""
        return self._model

    @property
    def base_url(self) -> str:
        """Return configured base URL."""
        return self._base_url

    @property
    def provider(self) -> str:
        """Return resolved LLM provider identifier."""
        return self._provider

    @property
    def sdk_name(self) -> str:
        """Return the underlying Python SDK name ('groq' or 'openai')."""
        return "groq" if self._use_groq_sdk() else "openai"

    def is_configured(self) -> bool:
        """Return True if a real API key is provided, endpoint is local, or test client injected."""
        if self._has_injected_client:
            return True
        if self._use_groq_sdk():
            return self._api_key not in _PLACEHOLDER_KEYS
        return (self._api_key not in _PLACEHOLDER_KEYS) or self._is_local_endpoint()

    def update_config(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        temperature: float | None = None,
    ) -> None:
        """Update LLM credentials, SDK provider, or model settings and rebuild client."""
        rebuild = False
        if provider is not None and provider.strip():
            new_prov = self._resolve_provider(
                provider, base_url if base_url is not None else self._base_url
            )
            if new_prov != self._provider:
                self._provider = new_prov
                rebuild = True
        if api_key is not None and api_key.strip() != self._api_key:
            self._api_key = api_key.strip()
            rebuild = True
        if base_url is not None and base_url.strip() != self._base_url:
            self._base_url = base_url.strip()
            if provider is None:
                self._provider = self._resolve_provider("", self._base_url)
            rebuild = True
        if model is not None and model.strip():
            self._model = model.strip()
        if temperature is not None:
            self._temperature = temperature
        if rebuild:
            self._has_injected_client = False
            self._client = self._build_client()

    def list_available_models(self) -> list[str]:
        """Query the provider for chat-capable models accessible with the active API key."""
        if self._client is None:
            self._client = self._build_client()
        if self._client is None or not hasattr(self._client, "models"):
            return []
        try:
            listing = self._client.models.list()
            items = getattr(listing, "data", None) or []
            raw_ids = [str(getattr(m, "id", "")).strip() for m in items]
        except Exception as exc:
            logger.debug("Could not fetch available models: %s", self._redact_text(str(exc)))
            return []

        chat_models = [
            mid
            for mid in raw_ids
            if mid and not any(bad in mid.lower() for bad in _NON_CHAT_MODEL_SUBSTRINGS)
        ]
        # Order preferred production chat models first while keeping any remaining accessible models
        pref_order = {name.lower(): idx for idx, name in enumerate(_PREFERRED_CHAT_MODELS)}
        return sorted(
            dict.fromkeys(chat_models),
            key=lambda m: (pref_order.get(m.lower(), len(pref_order)), m.lower()),
        )

    @staticmethod
    def _is_reasoning_model(model_name: str) -> bool:
        """Return True for reasoning/thinking models that spend completion tokens before final text."""
        lower = (model_name or "").strip().lower()
        if not lower:
            return False
        if lower in {"o1", "o3", "o4"} or lower.startswith(("o1-", "o3-", "o4-")):
            return True
        return any(
            marker in lower
            for marker in ("gpt-oss", "qwen3", "deepseek-r1", "qwq", "reasoning")
        )

    @staticmethod
    def _strip_think_tags(text: str) -> str:
        """Remove inline <think>...</think> reasoning blocks returned by some reasoning models."""
        cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE)
        if "<think>" in cleaned.lower():
            cleaned = re.sub(r"<think>[\s\S]*$", "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()

    def test_connection(self) -> tuple[bool, str]:
        """Verify live API connectivity with a minimal completion probe without exposing secrets."""
        if not self.is_configured():
            return (
                False,
                "Groq / LLM API key is not configured. Set GROQ_API_KEY in .env or Settings.",
            )
        try:
            probe_tokens = 1024 if self._is_reasoning_model(self._model) else 64
            resp = self.complete(
                [LLMMessage(role="user", content="Reply with OK.")],
                json_mode=False,
                temperature=0.0,
                max_tokens=probe_tokens,
            )
            return (
                True,
                f"Connected to {self.sdk_name.upper()} SDK ({resp.model}) in {resp.latency_ms:.0f} ms.",
            )
        except LLMServiceError as exc:
            return False, self._redact_text(exc.message)

    @staticmethod
    def _extract_retry_after_seconds(exc: Exception, safe_msg: str) -> float | None:
        """Parse provider Retry-After headers or 'try again in Xs' messages cleanly."""
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        if headers:
            lower_headers = {str(k).lower(): str(v) for k, v in headers.items()}
            if "retry-after-ms" in lower_headers:
                try:
                    return max(0.0, float(lower_headers["retry-after-ms"]) / 1000.0)
                except ValueError:
                    pass
            if "retry-after" in lower_headers:
                try:
                    return max(0.0, float(lower_headers["retry-after"]))
                except ValueError:
                    pass

        ms_match = re.search(
            r"try again in\s+(\d+(?:\.\d+)?)\s*ms", safe_msg, re.IGNORECASE
        )
        if ms_match:
            return max(0.0, float(ms_match.group(1)) / 1000.0)

        min_sec_match = re.search(
            r"try again in\s+(?:(\d+)m)?\s*(\d+(?:\.\d+)?)s",
            safe_msg,
            re.IGNORECASE,
        )
        if min_sec_match:
            minutes = float(min_sec_match.group(1) or 0.0)
            seconds = float(min_sec_match.group(2) or 0.0)
            return max(0.0, minutes * 60.0 + seconds)
        return None

    @staticmethod
    def _is_daily_rate_limit(safe_msg: str) -> bool:
        """Detect daily quota limits (TPD/RPD) where short sleeps cannot recover."""
        lower = safe_msg.lower()
        return any(
            marker in lower
            for marker in ("tokens per day", "requests per day", "(tpd)", "(rpd)")
        )

    def _apply_model_kwargs(
        self, request_kwargs: dict[str, Any], model_name: str
    ) -> None:
        """Apply model identifier and safe reasoning-effort defaults per model/provider."""
        request_kwargs["model"] = model_name
        if self.sdk_name == "groq" and "gpt-oss" in model_name.lower():
            request_kwargs["reasoning_effort"] = "low"
        else:
            request_kwargs.pop("reasoning_effort", None)

    def _next_alternate_model(self, excluded_lower: set[str]) -> str | None:
        """Find the highest-priority accessible chat model not yet excluded."""
        for candidate in self.list_available_models():
            if candidate.lower() not in excluded_lower:
                return candidate
        return None

    def _handle_rate_limit(
        self,
        exc: Exception,
        safe_msg: str,
        request_kwargs: dict[str, Any],
        *,
        rate_limited_models: set[str],
        transient_attempts: int,
        failover_count: int,
    ) -> tuple[int, int]:
        """Fail over to another model or sleep using Retry-After; raises LLMServiceError if exhausted."""
        active_model = str(request_kwargs["model"])
        rate_limited_models.add(active_model.lower())
        suggested_wait = self._extract_retry_after_seconds(exc, safe_msg)
        is_daily = self._is_daily_rate_limit(safe_msg)

        alt_model = (
            self._next_alternate_model(rate_limited_models)
            if failover_count < 2
            else None
        )
        if alt_model and (
            is_daily
            or (suggested_wait is not None and suggested_wait > 2.5)
            or transient_attempts >= self._max_retries
        ):
            logger.warning(
                "Model '%s' hit %s rate limit; failing over immediately to accessible model '%s'.",
                active_model,
                self.sdk_name.upper(),
                alt_model,
            )
            self._model = alt_model
            self._apply_model_kwargs(request_kwargs, alt_model)
            return transient_attempts, failover_count + 1

        if not is_daily and transient_attempts < self._max_retries:
            backoff = (
                min(suggested_wait + 0.35, 12.0)
                if suggested_wait is not None
                else 0.5 * (2**transient_attempts)
            )
            transient_attempts += 1
            logger.warning(
                "Transient %s rate limit on '%s' (attempt %d/%d). Retrying in %.1fs.",
                self.sdk_name,
                active_model,
                transient_attempts,
                self._max_retries + 1,
                backoff,
            )
            time.sleep(backoff)
            return transient_attempts, failover_count

        if alt_model and failover_count < 2:
            self._model = alt_model
            self._apply_model_kwargs(request_kwargs, alt_model)
            return transient_attempts, failover_count + 1

        wait_hint = (
            f" Suggested wait: ~{int(suggested_wait) + 1}s."
            if suggested_wait is not None and not is_daily
            else ""
        )
        daily_hint = (
            " Daily quota (TPD/RPD) reached for this model;"
            if is_daily
            else ""
        )
        raise LLMServiceError(
            f"{self.sdk_name.upper()} API rate limit reached after {transient_attempts + 1} attempts.{daily_hint}{wait_hint} Please retry shortly or switch Model in Settings.",
            details={"error_type": "rate_limit", "sdk": self.sdk_name},
            original_error=exc,
        ) from exc

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Execute a chat completion request with retry backoff, rate-limit, and timeout handling."""
        if self._client is None:
            self._client = self._build_client()
        if self._client is None:
            raise LLMServiceError(
                "LLM API key is not configured. Set GROQ_API_KEY in `.env` or enter it in Settings."
            )

        payload_messages = [{"role": msg.role, "content": msg.content} for msg in messages]
        effective_temp = self._temperature if temperature is None else temperature
        effective_max_tokens = self._max_tokens if max_tokens is None else max_tokens
        if self._is_reasoning_model(self._model):
            if self.sdk_name == "groq" and "gpt-oss" in self._model.lower():
                # Low reasoning effort finishes cleanly within ~1024-1200 tokens and preserves TPM quota
                effective_max_tokens = (
                    min(max(int(effective_max_tokens), 1024), 1200)
                    if max_tokens is None
                    else max(int(effective_max_tokens), 1024)
                )
            else:
                effective_max_tokens = max(int(effective_max_tokens), 1500)

        request_kwargs: dict[str, Any] = {
            "messages": payload_messages,
            "temperature": effective_temp,
            "max_tokens": effective_max_tokens,
        }
        self._apply_model_kwargs(request_kwargs, self._model)
        if json_mode:
            request_kwargs["response_format"] = {"type": "json_object"}

        last_exc: Exception | None = None
        model_retried = False
        empty_retried = False
        transient_attempts = 0
        failover_count = 0
        rate_limited_models: set[str] = set()

        for _ in range(self._max_retries + 6):
            start = time.perf_counter()
            try:
                raw_resp = self._client.chat.completions.create(**request_kwargs)
                latency_ms = (time.perf_counter() - start) * 1000
                return self._parse_response(raw_resp, latency_ms)
            except _EmptyCompletionError as exc:
                if not empty_retried:
                    empty_retried = True
                    current_max = int(request_kwargs.get("max_tokens") or 1024)
                    next_max = min(max(current_max * 2, 2048), 8192)
                    logger.warning(
                        "Model '%s' returned empty content (finish_reason=%s, reasoning=%s); retrying with max_tokens=%d.",
                        request_kwargs["model"],
                        exc.finish_reason,
                        exc.has_reasoning,
                        next_max,
                    )
                    request_kwargs["max_tokens"] = next_max
                    if (
                        self.sdk_name == "groq"
                        and "gpt-oss" in str(request_kwargs["model"]).lower()
                    ):
                        request_kwargs["reasoning_effort"] = "low"
                    last_exc = exc
                    continue
                raise LLMServiceError(
                    exc.message,
                    details=exc.details,
                    original_error=exc,
                ) from exc
            except LLMServiceError:
                raise
            except _AUTH_ERRORS as exc:
                safe_msg = self._redact_text(str(exc))
                logger.error("LLM authentication failed (%s): %s", self.sdk_name, safe_msg)
                raise LLMServiceError(
                    "Invalid or unauthorized API key. Please check GROQ_API_KEY in `.env` or Settings.",
                    details={"error_type": "authentication", "sdk": self.sdk_name},
                    original_error=exc,
                ) from exc
            except _TRANSIENT_ERRORS as exc:
                last_exc = exc
                safe_msg = self._redact_text(str(exc))
                is_rate_limit = isinstance(exc, (GroqRateLimitError, OpenAIRateLimitError))
                is_timeout = isinstance(exc, (GroqAPITimeoutError, OpenAIAPITimeoutError))

                if is_rate_limit:
                    transient_attempts, failover_count = self._handle_rate_limit(
                        exc,
                        safe_msg,
                        request_kwargs,
                        rate_limited_models=rate_limited_models,
                        transient_attempts=transient_attempts,
                        failover_count=failover_count,
                    )
                    continue

                if transient_attempts < self._max_retries:
                    backoff = 0.5 * (2**transient_attempts)
                    transient_attempts += 1
                    logger.warning(
                        "Transient %s error on attempt %d/%d (%s). Retrying in %.1fs.",
                        self.sdk_name,
                        transient_attempts,
                        self._max_retries + 1,
                        type(exc).__name__,
                        backoff,
                    )
                    time.sleep(backoff)
                    continue
                if is_timeout:
                    raise LLMServiceError(
                        f"{self.sdk_name.upper()} API request timed out after {self._timeout_seconds:.1f}s.",
                        details={"error_type": "timeout", "sdk": self.sdk_name},
                        original_error=exc,
                    ) from exc
            except _API_ERRORS as exc:
                status_code = getattr(exc, "status_code", None)
                safe_msg = self._redact_text(str(exc))
                is_model_not_found = (
                    status_code == 404
                    or "model_not_found" in safe_msg.lower()
                    or "does not exist or you do not have access" in safe_msg.lower()
                )
                if is_model_not_found and not model_retried:
                    model_retried = True
                    fallback_model = self._next_alternate_model({self._model.lower()})
                    if fallback_model:
                        logger.warning(
                            "Model '%s' is unavailable (%s); automatically switching to accessible model '%s'.",
                            self._model,
                            status_code or "model_not_found",
                            fallback_model,
                        )
                        self._model = fallback_model
                        self._apply_model_kwargs(request_kwargs, fallback_model)
                        last_exc = exc
                        continue
                if status_code == 429:
                    transient_attempts, failover_count = self._handle_rate_limit(
                        exc,
                        safe_msg,
                        request_kwargs,
                        rate_limited_models=rate_limited_models,
                        transient_attempts=transient_attempts,
                        failover_count=failover_count,
                    )
                    last_exc = exc
                    continue
                if json_mode and status_code == 400 and "response_format" in safe_msg.lower():
                    logger.info(
                        "Provider rejected response_format=json_object; retrying without it."
                    )
                    request_kwargs.pop("response_format", None)
                    json_mode = False
                    last_exc = exc
                    continue
                if status_code == 400 and "reasoning_effort" in safe_msg.lower():
                    request_kwargs.pop("reasoning_effort", None)
                    last_exc = exc
                    continue
                if status_code and status_code >= 500 and transient_attempts < self._max_retries:
                    last_exc = exc
                    backoff = 0.5 * (2**transient_attempts)
                    transient_attempts += 1
                    time.sleep(backoff)
                    continue
                extra_hint = ""
                if is_model_not_found:
                    listed = self.list_available_models()
                    if listed:
                        extra_hint = f" Available models on your key: {', '.join(listed[:6])}."
                raise LLMServiceError(
                    f"LLM API error ({status_code or 'unknown'}): {safe_msg}{extra_hint}",
                    details={"status_code": status_code, "sdk": self.sdk_name},
                    original_error=exc,
                ) from exc
            except Exception as exc:
                safe_msg = self._redact_text(str(exc))
                raise LLMServiceError(
                    f"Unexpected error calling LLM service: {safe_msg}",
                    original_error=exc,
                ) from exc

        safe_last = self._redact_text(str(last_exc))
        raise LLMServiceError(
            f"LLM request failed after {self._max_retries + 1} attempts: {safe_last}",
            original_error=last_exc,
        )

    def complete_json(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> tuple[dict[str, Any], LLMResponse]:
        """Request a JSON-formatted completion and parse it resiliently."""
        response = self.complete(
            messages,
            json_mode=True,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        try:
            parsed = extract_json_object(response.content)
            return parsed, response
        except ValueError as exc:
            raise LLMServiceError(
                f"LLM returned malformed JSON output: {exc}",
                details={"raw_content": self._redact_text(response.content[:400])},
                original_error=exc,
            ) from exc

    def _parse_response(self, raw_resp: Any, latency_ms: float) -> LLMResponse:
        choices = getattr(raw_resp, "choices", None) or []
        if not choices:
            raise LLMServiceError("LLM returned empty choices.")

        choice0 = choices[0]
        finish_reason = getattr(choice0, "finish_reason", None)
        message = getattr(choice0, "message", None)
        raw_content = getattr(message, "content", None) or ""
        content = self._strip_think_tags(str(raw_content))
        has_reasoning = bool(
            getattr(message, "reasoning", None)
            or getattr(message, "reasoning_content", None)
            or "<think>" in str(raw_content).lower()
        )
        if not content:
            if finish_reason == "length" or has_reasoning:
                raise _EmptyCompletionError(
                    "LLM returned empty response content after spending its token budget on internal reasoning. "
                    "Retry or switch to a standard chat model such as llama-3.3-70b-versatile or llama-3.1-8b-instant.",
                    finish_reason=finish_reason,
                    has_reasoning=has_reasoning,
                )
            raise _EmptyCompletionError(
                f"LLM returned empty response content (finish_reason={finish_reason or 'unknown'}).",
                finish_reason=finish_reason,
                has_reasoning=False,
            )

        usage = getattr(raw_resp, "usage", None)
        return LLMResponse(
            content=content,
            model=getattr(raw_resp, "model", self._model) or self._model,
            prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
            completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
            total_tokens=getattr(usage, "total_tokens", None) if usage else None,
            latency_ms=round(latency_ms, 2),
        )


# Late runtime re-export prevents circular ImportError when importing services.llm_service before backend.
from backend.models import LLMMessage, LLMResponse  # noqa: E402


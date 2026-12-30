"""Tests for LLMService configuration, error handling, and Streamlit AppTest startup."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

from groq import (
    APIConnectionError as GroqAPIConnectionError,
    APIStatusError as GroqAPIStatusError,
    APITimeoutError as GroqAPITimeoutError,
    AuthenticationError as GroqAuthenticationError,
    Groq,
    RateLimitError as GroqRateLimitError,
)
import httpx
import pytest
from streamlit.testing.v1 import AppTest

from backend.clarification_engine import ClarificationEngine
from backend.models import ClarificationStatus, LLMMessage
from backend.nlu_engine import NaturalLanguageUnderstandingEngine
from backend.sql_generation_engine import SQLGenerationEngine
from services.llm_service import LLMService, _normalize_groq_sdk_base_url
from tests.conftest import build_mock_llm_service
from utils.config import get_settings
from utils.exceptions import LLMServiceError


def test_unconfigured_remote_llm_initializes_without_error_and_blocks_complete() -> None:
    svc = LLMService(
        api_key="",
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
        provider="groq",
    )
    assert svc.sdk_name == "groq"
    assert svc.is_configured() is False
    ok, msg = svc.test_connection()
    assert ok is False
    assert "not configured" in msg.lower()
    with pytest.raises(LLMServiceError, match="LLM API key is not configured"):
        svc.complete([LLMMessage(role="user", content="SELECT 1")])


def test_groq_sdk_client_instantiated_with_normalized_root_url() -> None:
    assert _normalize_groq_sdk_base_url("https://api.groq.com/openai/v1") == "https://api.groq.com"
    svc = LLMService(
        api_key="gsk_test_1234567890abcd",
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
        provider="groq",
    )
    assert svc.sdk_name == "groq"
    assert isinstance(svc._client, Groq)
    assert str(svc._client.base_url).rstrip("/") == "https://api.groq.com"


def test_reads_groq_api_key_and_model_from_dotenv_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=groq\n"
        "GROQ_API_KEY=gsk_dotenv_secret_token_9876\n"
        "GROQ_MODEL=llama-3.1-8b-instant\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.llm_provider == "groq"
        assert settings.llm_api_key == "gsk_dotenv_secret_token_9876"
        assert settings.llm_model == "llama-3.1-8b-instant"
    finally:
        get_settings.cache_clear()


def test_groq_rate_limit_timeout_auth_and_secret_redaction(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_key = "gsk_super_secret_should_never_leak_999"
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_429 = httpx.Response(429, request=req)
    resp_401 = httpx.Response(401, request=req)

    calls = 0

    class _RetryingClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        raise GroqRateLimitError(
                            f"Rate limit hit with key {secret_key}",
                            response=resp_429,
                            body=None,
                        )
                    if calls == 2:
                        raise GroqAPITimeoutError(request=req)
                    if calls == 3:
                        raise GroqAPIConnectionError(request=req)
                    return SimpleNamespace(
                        choices=[
                            SimpleNamespace(message=SimpleNamespace(content="OK"))
                        ],
                        model="llama-3.3-70b-versatile",
                        usage=SimpleNamespace(
                            prompt_tokens=10, completion_tokens=2, total_tokens=12
                        ),
                    )

    caplog.set_level(logging.WARNING)
    svc = LLMService(
        api_key=secret_key,
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
        provider="groq",
        max_retries=3,
        client=_RetryingClient(),
    )
    ok, msg = svc.test_connection()
    assert ok is True
    assert calls == 4
    assert "GROQ SDK" in msg
    assert secret_key not in caplog.text

    # Auth error fails fast and never leaks the raw API key
    class _AuthFailClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    raise GroqAuthenticationError(
                        f"Unauthorized token {secret_key}",
                        response=resp_401,
                        body=None,
                    )

    auth_svc = LLMService(
        api_key=secret_key,
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
        provider="groq",
        client=_AuthFailClient(),
    )
    with pytest.raises(LLMServiceError) as exc_info:
        auth_svc.complete([LLMMessage(role="user", content="hello")])
    assert secret_key not in exc_info.value.message
    assert "Invalid or unauthorized API key" in exc_info.value.message


def test_reusable_llm_service_connects_nlu_clarification_and_sql_generation(
    extracted_schema,
) -> None:
    responses = [
        # 1. NLU call
        json.dumps(
            {
                "user_intent": "aggregation",
                "intent_summary": "Count customers per city.",
                "required_tables": ["customers"],
                "relevant_columns": ["customers.city"],
                "aggregations": [
                    {
                        "function": "COUNT",
                        "target_column": "customers.customer_id",
                        "group_by_columns": ["customers.city"],
                    }
                ],
                "filters": [],
                "sorting": None,
                "date_time_constraints": [],
                "missing_information": [],
                "ambiguous_expressions": [],
                "confidence": 0.97,
            }
        ),
        # 2. Clarification Engine call
        json.dumps(
            {
                "status": "READY_FOR_SQL",
                "is_ambiguous": False,
                "confidence": 0.97,
                "summary": "Clear city breakdown.",
                "questions": [],
            }
        ),
        # 3. SQL Generation call
        json.dumps(
            {
                "can_answer": True,
                "sql": "SELECT city, COUNT(*) AS customer_count FROM customers GROUP BY city",
                "explanation": "Counts customers by city.",
                "tables_involved": ["customers"],
                "columns_involved": ["customers.city"],
                "confidence": 0.98,
            }
        ),
    ]
    shared_llm, fake_client = build_mock_llm_service(responses)

    nlu = NaturalLanguageUnderstandingEngine(shared_llm)
    clarifier = ClarificationEngine(shared_llm)
    sql_gen = SQLGenerationEngine(shared_llm)

    nlu_res = nlu.analyze("Count customers by city", extracted_schema)
    amb_res = clarifier.analyze(
        "Count customers by city",
        extracted_schema,
        dialect="sqlite",
        nlu_analysis=nlu_res,
    )
    assert amb_res.status == ClarificationStatus.READY_FOR_SQL

    sql_res = sql_gen.generate_sql(
        "Count customers by city",
        extracted_schema,
        dialect="sqlite",
        nlu_analysis=nlu_res,
    )
    assert "COUNT(*)" in sql_res.sql
    assert len(fake_client.chat.completions.calls) == 3


def test_groq_model_not_found_auto_switches_to_accessible_chat_model() -> None:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_404 = httpx.Response(404, request=req)
    attempted_models: list[str] = []

    class _FallbackModelsClient:
        class models:
            @staticmethod
            def list():
                return SimpleNamespace(
                    data=[
                        SimpleNamespace(id="whisper-large-v3"),
                        SimpleNamespace(id="llama-3.1-8b-instant"),
                    ]
                )

        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    model_used = kwargs["model"]
                    attempted_models.append(model_used)
                    if model_used == "llama-3.3-70b-versatile":
                        raise GroqAPIStatusError(
                            "The model llama-3.3-70b-versatile does not exist or you do not have access to it.",
                            response=resp_404,
                            body={"error": {"code": "model_not_found"}},
                        )
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))],
                        model=model_used,
                        usage=SimpleNamespace(
                            prompt_tokens=8, completion_tokens=2, total_tokens=10
                        ),
                    )

    svc = LLMService(
        api_key="gsk_test_fallback_1234",
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
        provider="groq",
        client=_FallbackModelsClient(),
    )
    resp = svc.complete([LLMMessage(role="user", content="Reply OK.")])
    assert attempted_models == ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
    assert svc.model == "llama-3.1-8b-instant"
    assert resp.content == "OK"

    # When fallback also rejects with 404, surface accessible models in the error hint
    class _AllModelsFailClient:
        class models:
            @staticmethod
            def list():
                return SimpleNamespace(
                    data=[
                        SimpleNamespace(id="whisper-large-v3"),
                        SimpleNamespace(id="qwen/qwen3-32b"),
                    ]
                )

        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    raise GroqAPIStatusError(
                        "model_not_found",
                        response=resp_404,
                        body={"error": {"code": "model_not_found"}},
                    )

    failing_svc = LLMService(
        api_key="gsk_test_fail_1234",
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
        provider="groq",
        client=_AllModelsFailClient(),
    )
    with pytest.raises(LLMServiceError, match="Available models on your key: qwen/qwen3-32b"):
        failing_svc.complete([LLMMessage(role="user", content="Reply OK.")])


def test_reasoning_model_empty_content_recovers_and_strips_think_tags() -> None:
    calls: list[dict[str, object]] = []

    class _ReasoningRetryClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    calls.append(dict(kwargs))
                    if len(calls) == 1:
                        return SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    finish_reason="length",
                                    message=SimpleNamespace(
                                        content="",
                                        reasoning="Thinking deeply about saying OK...",
                                    ),
                                )
                            ],
                            model=kwargs["model"],
                            usage=SimpleNamespace(
                                prompt_tokens=10, completion_tokens=2048, total_tokens=2058
                            ),
                        )
                    content = (
                        '<think>considering {wrong: 1}</think>\n{"ok": true}'
                        if kwargs.get("response_format")
                        else "<think>internal note {ignored}</think>\nOK"
                    )
                    return SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                finish_reason="stop",
                                message=SimpleNamespace(content=content),
                            )
                        ],
                        model=kwargs["model"],
                        usage=SimpleNamespace(
                            prompt_tokens=10, completion_tokens=12, total_tokens=22
                        ),
                    )

    svc = LLMService(
        api_key="gsk_test_reasoning_1234",
        base_url="https://api.groq.com/openai/v1",
        model="openai/gpt-oss-120b",
        provider="groq",
        client=_ReasoningRetryClient(),
    )
    ok, msg = svc.test_connection()
    assert ok is True
    assert "Connected to GROQ SDK (openai/gpt-oss-120b)" in msg
    assert len(calls) == 2
    assert int(calls[0]["max_tokens"]) >= 1024
    assert int(calls[1]["max_tokens"]) >= 2048
    assert calls[0].get("reasoning_effort") == "low"
    assert calls[1].get("reasoning_effort") == "low"

    parsed, meta = svc.complete_json([LLMMessage(role="user", content="JSON please")])
    assert parsed == {"ok": True}
    assert "<think>" not in meta.content

    # When retries still return empty content, surface clear LLMServiceError (not double-wrapped)
    class _AlwaysEmptyClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    return SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                finish_reason="length",
                                message=SimpleNamespace(content=None, reasoning="truncated"),
                            )
                        ],
                        model=kwargs["model"],
                        usage=None,
                    )

    empty_svc = LLMService(
        api_key="gsk_test_empty_1234",
        base_url="https://api.groq.com/openai/v1",
        model="openai/gpt-oss-120b",
        provider="groq",
        client=_AlwaysEmptyClient(),
    )
    ok_fail, fail_msg = empty_svc.test_connection()
    assert ok_fail is False
    assert "Unexpected error calling LLM service" not in fail_msg
    assert "internal reasoning" in fail_msg


def test_groq_rate_limit_respects_retry_after_and_fails_over_models() -> None:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    attempted: list[dict[str, object]] = []

    class _RateLimitFailoverClient:
        class models:
            @staticmethod
            def list():
                return SimpleNamespace(
                    data=[
                        SimpleNamespace(id="openai/gpt-oss-120b"),
                        SimpleNamespace(id="openai/gpt-oss-20b"),
                    ]
                )

        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    attempted.append(dict(kwargs))
                    if kwargs["model"] == "openai/gpt-oss-120b":
                        resp_429 = httpx.Response(
                            429,
                            request=req,
                            headers={"retry-after": "8"},
                        )
                        raise GroqRateLimitError(
                            "Rate limit reached for model openai/gpt-oss-120b on tokens per minute (TPM). Please try again in 8.0s.",
                            response=resp_429,
                            body={"error": {"code": "rate_limit_exceeded"}},
                        )
                    return SimpleNamespace(
                        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="OK"))],
                        model=kwargs["model"],
                        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12),
                    )

    svc = LLMService(
        api_key="gsk_test_ratelimit_1234",
        base_url="https://api.groq.com/openai/v1",
        model="openai/gpt-oss-120b",
        provider="groq",
        client=_RateLimitFailoverClient(),
    )
    ok, msg = svc.test_connection()
    assert ok is True
    assert "openai/gpt-oss-20b" in msg
    assert svc.model == "openai/gpt-oss-20b"
    assert [c["model"] for c in attempted] == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]

    # Daily TPD limit without alternate models surfaces wait/daily guidance cleanly
    class _DailyExhaustedClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    resp_429 = httpx.Response(429, request=req)
                    raise GroqRateLimitError(
                        "Rate limit reached on tokens per day (TPD). Please try again in 15s.",
                        response=resp_429,
                        body=None,
                    )

    daily_svc = LLMService(
        api_key="gsk_test_daily_1234",
        base_url="https://api.groq.com/openai/v1",
        model="openai/gpt-oss-120b",
        provider="groq",
        max_retries=2,
        client=_DailyExhaustedClient(),
    )
    with pytest.raises(LLMServiceError, match="Daily quota \\(TPD/RPD\\) reached"):
        daily_svc.complete([LLMMessage(role="user", content="hello")])


def test_local_openai_compatible_endpoint_counts_as_configured() -> None:
    svc = LLMService(
        api_key="",
        base_url="http://localhost:11434/v1",
        model="llama3.1",
    )
    assert svc.is_configured() is True


def test_complete_json_parses_fenced_json_and_tracks_usage() -> None:
    fenced = 'Here is the JSON:\n```json\n{"ok": true, "count": 3}\n```'
    svc, _ = build_mock_llm_service([fenced])
    parsed, meta = svc.complete_json([LLMMessage(role="user", content="test")])
    assert parsed == {"ok": True, "count": 3}
    assert meta.total_tokens == 165


def test_streamlit_app_renders_all_six_sections_without_exceptions() -> None:
    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.button) >= 6
    assert "conversation_session" in at.session_state
    assert "conversation_context" in at.session_state
    assert "clarification_transcript" in at.session_state
    assert "active_pipeline_response" in at.session_state

    for page_name in (
        "Dashboard",
        "AI Query Assistant",
        "Database Explorer",
        "Query History",
        "Analytics",
        "Settings",
    ):
        btn = next(b for b in at.sidebar.button if b.key == f"nav_btn_{page_name}")
        btn.click().run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"

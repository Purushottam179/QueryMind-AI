"""Shared pytest fixtures for database, schema, and deterministic mocked LLM responses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from backend.models import DatabaseSchema
from database.connection_manager import DatabaseConnectionManager
from database.sample_data import seed_sample_database
from services.llm_service import LLMService
from services.schema_service import SchemaExtractionService


@dataclass
class _FakeUsage:
    prompt_tokens: int = 120
    completion_tokens: int = 45
    total_tokens: int = 165


@dataclass
class _FakeMessage:
    content: str


@dataclass
class _FakeChoice:
    message: _FakeMessage


@dataclass
class _FakeChatCompletion:
    choices: list[_FakeChoice]
    model: str = "mock-llama-3.3-70b"
    usage: _FakeUsage = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.usage is None:
            self.usage = _FakeUsage()


class _FakeCompletionsResource:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> _FakeChatCompletion:
        self.calls.append(kwargs)
        if not self._responses:
            raise RuntimeError("No more fake LLM responses queued.")
        content = self._responses.pop(0)
        return _FakeChatCompletion(choices=[_FakeChoice(message=_FakeMessage(content=content))])


class _FakeChatNamespace:
    def __init__(self, responses: list[str]) -> None:
        self.completions = _FakeCompletionsResource(responses)


class FakeOpenAIClient:
    """Minimal OpenAI client double returning queued completion strings."""

    def __init__(self, responses: list[str]) -> None:
        self.chat = _FakeChatNamespace(responses)


def build_mock_llm_service(responses: list[str]) -> tuple[LLMService, FakeOpenAIClient]:
    """Create an LLMService wired to a deterministic fake OpenAI client."""
    fake_client = FakeOpenAIClient(responses)
    service = LLMService(
        api_key="",
        base_url="https://api.groq.com/openai/v1",
        model="mock-llama-3.3-70b",
        max_retries=0,
        client=fake_client,
    )
    return service, fake_client


@pytest.fixture()
def sample_db_url(tmp_path: Path) -> str:
    """Seed an isolated temporary retail SQLite database and return its URL."""
    db_file = seed_sample_database(tmp_path / "test_retail.db", force=True)
    return f"sqlite:///{db_file.resolve().as_posix()}"


@pytest.fixture()
def connection_manager(sample_db_url: str) -> DatabaseConnectionManager:
    """Provide a DatabaseConnectionManager connected to the temp test database."""
    mgr = DatabaseConnectionManager(sample_db_url, read_only_execution=True)
    yield mgr
    mgr.dispose()


@pytest.fixture()
def schema_service(
    connection_manager: DatabaseConnectionManager,
) -> SchemaExtractionService:
    """Provide a SchemaExtractionService bound to the test connection manager."""
    return SchemaExtractionService(connection_manager, sample_rows_per_table=2)


@pytest.fixture()
def extracted_schema(schema_service: SchemaExtractionService) -> DatabaseSchema:
    """Return extracted DatabaseSchema for the seeded test SQLite database."""
    return schema_service.extract_schema()

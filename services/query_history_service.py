"""Query audit and session history service."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from pydantic import BaseModel, Field

from backend.models import ClarificationAnswer, PipelineResponse


class QueryHistoryEntry(BaseModel):
    """Lightweight audit record of a completed or failed Text-to-SQL run."""

    id: str = Field(default_factory=lambda: uuid4().hex[:10])
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    )
    executed_at_iso: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    question: str
    clarifications: list[ClarificationAnswer] = Field(default_factory=list)
    generated_sql: str = ""
    execution_status: str = "FAILED"
    validation_passed: bool = False
    execution_success: bool = False
    row_count: int = 0
    execution_time_ms: float = 0.0
    chart_type: str = ""
    error_message: str | None = None
    pipeline_response: PipelineResponse | None = Field(default=None, exclude=True)


def _resolve_execution_status(response: PipelineResponse) -> str:
    """Resolve normalized execution status label for history records."""
    if response.validation is not None and not response.validation.is_valid:
        return "VALIDATION_FAILED"
    if response.execution is not None:
        if not response.execution.success:
            return "FAILED"
        if response.execution.row_count == 0:
            return "EMPTY"
        return "SUCCESS"
    return "FAILED"


class QueryHistoryService:
    """In-memory bounded store for query history and replay metadata."""

    def __init__(self, max_entries: int = 50) -> None:
        self._max_entries = max_entries
        self._entries: list[QueryHistoryEntry] = []

    def record_pipeline_response(self, response: PipelineResponse) -> QueryHistoryEntry:
        """Create and store a QueryHistoryEntry from a PipelineResponse."""
        now_utc = datetime.now(timezone.utc)
        entry = QueryHistoryEntry(
            timestamp=now_utc.strftime("%H:%M:%S UTC"),
            executed_at_iso=now_utc.isoformat(timespec="seconds"),
            question=response.context.original_question,
            clarifications=list(response.context.clarification_history),
            generated_sql=(
                response.validation.validated_sql
                if response.validation and response.validation.validated_sql
                else (response.sql_generation.sql if response.sql_generation else "")
            ),
            execution_status=_resolve_execution_status(response),
            validation_passed=bool(response.validation and response.validation.is_valid),
            execution_success=bool(response.execution and response.execution.success),
            row_count=response.execution.row_count if response.execution else 0,
            execution_time_ms=(
                response.execution.execution_time_ms if response.execution else 0.0
            ),
            chart_type=(
                response.visualization.chart_type.value if response.visualization else ""
            ),
            error_message=response.error_message,
            pipeline_response=response,
        )
        self._entries.insert(0, entry)
        if len(self._entries) > self._max_entries:
            self._entries = self._entries[: self._max_entries]
        return entry

    def counts_by_status(self) -> dict[str, int]:
        """Return entry counts grouped by normalized execution status."""
        counts: dict[str, int] = {
            "SUCCESS": 0,
            "EMPTY": 0,
            "FAILED": 0,
            "VALIDATION_FAILED": 0,
        }
        for entry in self._entries:
            status = entry.execution_status
            counts[status] = counts.get(status, 0) + 1
        return counts

    def list_entries(self, limit: int | None = None) -> list[QueryHistoryEntry]:
        """Return newest-first list of history entries."""
        if limit is None:
            return list(self._entries)
        return list(self._entries[:limit])

    def get_entry(self, entry_id: str) -> QueryHistoryEntry | None:
        """Find a history entry by ID."""
        for entry in self._entries:
            if entry.id == entry_id:
                return entry
        return None

    def clear(self) -> None:
        """Remove all stored history entries."""
        self._entries.clear()

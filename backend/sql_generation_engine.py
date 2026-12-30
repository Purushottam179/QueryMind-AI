"""AI-powered SQL Generation Engine producing dialect SQL, explanations, and uncertainty info."""

from __future__ import annotations

from typing import Any

from backend.models import (
    ClarificationAnswer,
    ConversationContext,
    DatabaseSchema,
    NLUAnalysis,
    SQLGenerationResult,
)
from prompts.sql_generation_prompts import (
    build_sql_generation_messages,
    build_sql_repair_messages,
)
from services.llm_service import LLMService
from utils.exceptions import LLMServiceError, SQLGenerationError
from utils.helpers import strip_markdown_fences
from utils.logger import get_logger

logger = get_logger(__name__)


def _clean_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    result: list[str] = []
    seen: set[str] = set()
    for item in raw:
        val = str(item).strip()
        if val and val.lower() not in seen:
            seen.add(val.lower())
            result.append(val)
    return result


class SQLGenerationEngine:
    """Generates and repairs read-only SQL via LLMService without executing SQL."""

    def __init__(
        self,
        llm_service: LLMService,
        *,
        default_limit: int = 1000,
    ) -> None:
        self._llm_service = llm_service
        self._default_limit = default_limit

    def generate_sql(
        self,
        question: str,
        schema: DatabaseSchema,
        *,
        dialect: str = "sqlite",
        clarification_history: list[ClarificationAnswer] | None = None,
        best_guess_interpretation: str = "",
        nlu_analysis: NLUAnalysis | None = None,
        corrections: list[str] | None = None,
        combined_request: str = "",
        session_context_summary: str = "",
        conversation_context: ConversationContext | None = None,
    ) -> SQLGenerationResult:
        """Generate SQL query, explanation, involved tables/columns, and confidence metadata."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise SQLGenerationError("Cannot generate SQL from an empty question.")

        effective_history = (
            list(clarification_history)
            if clarification_history is not None
            else (
                list(conversation_context.clarification_history)
                if conversation_context
                else []
            )
        )
        effective_nlu = (
            nlu_analysis
            if nlu_analysis is not None
            else (conversation_context.nlu_analysis if conversation_context else None)
        )
        effective_corrections = (
            list(corrections)
            if corrections is not None
            else (list(conversation_context.corrections) if conversation_context else [])
        )
        effective_combined = combined_request or (
            conversation_context.enriched_question if conversation_context else ""
        )

        messages = build_sql_generation_messages(
            question=cleaned_question,
            schema=schema,
            clarification_history=effective_history,
            dialect=dialect,
            best_guess_interpretation=best_guess_interpretation,
            default_limit=self._default_limit,
            nlu_analysis=effective_nlu,
            corrections=effective_corrections,
            combined_request=effective_combined,
            session_context_summary=session_context_summary,
            conversation_context=conversation_context,
        )
        try:
            payload, _ = self._llm_service.complete_json(messages)
        except LLMServiceError as exc:
            raise SQLGenerationError(
                f"SQL generation failed: {exc.message}",
                original_error=exc,
            ) from exc

        return self._parse_payload(
            payload, schema=schema, was_repaired=False, repair_attempts=0
        )

    def repair_sql(
        self,
        question: str,
        failed_sql: str,
        error_feedback: str,
        schema: DatabaseSchema,
        *,
        dialect: str = "sqlite",
        clarification_history: list[ClarificationAnswer] | None = None,
        attempt: int = 1,
    ) -> SQLGenerationResult:
        """Repair a SQL query using validation or database runtime error feedback."""
        messages = build_sql_repair_messages(
            question=question,
            failed_sql=failed_sql,
            error_feedback=error_feedback,
            schema=schema,
            clarification_history=list(clarification_history or []),
            dialect=dialect,
        )
        try:
            payload, _ = self._llm_service.complete_json(messages)
        except LLMServiceError as exc:
            raise SQLGenerationError(
                f"SQL repair attempt {attempt} failed: {exc.message}",
                original_error=exc,
            ) from exc

        logger.info("Generated repaired SQL on attempt %d.", attempt)
        return self._parse_payload(
            payload, schema=schema, was_repaired=True, repair_attempts=attempt
        )

    def _parse_payload(
        self,
        payload: dict[str, Any],
        *,
        schema: DatabaseSchema,
        was_repaired: bool,
        repair_attempts: int,
    ) -> SQLGenerationResult:
        can_answer = bool(payload.get("can_answer", True))
        raw_sql = str(payload.get("sql") or "").strip()
        cleaned_sql = strip_markdown_fences(raw_sql)

        explanation = str(payload.get("explanation") or "").strip()
        missing_elements = _clean_list(payload.get("missing_schema_elements"))
        raw_gap = payload.get("schema_gap_message")
        schema_gap_message = str(raw_gap).strip() if raw_gap else None

        raw_tables = payload.get("tables_involved")
        if raw_tables is None:
            raw_tables = payload.get("referenced_tables")
        tables_involved = self._normalize_tables(_clean_list(raw_tables), schema)
        columns_involved = _clean_list(payload.get("columns_involved"))

        assumptions = _clean_list(payload.get("assumptions"))
        uncertainty_indicators = _clean_list(payload.get("uncertainty_indicators"))

        try:
            confidence = max(0.0, min(1.0, float(payload.get("confidence", 0.9))))
        except (TypeError, ValueError):
            confidence = 0.9

        if not can_answer:
            gap_msg = (
                schema_gap_message
                or explanation
                or "The active database schema does not contain the information required to answer this question."
            )
            if not uncertainty_indicators:
                uncertainty_indicators = [
                    "Required table or column is missing from the active schema."
                ]
            return SQLGenerationResult(
                can_answer=False,
                sql="",
                explanation=explanation or gap_msg,
                assumptions=assumptions,
                referenced_tables=tables_involved,
                columns_involved=columns_involved,
                confidence=min(confidence, 0.25),
                uncertainty_indicators=uncertainty_indicators,
                missing_schema_elements=missing_elements,
                schema_gap_message=gap_msg,
                was_repaired=was_repaired,
                repair_attempts=repair_attempts,
            )

        if not cleaned_sql:
            raise SQLGenerationError("LLM returned an empty SQL query.")

        return SQLGenerationResult(
            can_answer=True,
            sql=cleaned_sql,
            explanation=explanation,
            assumptions=assumptions,
            referenced_tables=tables_involved,
            columns_involved=columns_involved,
            confidence=confidence,
            uncertainty_indicators=uncertainty_indicators,
            missing_schema_elements=missing_elements,
            schema_gap_message=schema_gap_message,
            was_repaired=was_repaired,
            repair_attempts=repair_attempts,
        )

    def _normalize_tables(
        self, candidates: list[str], schema: DatabaseSchema
    ) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()
        for item in candidates:
            matched = schema.get_table(item)
            name = matched.name if matched is not None else item
            if name.lower() not in seen:
                seen.add(name.lower())
                normalized.append(name)
        return normalized

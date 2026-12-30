"""Natural Language Understanding (NLU) Engine analyzing questions prior to SQL generation."""

from __future__ import annotations

from typing import Any

from backend.models import (
    AggregationRequirement,
    AmbiguousExpression,
    DatabaseSchema,
    FilterCondition,
    NLUAnalysis,
    SortingRequirement,
    TemporalConstraint,
)
from prompts.nlu_prompts import build_nlu_messages
from services.llm_service import LLMService
from utils.exceptions import LLMServiceError, NLUError
from utils.logger import get_logger

logger = get_logger(__name__)


def _clamp_confidence(value: Any, default: float = 0.85) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def _clean_str_list(raw: Any) -> list[str]:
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


class NaturalLanguageUnderstandingEngine:
    """Extracts structured semantic intent, schema references, constraints, and ambiguities."""

    def __init__(self, llm_service: LLMService) -> None:
        self._llm_service = llm_service

    def analyze(
        self,
        question: str,
        schema: DatabaseSchema,
    ) -> NLUAnalysis:
        """Analyze a natural-language question with database schema context (no SQL generated)."""
        cleaned = (question or "").strip()
        if not cleaned:
            raise NLUError("Question cannot be empty for NLU analysis.")

        messages = build_nlu_messages(cleaned, schema)
        try:
            payload, _ = self._llm_service.complete_json(messages)
        except LLMServiceError as exc:
            raise NLUError(
                f"Natural language understanding failed: {exc.message}",
                original_error=exc,
            ) from exc

        return self._normalize_payload(payload, schema)

    def analyze_to_json(
        self,
        question: str,
        schema: DatabaseSchema,
        *,
        indent: int = 2,
    ) -> str:
        """Run NLU analysis and return formatted structured JSON string."""
        return self.analyze(question, schema).to_json(indent=indent)

    def _normalize_payload(
        self,
        payload: dict[str, Any],
        schema: DatabaseSchema,
    ) -> NLUAnalysis:
        user_intent = str(payload.get("user_intent") or "analytical_query").strip()
        intent_summary = str(payload.get("intent_summary") or "").strip()

        required_tables = self._normalize_tables(
            _clean_str_list(payload.get("required_tables")), schema
        )
        relevant_columns = self._normalize_columns(
            _clean_str_list(payload.get("relevant_columns")),
            schema,
            required_tables,
        )

        aggregations = self._parse_aggregations(payload.get("aggregations"))
        filters = self._parse_filters(payload.get("filters"))
        sorting = self._parse_sorting(payload.get("sorting"))
        date_time_constraints = self._parse_temporal_constraints(
            payload.get("date_time_constraints")
        )
        missing_information = _clean_str_list(payload.get("missing_information"))
        ambiguous_expressions = self._parse_ambiguous_expressions(
            payload.get("ambiguous_expressions")
        )
        confidence = _clamp_confidence(payload.get("confidence", 0.9))

        return NLUAnalysis(
            user_intent=user_intent,
            intent_summary=intent_summary,
            required_tables=required_tables,
            relevant_columns=relevant_columns,
            aggregations=aggregations,
            filters=filters,
            sorting=sorting,
            date_time_constraints=date_time_constraints,
            missing_information=missing_information,
            ambiguous_expressions=ambiguous_expressions,
            confidence=confidence,
        )

    def _normalize_tables(
        self, raw_tables: list[str], schema: DatabaseSchema
    ) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()
        for candidate in raw_tables:
            matched = schema.get_table(candidate)
            name = matched.name if matched is not None else candidate
            if name.lower() not in seen:
                seen.add(name.lower())
                normalized.append(name)
        return normalized

    def _normalize_columns(
        self,
        raw_columns: list[str],
        schema: DatabaseSchema,
        required_tables: list[str],
    ) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()
        for raw_col in raw_columns:
            col_str = raw_col.strip()
            if "." in col_str:
                tbl_part, col_part = col_str.split(".", 1)
                table_schema = schema.get_table(tbl_part.strip())
                if table_schema is not None:
                    exact_col = next(
                        (
                            c.name
                            for c in table_schema.columns
                            if c.name.lower() == col_part.strip().lower()
                        ),
                        col_part.strip(),
                    )
                    col_str = f"{table_schema.name}.{exact_col}"
            else:
                for tbl in required_tables:
                    table_schema = schema.get_table(tbl)
                    if table_schema and table_schema.has_column(col_str):
                        exact_col = next(
                            c.name
                            for c in table_schema.columns
                            if c.name.lower() == col_str.lower()
                        )
                        col_str = f"{table_schema.name}.{exact_col}"
                        break

            if col_str.lower() not in seen:
                seen.add(col_str.lower())
                normalized.append(col_str)
        return normalized

    def _parse_aggregations(self, raw: Any) -> list[AggregationRequirement]:
        if not isinstance(raw, list):
            return []
        items: list[AggregationRequirement] = []
        for entry in raw:
            if isinstance(entry, str) and entry.strip():
                items.append(
                    AggregationRequirement(
                        function="unspecified",
                        metric_concept=entry.strip(),
                        description=entry.strip(),
                    )
                )
            elif isinstance(entry, dict):
                items.append(
                    AggregationRequirement(
                        function=str(entry.get("function") or "unspecified").strip(),
                        target_column=(
                            str(entry["target_column"]).strip()
                            if entry.get("target_column")
                            else None
                        ),
                        metric_concept=str(entry.get("metric_concept") or "").strip(),
                        group_by_columns=_clean_str_list(entry.get("group_by_columns")),
                        description=str(entry.get("description") or "").strip(),
                    )
                )
        return items

    def _parse_filters(self, raw: Any) -> list[FilterCondition]:
        if not isinstance(raw, list):
            return []
        items: list[FilterCondition] = []
        for entry in raw:
            if isinstance(entry, str) and entry.strip():
                items.append(
                    FilterCondition(
                        concept=entry.strip(),
                        description=entry.strip(),
                    )
                )
            elif isinstance(entry, dict):
                items.append(
                    FilterCondition(
                        column=(
                            str(entry["column"]).strip()
                            if entry.get("column")
                            else None
                        ),
                        concept=str(entry.get("concept") or "").strip(),
                        operator=str(entry.get("operator") or "unspecified").strip(),
                        value=(
                            str(entry["value"]).strip()
                            if entry.get("value") is not None
                            else None
                        ),
                        is_explicit=bool(entry.get("is_explicit", True)),
                        description=str(entry.get("description") or "").strip(),
                    )
                )
        return items

    def _parse_sorting(self, raw: Any) -> SortingRequirement | None:
        if raw is None:
            return None
        if isinstance(raw, str):
            text = raw.strip()
            return SortingRequirement(description=text) if text else None
        if isinstance(raw, dict):
            limit_val: int | None = None
            raw_limit = raw.get("limit")
            if raw_limit is not None:
                try:
                    limit_val = int(raw_limit)
                except (TypeError, ValueError):
                    limit_val = None
            direction = str(raw.get("direction") or "unspecified").strip().lower()
            if direction not in {"asc", "desc", "unspecified"}:
                direction = "unspecified"
            return SortingRequirement(
                sort_by=(
                    str(raw["sort_by"]).strip() if raw.get("sort_by") else None
                ),
                direction=direction,
                limit=limit_val,
                is_criteria_specified=bool(raw.get("is_criteria_specified", True)),
                description=str(raw.get("description") or "").strip(),
            )
        return None

    def _parse_temporal_constraints(self, raw: Any) -> list[TemporalConstraint]:
        if not isinstance(raw, list):
            return []
        items: list[TemporalConstraint] = []
        for entry in raw:
            if isinstance(entry, str) and entry.strip():
                items.append(
                    TemporalConstraint(
                        expression=entry.strip(),
                        is_relative=True,
                        description=entry.strip(),
                    )
                )
            elif isinstance(entry, dict):
                expr = str(entry.get("expression") or "").strip()
                if not expr:
                    continue
                items.append(
                    TemporalConstraint(
                        expression=expr,
                        target_column=(
                            str(entry["target_column"]).strip()
                            if entry.get("target_column")
                            else None
                        ),
                        granularity=str(entry.get("granularity") or "").strip(),
                        is_relative=bool(entry.get("is_relative", False)),
                        requires_clarification=bool(
                            entry.get("requires_clarification", False)
                        ),
                        description=str(entry.get("description") or "").strip(),
                    )
                )
        return items

    def _parse_ambiguous_expressions(self, raw: Any) -> list[AmbiguousExpression]:
        if not isinstance(raw, list):
            return []
        items: list[AmbiguousExpression] = []
        for entry in raw:
            if isinstance(entry, str) and entry.strip():
                items.append(
                    AmbiguousExpression(
                        expression=entry.strip(),
                        ambiguity_reason="Expression is underspecified or subjective.",
                    )
                )
            elif isinstance(entry, dict):
                expr = str(entry.get("expression") or "").strip()
                if not expr:
                    continue
                items.append(
                    AmbiguousExpression(
                        expression=expr,
                        ambiguity_reason=str(
                            entry.get("ambiguity_reason")
                            or "Multiple plausible SQL interpretations."
                        ).strip(),
                        possible_interpretations=_clean_str_list(
                            entry.get("possible_interpretations")
                        ),
                        requires_clarification=bool(
                            entry.get("requires_clarification", True)
                        ),
                    )
                )
        return items

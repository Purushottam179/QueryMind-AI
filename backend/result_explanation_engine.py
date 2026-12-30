"""AI-powered Result Explanation Engine grounded strictly in Pandas DataFrame facts."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from backend.models import (
    QueryExecutionResult,
    ResultExplanation,
    ValueHighlight,
)
from prompts.result_explanation_prompts import build_result_explanation_messages
from services.llm_service import LLMService
from utils.exceptions import LLMServiceError, ResultExplanationError
from utils.logger import get_logger

logger = get_logger(__name__)

_YEAR_MONTH_PATTERN = re.compile(r"^\d{4}-\d{2}$")
_DATE_NAME_HINTS = ("date", "month", "week", "year", "day", "time", "quarter")
_NUMBER_EXTRACT_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _is_id_column(col_name: str) -> bool:
    lower = col_name.lower()
    return lower == "id" or lower.endswith("_id")


def _format_scalar(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "N/A"
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{int(value):,}" if value.is_integer() else f"{value:,.2f}"
    return str(value)


def _is_temporal_column(df: pd.DataFrame, col_name: str) -> bool:
    series = df[col_name]
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    non_null = series.dropna().astype(str)
    if non_null.empty:
        return False
    if all(_YEAR_MONTH_PATTERN.match(v.strip()) for v in non_null.head(20)):
        return True
    lower = col_name.lower()
    return any(hint in lower for hint in _DATE_NAME_HINTS) and not pd.api.types.is_numeric_dtype(series)


def _extract_numeric_float(text: str) -> float | None:
    cleaned = text.replace(",", "").strip()
    match = _NUMBER_EXTRACT_RE.search(cleaned)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


class ResultExplanationEngine:
    """Analyzes executed DataFrames and produces concise, strictly grounded explanations."""

    def __init__(
        self,
        llm_service: LLMService,
        *,
        max_rows_in_prompt: int = 25,
    ) -> None:
        self._llm_service = llm_service
        self._max_rows_in_prompt = max_rows_in_prompt

    def explain(
        self,
        *,
        question: str,
        sql: str,
        execution: QueryExecutionResult,
    ) -> ResultExplanation:
        """Analyze successful QueryExecutionResult and return a grounded ResultExplanation."""
        if not execution.success:
            raise ResultExplanationError(
                "Cannot explain results for a failed query execution."
            )

        df: pd.DataFrame | None = execution.dataframe
        if execution.is_empty or df is None or df.empty:
            record_msg = (
                execution.summary_message
                or f"0 records returned across columns: {', '.join(execution.column_names) or 'none'}."
            )
            return ResultExplanation(
                summary="No matching records were returned for this query.",
                key_observations=[
                    "The SQL query executed cleanly without errors, but no rows matched the criteria."
                ],
                highest_value=None,
                lowest_value=None,
                important_trends=[],
                record_summary=record_msg,
                grounded_stats={
                    "row_count": 0,
                    "column_names": list(execution.column_names),
                    "truncated": False,
                },
                is_llm_generated=False,
            )

        facts, verified_extremes = self._compute_dataframe_facts(df, execution)
        sample_rows = self._serialize_rows(df.head(self._max_rows_in_prompt))

        messages = build_result_explanation_messages(
            question=question,
            sql=sql,
            verified_stats=facts,
            sample_rows=sample_rows,
        )
        try:
            payload, _ = self._llm_service.complete_json(messages)
            return self._normalize_llm_explanation(
                payload,
                question=question,
                execution=execution,
                facts=facts,
                verified_extremes=verified_extremes,
            )
        except LLMServiceError as exc:
            logger.warning(
                "LLM explanation unavailable (%s); using grounded deterministic summary.",
                exc.message,
            )
            return self._build_deterministic_explanation(
                question=question,
                execution=execution,
                facts=facts,
                verified_extremes=verified_extremes,
            )

    def _compute_dataframe_facts(
        self,
        df: pd.DataFrame,
        execution: QueryExecutionResult,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        numeric_cols = [
            str(col)
            for col in df.columns
            if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col])
        ]
        non_id_numeric = [col for col in numeric_cols if not _is_id_column(col)]
        metric_cols = non_id_numeric or numeric_cols

        temporal_cols = [
            str(col) for col in df.columns if _is_temporal_column(df, str(col))
        ]
        label_cols = [
            str(col)
            for col in df.columns
            if str(col) not in numeric_cols
        ]
        label_col = label_cols[0] if label_cols else None

        numeric_summaries: dict[str, dict[str, Any]] = {}
        column_extremes: dict[str, dict[str, Any]] = {}

        for col in metric_cols:
            series = df[col].dropna()
            if series.empty:
                continue
            max_idx = series.idxmax()
            min_idx = series.idxmin()
            max_val = float(series.loc[max_idx])
            min_val = float(series.loc[min_idx])

            max_label = (
                _format_scalar(df.loc[max_idx, label_col])
                if label_col
                else f"Row {int(max_idx) + 1}"
            )
            min_label = (
                _format_scalar(df.loc[min_idx, label_col])
                if label_col
                else f"Row {int(min_idx) + 1}"
            )

            numeric_summaries[col] = {
                "sum": round(float(series.sum()), 4),
                "mean": round(float(series.mean()), 4),
                "median": round(float(series.median()), 4),
                "min": min_val,
                "max": max_val,
                "highest_row_label": max_label,
                "lowest_row_label": min_label,
            }
            column_extremes[col] = {
                "max_raw": max_val,
                "min_raw": min_val,
                "highest": ValueHighlight(
                    label=max_label,
                    column=col,
                    value=_format_scalar(series.loc[max_idx]),
                ),
                "lowest": ValueHighlight(
                    label=min_label,
                    column=col,
                    value=_format_scalar(series.loc[min_idx]),
                ),
            }

        primary_metric = metric_cols[0] if metric_cols and metric_cols[0] in column_extremes else None
        primary_highest = (
            column_extremes[primary_metric]["highest"] if primary_metric else None
        )
        primary_lowest = (
            column_extremes[primary_metric]["lowest"] if primary_metric else None
        )

        trend_facts = self._compute_trend_facts(
            df, temporal_cols=temporal_cols, metric_col=primary_metric
        )

        facts: dict[str, Any] = {
            "row_count": len(df),
            "column_count": len(df.columns),
            "column_names": [str(c) for c in df.columns],
            "truncated": execution.truncated,
            "primary_metric": primary_metric,
            "label_column": label_col,
            "numeric_summaries": numeric_summaries,
            "trend": trend_facts,
        }
        verified_extremes: dict[str, Any] = {
            "primary_metric": primary_metric,
            "highest": primary_highest,
            "lowest": primary_lowest,
            "by_column": column_extremes,
            "trend_summary": trend_facts.get("summary") if trend_facts else None,
        }
        return facts, verified_extremes

    def _compute_trend_facts(
        self,
        df: pd.DataFrame,
        *,
        temporal_cols: list[str],
        metric_col: str | None,
    ) -> dict[str, Any] | None:
        if not temporal_cols or not metric_col or len(df) < 2:
            return None

        time_col = temporal_cols[0]
        ordered = df[[time_col, metric_col]].dropna().sort_values(by=time_col)
        if len(ordered) < 2:
            return None

        first_period = _format_scalar(ordered[time_col].iloc[0])
        last_period = _format_scalar(ordered[time_col].iloc[-1])
        first_val = float(ordered[metric_col].iloc[0])
        last_val = float(ordered[metric_col].iloc[-1])
        delta = last_val - first_val
        pct_change = (
            round((delta / abs(first_val)) * 100.0, 2) if first_val != 0 else None
        )

        direction = "upward" if delta > 0 else ("downward" if delta < 0 else "flat")
        pct_text = f" ({pct_change:+.1f}%)" if pct_change is not None else ""
        summary = (
            f"{metric_col.replace('_', ' ')} moved {direction} from "
            f"{_format_scalar(first_val)} ({first_period}) to "
            f"{_format_scalar(last_val)} ({last_period}){pct_text}."
        )
        return {
            "time_column": time_col,
            "metric_column": metric_col,
            "start_period": first_period,
            "end_period": last_period,
            "start_value": first_val,
            "end_value": last_val,
            "delta": round(delta, 4),
            "pct_change": pct_change,
            "direction": direction,
            "summary": summary,
        }

    def _normalize_llm_explanation(
        self,
        payload: dict[str, Any],
        *,
        question: str,
        execution: QueryExecutionResult,
        facts: dict[str, Any],
        verified_extremes: dict[str, Any],
    ) -> ResultExplanation:
        summary = str(payload.get("summary") or "").strip()
        if not summary:
            summary = self._default_summary(question, execution)

        observations = [
            str(item).strip()
            for item in (payload.get("key_observations") or [])
            if str(item).strip()
        ]
        trends = [
            str(item).strip()
            for item in (payload.get("important_trends") or [])
            if str(item).strip()
        ]
        if not trends and verified_extremes.get("trend_summary"):
            trends = [str(verified_extremes["trend_summary"])]

        highest_val = self._verify_extreme(
            payload.get("highest_value"),
            kind="highest",
            verified_extremes=verified_extremes,
        )
        lowest_val = self._verify_extreme(
            payload.get("lowest_value"),
            kind="lowest",
            verified_extremes=verified_extremes,
        )

        record_summary = str(payload.get("record_summary") or "").strip()
        if not record_summary or str(execution.row_count) not in record_summary.replace(",", ""):
            record_summary = self._default_record_summary(execution)

        return ResultExplanation(
            summary=summary,
            key_observations=observations,
            highest_value=highest_val,
            lowest_value=lowest_val,
            important_trends=trends,
            record_summary=record_summary,
            grounded_stats=facts,
            is_llm_generated=True,
        )

    def _verify_extreme(
        self,
        raw_highlight: Any,
        *,
        kind: str,
        verified_extremes: dict[str, Any],
    ) -> ValueHighlight | None:
        fallback: ValueHighlight | None = verified_extremes.get(kind)
        if not isinstance(raw_highlight, dict):
            return fallback

        col = str(raw_highlight.get("column") or "").strip()
        val_str = str(raw_highlight.get("value") or "").strip()
        label = str(raw_highlight.get("label") or "").strip()

        by_column: dict[str, dict[str, Any]] = verified_extremes.get("by_column") or {}
        if col not in by_column:
            return fallback

        verified_item: ValueHighlight = by_column[col][kind]
        expected_raw = float(
            by_column[col]["max_raw" if kind == "highest" else "min_raw"]
        )
        parsed_num = _extract_numeric_float(val_str)
        if parsed_num is None or abs(parsed_num - expected_raw) > 0.05:
            logger.info(
                "Replaced unverified %s value '%s' for column '%s' with grounded value '%s'.",
                kind,
                val_str,
                col,
                verified_item.value,
            )
            return verified_item

        return ValueHighlight(
            label=label or verified_item.label,
            column=col,
            value=val_str or verified_item.value,
        )

    def _build_deterministic_explanation(
        self,
        *,
        question: str,
        execution: QueryExecutionResult,
        facts: dict[str, Any],
        verified_extremes: dict[str, Any],
    ) -> ResultExplanation:
        highest: ValueHighlight | None = verified_extremes.get("highest")
        lowest: ValueHighlight | None = verified_extremes.get("lowest")
        observations: list[str] = []

        if highest is not None and lowest is not None and execution.row_count > 1:
            observations.append(
                f"Highest {highest.column.replace('_', ' ')} is {highest.value} ({highest.label})."
            )
            observations.append(
                f"Lowest {lowest.column.replace('_', ' ')} is {lowest.value} ({lowest.label})."
            )
        elif highest is not None:
            observations.append(
                f"{highest.column.replace('_', ' ')} is {highest.value}."
            )

        trend_summary = verified_extremes.get("trend_summary")
        trends = [str(trend_summary)] if trend_summary else []

        return ResultExplanation(
            summary=self._default_summary(question, execution),
            key_observations=observations,
            highest_value=highest,
            lowest_value=lowest,
            important_trends=trends,
            record_summary=self._default_record_summary(execution),
            grounded_stats=facts,
            is_llm_generated=False,
        )

    def _default_summary(
        self, question: str, execution: QueryExecutionResult
    ) -> str:
        clean_q = question.strip().rstrip("?")
        if execution.row_count == 1:
            return f"Here is the result for '{clean_q}'."
        return f"Here are the {execution.row_count} record(s) returned for '{clean_q}'."

    def _default_record_summary(self, execution: QueryExecutionResult) -> str:
        trunc = " (truncated to configured limit)" if execution.truncated else ""
        cols = ", ".join(execution.column_names)
        return (
            f"Returned {execution.row_count:,} record(s){trunc} across "
            f"{len(execution.column_names)} column(s): {cols}."
        )

    def _serialize_rows(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for record in df.to_dict(orient="records"):
            cleaned: dict[str, Any] = {}
            for k, v in record.items():
                if isinstance(v, pd.Timestamp):
                    cleaned[str(k)] = v.strftime("%Y-%m-%d")
                elif pd.isna(v):
                    cleaned[str(k)] = None
                else:
                    cleaned[str(k)] = v
            rows.append(cleaned)
        return rows

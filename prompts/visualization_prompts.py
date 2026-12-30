"""Deterministic title and data-insight helpers for result visualizations."""

from __future__ import annotations

import pandas as pd

from backend.models import ChartType


def _humanize_column(col_name: str | None) -> str:
    if not col_name:
        return ""
    return col_name.replace("_", " ").strip().title()


def infer_chart_title(
    question: str,
    chart_type: ChartType,
    x_column: str | None,
    y_column: str | None,
) -> str:
    """Create a concise human-readable chart title from axes or question."""
    if chart_type == ChartType.KPI and y_column:
        return _humanize_column(y_column)
    if x_column and y_column:
        x_label = _humanize_column(x_column)
        y_label = _humanize_column(y_column)
        if chart_type in (ChartType.LINE, ChartType.AREA):
            return f"{y_label} Over {x_label}"
        if chart_type == ChartType.PIE:
            return f"{y_label} Share by {x_label}"
        if chart_type == ChartType.SCATTER:
            return f"{y_label} vs. {x_label}"
        return f"{y_label} by {x_label}"
    if question.strip():
        cleaned = question.strip().rstrip("?")
        return cleaned[:70] + ("..." if len(cleaned) > 70 else "")
    return "Query Results"


def summarize_dataframe_insight(
    df: pd.DataFrame,
    x_column: str | None,
    y_column: str | None,
) -> str:
    """Generate a factual one-line takeaway directly from Pandas query results."""
    if df.empty:
        return "Query returned 0 rows."

    row_count = len(df)
    if y_column and y_column in df.columns and pd.api.types.is_numeric_dtype(df[y_column]):
        series = df[y_column].dropna()
        if series.empty:
            return f"Returned {row_count} row(s)."
        if row_count == 1:
            return f"{_humanize_column(y_column)}: {series.iloc[0]:,.2f}."
        max_idx = series.idxmax()
        max_val = series.loc[max_idx]
        total_val = series.sum()
        if x_column and x_column in df.columns:
            top_label = df.loc[max_idx, x_column]
            return (
                f"Across {row_count} records, highest {_humanize_column(y_column)} is "
                f"{top_label} ({max_val:,.2f}); combined sum is {total_val:,.2f}."
            )
        return (
            f"Returned {row_count} rows; {_humanize_column(y_column)} ranges from "
            f"{series.min():,.2f} to {max_val:,.2f}."
        )
    return f"Returned {row_count} row(s) across {len(df.columns)} column(s)."

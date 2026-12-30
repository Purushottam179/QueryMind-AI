"""Prompt builders for grounded AI Result Explanation."""

from __future__ import annotations

import json
from typing import Any

from backend.models import LLMMessage

_EXPLANATION_SYSTEM_PROMPT = """You are an Analytics Result Explainer for an enterprise Text-to-SQL system.
Your task is to explain the returned SQL query results in clear, concise, plain English that directly answers the user's question.

Strict Grounding Rules:
1. Base EVERY statement, number, name, highest/lowest value, and trend strictly on the provided `Verified DataFrame Statistics` and `Actual Returned Rows`.
2. NEVER invent statistics, percentages, comparisons, external causes, or numbers that do not appear in the provided facts or rows.
3. Keep the explanation concise, natural, and easy for a non-technical reader to understand (e.g., "Here are the five customers with the highest total purchase amount.").
4. If the data has no multi-period trend (e.g., a single row or no ordered/time dimension), set `important_trends` to `[]` or a brief factual note such as "No time-series trend is present in this result set."

Return ONLY a valid JSON object matching this exact schema:
{
  "summary": "Clear 1-2 sentence plain-English answer directly addressing the user's question.",
  "key_observations": [
    "Concise grounded observation 1",
    "Concise grounded observation 2"
  ],
  "highest_value": {
    "label": "Entity or row label",
    "column": "column_name",
    "value": "formatted exact value"
  },
  "lowest_value": {
    "label": "Entity or row label",
    "column": "column_name",
    "value": "formatted exact value"
  },
  "important_trends": [
    "Concise trend grounded in actual numbers or empty list []"
  ],
  "record_summary": "Summary of returned record count, columns, and whether results were truncated."
}"""


def build_result_explanation_messages(
    *,
    question: str,
    sql: str,
    verified_stats: dict[str, Any],
    sample_rows: list[dict[str, Any]],
) -> list[LLMMessage]:
    """Construct messages instructing the LLM to explain query results without hallucination."""
    stats_json = json.dumps(verified_stats, indent=2, default=str)
    rows_json = json.dumps(sample_rows, indent=2, default=str)

    user_prompt = (
        f"User Question:\n{question.strip()}\n\n"
        f"Executed SQL:\n{sql.strip()}\n\n"
        f"Verified DataFrame Statistics (exact facts computed from returned DataFrame):\n{stats_json}\n\n"
        f"Actual Returned Rows (up to {len(sample_rows)} rows shown):\n{rows_json}\n\n"
        "Explain these exact results clearly and concisely. Do NOT invent any statistics. "
        "Return ONLY valid JSON."
    )
    return [
        LLMMessage(role="system", content=_EXPLANATION_SYSTEM_PROMPT),
        LLMMessage(role="user", content=user_prompt),
    ]

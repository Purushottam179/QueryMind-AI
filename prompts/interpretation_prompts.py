"""Prompt builders for Multiple Interpretation Detection before SQL generation."""

from __future__ import annotations

from backend.models import DatabaseSchema, LLMMessage, NLUAnalysis
from prompts.base import build_schema_context_block

_INTERPRETATION_SYSTEM_PROMPT = """You are a Multiple Interpretation Detection Engine for an enterprise Text-to-SQL assistant.
Your role is to identify when a natural-language business question has MULTIPLE genuinely distinct, valid SQL interpretations that would produce significantly different query results.

Reference Example:
User: "Show monthly customer performance."
Valid interpretations grounded in a customers + orders schema:
1. "Monthly customer spending" — Total monetary spend (`SUM(orders.amount)`) per month (optionally broken down by customer).
2. "Monthly number of orders" — Total order volume (`COUNT(orders.order_id)`) per month.
3. "Monthly number of unique customers" — Active purchasing customer count (`COUNT(DISTINCT orders.customer_id)`) per month.
4. "Monthly average order value" — Average spend per order (`AVG(orders.amount)`) per month.

Rules:
1. Identify 2 to 4 genuinely distinct, schema-grounded interpretations ONLY when the question admits meaningfully different SQL metrics, entities, or thresholds that produce significantly different results.
2. If the user's question already has one unambiguous meaning (e.g., "Count customers by city", "Top 5 products ordered by price DESC"), set `"has_multiple_interpretations": false`, `"selection_required": false`, and `"interpretations": []`.
3. Never silently choose one interpretation when alternatives differ substantially — set `"selection_required": true`.
4. Rank interpretations from most to least relevant (`relevance_score` 0.0 to 1.0).
5. Use only tables and columns present in the provided Database Schema.

Return ONLY a valid JSON object matching this exact schema:
{
  "has_multiple_interpretations": boolean,
  "selection_required": boolean,
  "summary": "Brief explanation of why multiple meanings exist or confirming single clear meaning.",
  "interpretations": [
    {
      "id": "interp_1",
      "title": "Short user-friendly interpretation label",
      "description": "Clear plain-English description of what metric and rows will be returned.",
      "metric_formula": "Conceptual SQL aggregation/filter expression (e.g., SUM(orders.amount) grouped by month)",
      "tables_involved": ["table1"],
      "result_impact": "How this differs from the alternative interpretations.",
      "relevance_score": 0.95
    }
  ]
}"""


def build_interpretation_messages(
    question: str,
    schema: DatabaseSchema,
    nlu_analysis: NLUAnalysis | None = None,
) -> list[LLMMessage]:
    """Construct LLM messages for detecting distinct valid interpretations of a question."""
    schema_block = build_schema_context_block(schema, include_samples=False)
    nlu_section = (
        f"\nStructured NLU Context:\n{nlu_analysis.to_json(indent=None)}\n"
        if nlu_analysis is not None
        else ""
    )
    user_prompt = (
        f"Database Schema:\n{schema_block}\n"
        f"{nlu_section}\n"
        f"User Natural Language Question:\n{question.strip()}\n\n"
        "Determine if this question has multiple valid SQL interpretations that produce significantly "
        "different results. If yes, return the top 2-4 interpretations ranked by relevance; otherwise "
        "return `has_multiple_interpretations: false`. Return ONLY valid JSON."
    )
    return [
        LLMMessage(role="system", content=_INTERPRETATION_SYSTEM_PROMPT),
        LLMMessage(role="user", content=user_prompt),
    ]

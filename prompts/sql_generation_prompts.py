"""Prompt builders for dialect-aware SQL generation and SQL repair."""

from __future__ import annotations

from backend.models import (
    ClarificationAnswer,
    ConversationContext,
    DatabaseSchema,
    LLMMessage,
    NLUAnalysis,
)
from prompts.base import build_schema_context_block, format_clarification_history

_SQL_GEN_SYSTEM_PROMPT = """You are a senior database & analytics engineer generating accurate, read-only SQL queries from natural-language questions.

Strict Capabilities & Rules:
1. Generate ONLY a single read-only `SELECT` (or `WITH ... SELECT`) statement compatible with the target SQL dialect (SQLite by default).
2. NEVER emit `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `TRUNCATE`, `ATTACH`, `PRAGMA`, or multiple semicolon-separated statements.
3. Use ONLY tables and columns that exist verbatim in the provided Database Schema. NEVER invent or hallucinate missing tables or columns.
4. If the schema does NOT contain the required tables or columns to answer the user's question:
   - Set `"can_answer": false`, `"sql": ""`, list missing concepts in `"missing_schema_elements"`, and explain clearly in `"schema_gap_message"` and `"explanation"` instead of inventing columns!
5. Follow the extracted Table Relationships explicitly when writing `JOIN` (`INNER JOIN` / `LEFT JOIN`) operations, using readable table aliases.
6. Support full analytical SQL when needed:
   - `WHERE` filtering conditions
   - Aggregate functions (`SUM`, `COUNT`, `AVG`, `MIN`, `MAX`)
   - `GROUP BY` and `HAVING`
   - Nested queries / subqueries / CTEs (`WITH ...`)
   - `ORDER BY` and `LIMIT` (at most the configured max row limit unless returning a single ungrouped aggregate row)
   - Date filtering and grouping (for SQLite, use `date(...)`, `strftime('%Y-%m', col)`, ISO `YYYY-MM-DD` comparisons)
7. Honor the User-Selected Interpretation (if provided), every clarification response, user correction, and conversation context detail strictly. NEVER switch away from the selected interpretation.
8. Report accurate `"tables_involved"`, `"columns_involved"`, `"confidence"` (0.0-1.0), and any `"uncertainty_indicators"`.

Return ONLY a valid JSON object matching this exact schema:
{
  "can_answer": true,
  "sql": "Single executable SELECT SQL statement (or empty string if can_answer is false)",
  "explanation": "Clear explanation of what the SQL query computes (or why schema cannot answer it).",
  "tables_involved": ["table1", "table2"],
  "columns_involved": ["table1.col1", "table2.col2"],
  "confidence": 0.95,
  "uncertainty_indicators": ["Optional note if any edge case or minor assumption remains"],
  "assumptions": ["Any minor formatting or tie-breaker assumptions"],
  "missing_schema_elements": [],
  "schema_gap_message": null
}"""


_SQL_REPAIR_SYSTEM_PROMPT = """You are a senior SQL debugger fixing a failed Text-to-SQL query.
Carefully inspect the validation or database error feedback alongside the Database Schema, column descriptions, and table relationships.

Strict Rules:
1. Return ONLY a single read-only `SELECT` (or `WITH ... SELECT`) statement in the target dialect.
2. Use ONLY tables and columns present verbatim in the Database Schema.
3. Preserve the original user intent, clarification responses, and corrections.
4. If repair reveals the schema fundamentally lacks a required concept, set `"can_answer": false` and explain in `"schema_gap_message"`.

Return ONLY a valid JSON object matching this exact schema:
{
  "can_answer": true,
  "sql": "Corrected single executable SELECT SQL statement",
  "explanation": "Brief note explaining what was fixed and what the query returns.",
  "tables_involved": ["table1"],
  "columns_involved": ["table1.col1"],
  "confidence": 0.9,
  "uncertainty_indicators": [],
  "assumptions": [],
  "missing_schema_elements": [],
  "schema_gap_message": null
}"""


def _format_relationships_block(schema: DatabaseSchema) -> str:
    if not schema.relationships:
        return "None explicitly declared."
    return "\n".join(
        f"- {rel.source_table} -> {rel.target_table} ({rel.relationship_type}): {rel.join_condition}"
        for rel in schema.relationships
    )


def _format_conversation_turns(context: ConversationContext | None) -> str:
    if context is None or not context.turns:
        return ""
    lines = [
        f"- [{turn.role} / {turn.turn_type}]: {turn.content}"
        for turn in context.turns[-10:]
    ]
    return "\n".join(lines)


def build_sql_generation_messages(
    question: str,
    schema: DatabaseSchema,
    clarification_history: list[ClarificationAnswer],
    dialect: str,
    best_guess_interpretation: str = "",
    default_limit: int = 1000,
    nlu_analysis: NLUAnalysis | None = None,
    corrections: list[str] | None = None,
    combined_request: str = "",
    session_context_summary: str = "",
    conversation_context: ConversationContext | None = None,
) -> list[LLMMessage]:
    """Build prompt messages combining question, clarifications, schema, relationships, and context."""
    schema_block = build_schema_context_block(schema, include_samples=True)
    relationships_block = _format_relationships_block(schema)
    history_block = format_clarification_history(clarification_history)
    turns_block = _format_conversation_turns(conversation_context)

    combined_section = (
        f"\nCombined Complete User Request:\n{combined_request}\n"
        if combined_request and combined_request != question.strip()
        else ""
    )
    corrections_section = (
        "\nUser Corrections / Refinements (MUST take precedence if updating earlier terms):\n"
        + "\n".join(f"- {item}" for item in corrections)
        + "\n"
        if corrections
        else ""
    )
    session_section = (
        f"\nPrior Session Questions:\n{session_context_summary}\n"
        if session_context_summary
        else ""
    )
    turns_section = (
        f"\nConversation Context Turns:\n{turns_block}\n"
        if turns_block
        else ""
    )
    selected_interpretation = (
        conversation_context.selected_interpretation
        if conversation_context is not None
        else None
    )
    selected_interp_section = ""
    if selected_interpretation is not None:
        formula_line = (
            f"- Metric / SQL Formula Hint: {selected_interpretation.metric_formula}\n"
            if selected_interpretation.metric_formula
            else ""
        )
        tables_line = (
            f"- Target Tables: {', '.join(selected_interpretation.tables_involved)}\n"
            if selected_interpretation.tables_involved
            else ""
        )
        selected_interp_section = (
            "\nUser-Selected Interpretation (MANDATORY — generate SQL strictly for this meaning):\n"
            f"- Title: {selected_interpretation.title}\n"
            f"- Description: {selected_interpretation.description}\n"
            f"{formula_line}"
            f"{tables_line}"
        )

    interpretation_section = (
        f"\nResolved Interpretation:\n{best_guess_interpretation}\n"
        if best_guess_interpretation
        else ""
    )
    nlu_section = (
        f"\nStructured NLU Analysis:\n{nlu_analysis.to_json()}\n"
        if nlu_analysis is not None
        else ""
    )

    user_prompt = (
        f"Target SQL Dialect: {dialect}\n"
        f"Maximum Row Limit: {default_limit}\n\n"
        f"Database Schema & Column Descriptions:\n{schema_block}\n\n"
        f"Table Relationships:\n{relationships_block}\n\n"
        f"{session_section}"
        f"Original User Question:\n{question.strip()}\n"
        f"{combined_section}"
        f"{selected_interp_section}"
        f"{corrections_section}"
        f"{turns_section}"
        f"{nlu_section}"
        f"{interpretation_section}\n"
        f"Clarification Responses:\n{history_block}\n\n"
        "Generate the exact SQL query (or report schema gap if required data is absent). "
        "Return ONLY valid JSON."
    )
    return [
        LLMMessage(role="system", content=_SQL_GEN_SYSTEM_PROMPT),
        LLMMessage(role="user", content=user_prompt),
    ]


def build_sql_repair_messages(
    question: str,
    failed_sql: str,
    error_feedback: str,
    schema: DatabaseSchema,
    clarification_history: list[ClarificationAnswer],
    dialect: str,
) -> list[LLMMessage]:
    """Build messages for repairing a query that failed SQLGlot validation or execution."""
    schema_block = build_schema_context_block(schema, include_samples=True)
    relationships_block = _format_relationships_block(schema)
    history_block = format_clarification_history(clarification_history)

    user_prompt = (
        f"Target SQL Dialect: {dialect}\n\n"
        f"Database Schema & Column Descriptions:\n{schema_block}\n\n"
        f"Table Relationships:\n{relationships_block}\n\n"
        f"User Question:\n{question.strip()}\n\n"
        f"Resolved Clarifications:\n{history_block}\n\n"
        f"Failed SQL:\n{failed_sql}\n\n"
        f"Validation / Execution Error:\n{error_feedback}\n\n"
        "Fix the SQL query using only valid schema identifiers and return ONLY valid JSON."
    )
    return [
        LLMMessage(role="system", content=_SQL_REPAIR_SYSTEM_PROMPT),
        LLMMessage(role="user", content=user_prompt),
    ]

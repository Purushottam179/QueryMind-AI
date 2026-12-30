"""Prompt builders for AI-assisted read-only SQL optimization analysis."""

from __future__ import annotations

from backend.models import DatabaseSchema, LLMMessage, OptimizationFinding
from prompts.base import build_schema_context_block

_SQL_OPT_SYSTEM_PROMPT = """You are a senior database performance architect analyzing a valid read-only SQL query.
Inspect the query alongside the schema, primary/foreign keys, relationships, row counts, and static AST findings across 6 areas:

1. `unnecessary_join`: Joins to tables whose columns are unused and whose removal cannot alter row counts or filtering.
2. `redundant_condition`: Duplicate predicates, tautologies (1=1), redundant DISTINCT paired with GROUP BY, or single-item IN clauses.
3. `inefficient_structure`: Non-sargable expressions on indexed/filter columns (e.g., functions wrapping date columns in WHERE), SELECT *, or correlated subqueries / IN (SELECT ...) that work better as JOIN or CTE.
4. `expensive_operation`: Leading-wildcard LIKE ('%...'), CROSS JOINs, high-cardinality COUNT(DISTINCT ...), unindexed sorting, or cross-column OR predicates.
5. `index_recommendations`: Concrete CREATE INDEX statements on foreign keys, WHERE filters, GROUP BY, or ORDER BY columns (skip columns that are already single-column primary keys).
6. `alternative_structure`: Equivalent cleaner/faster SQL structures (CTEs, pre-aggregated subqueries, EXISTS semi-joins, sargable range predicates).

Strict Rules:
- `"optimized_sql"` MUST be a single read-only `SELECT` (or `WITH ... SELECT`) query valid in the target SQL dialect.
- NEVER emit DDL/DML (`CREATE`, `DROP`, `INSERT`, `UPDATE`, `DELETE`, `ALTER`) inside `"optimized_sql"` — index suggestions belong ONLY in `"index_recommendations"`.
- NEVER invent table or column names not present verbatim in the Database Schema.
- Preserve exact query results and semantics. If the original query is already optimal, return it cleanly as `"optimized_sql"` and set `"has_improvements": false`.

Return ONLY a valid JSON object matching this exact schema:
{
  "has_improvements": boolean,
  "optimized_sql": "Single optimized read-only SELECT query",
  "summary": "1-2 sentence assessment of optimization opportunities or why query is already efficient.",
  "findings": [
    {
      "category": "unnecessary_join | redundant_condition | inefficient_structure | expensive_operation | alternative_structure",
      "severity": "high | medium | low | info",
      "title": "Short finding headline",
      "explanation": "Clear explanation of the issue and why the change helps.",
      "expected_impact": "e.g., Eliminates unnecessary table scan / enables index range seek."
    }
  ],
  "index_recommendations": [
    {
      "table_name": "orders",
      "columns": ["status", "order_date"],
      "index_name": "idx_orders_status_order_date",
      "create_statement": "CREATE INDEX IF NOT EXISTS idx_orders_status_order_date ON orders (status, order_date);",
      "rationale": "Speeds up status filtering combined with date-range scans."
    }
  ],
  "alternative_structures": [
    "Description of alternative SQL structure (e.g., pre-aggregate orders in a CTE before joining customers)."
  ]
}"""


def build_sql_optimization_messages(
    *,
    sql: str,
    schema: DatabaseSchema,
    dialect: str,
    question: str = "",
    static_findings: list[OptimizationFinding] | None = None,
) -> list[LLMMessage]:
    """Build LLM prompt messages for SQL optimization analysis."""
    schema_block = build_schema_context_block(schema, include_samples=False)
    findings_block = (
        "\n".join(
            f"- [{item.category.value} | {item.severity.value}] {item.title}: {item.explanation}"
            for item in static_findings
        )
        if static_findings
        else "None identified by AST pre-scan."
    )
    question_section = (
        f"Original User Question:\n{question.strip()}\n\n"
        if question.strip()
        else ""
    )

    user_prompt = (
        f"Target SQL Dialect: {dialect}\n\n"
        f"Database Schema & Relationships:\n{schema_block}\n\n"
        f"{question_section}"
        f"Generated SQL Query to Analyze:\n```sql\n{sql.strip()}\n```\n\n"
        f"Static AST Findings:\n{findings_block}\n\n"
        "Analyze unnecessary joins, redundant conditions, inefficient query structures, "
        "appropriate indexes, potentially expensive operations, and alternative SQL structures. "
        "Return ONLY valid JSON."
    )
    return [
        LLMMessage(role="system", content=_SQL_OPT_SYSTEM_PROMPT),
        LLMMessage(role="user", content=user_prompt),
    ]

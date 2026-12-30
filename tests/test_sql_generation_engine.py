"""Tests for the AI-powered SQL Generation Engine."""

from __future__ import annotations

import json

import pytest

from backend.models import (
    ClarificationAnswer,
    ConversationContext,
    DatabaseSchema,
)
from backend.sql_generation_engine import SQLGenerationEngine
from tests.conftest import build_mock_llm_service
from utils.exceptions import SQLGenerationError


def test_generate_sql_strips_fences_and_returns_full_metadata(
    extracted_schema: DatabaseSchema,
) -> None:
    payload = json.dumps(
        {
            "can_answer": True,
            "sql": (
                "```sql\n"
                "SELECT c.city, COUNT(DISTINCT o.order_id) AS order_count, SUM(o.amount) AS total_revenue\n"
                "FROM customers c\n"
                "JOIN orders o ON c.customer_id = o.customer_id\n"
                "WHERE o.status = 'completed' AND o.order_date >= '2026-01-01'\n"
                "GROUP BY c.city\n"
                "HAVING SUM(o.amount) > 2000\n"
                "ORDER BY total_revenue DESC\n"
                "LIMIT 10\n"
                "```"
            ),
            "explanation": "Computes 2026 completed revenue by city using JOIN, GROUP BY, HAVING, and LIMIT.",
            "tables_involved": ["CUSTOMERS", "orders"],
            "columns_involved": [
                "customers.city",
                "orders.order_id",
                "orders.customer_id",
                "orders.amount",
                "orders.status",
                "orders.order_date",
            ],
            "confidence": 0.93,
            "uncertainty_indicators": ["Assumes calendar year 2026 starts 2026-01-01."],
            "assumptions": ["Excluded pending, cancelled, and refunded orders."],
        }
    )
    llm_svc, fake_client = build_mock_llm_service([payload])
    engine = SQLGenerationEngine(llm_svc, default_limit=500)

    context = ConversationContext(
        original_question="Show top cities by completed 2026 revenue above 2000",
        clarification_history=[
            ClarificationAnswer(
                question_id="r1_q1",
                question_text="Order status?",
                answer="Completed orders only",
            )
        ],
        corrections=["Only cities with revenue over 2000"],
        enriched_question="Show top cities by completed 2026 revenue above 2000 (Clarified: Order status? -> Completed orders only | Corrections: Only cities with revenue over 2000)",
    )

    result = engine.generate_sql(
        context.original_question,
        extracted_schema,
        dialect="sqlite",
        conversation_context=context,
    )
    assert result.can_answer is True
    assert result.sql.startswith("SELECT c.city")
    assert "```" not in result.sql
    assert result.tables_involved == ["customers", "orders"]
    assert result.referenced_tables == ["customers", "orders"]
    assert "orders.amount" in result.columns_involved
    assert result.confidence == pytest.approx(0.93)
    assert result.uncertainty_level == "medium"
    assert len(result.uncertainty_indicators) == 1
    assert result.was_repaired is False

    # Confirm schema, column descriptions, relationships, and context were passed to LLM
    user_prompt = fake_client.chat.completions.calls[0]["messages"][1]["content"]
    assert "Table Relationships:" in user_prompt
    assert "orders.customer_id = customers.customer_id" in user_prompt
    assert "Total monetary value of the order in USD." in user_prompt
    assert "Only cities with revenue over 2000" in user_prompt


def test_schema_gap_informs_user_instead_of_inventing_columns(
    extracted_schema: DatabaseSchema,
) -> None:
    payload = json.dumps(
        {
            "can_answer": False,
            "sql": "",
            "explanation": "The database does not store employee salaries or HR records.",
            "missing_schema_elements": ["employees table", "salary column"],
            "schema_gap_message": "Cannot answer because there is no employee or salary table/column in the active schema.",
            "tables_involved": [],
            "columns_involved": [],
            "confidence": 0.0,
            "uncertainty_indicators": ["Requested concept absent from schema."],
        }
    )
    llm_svc, _ = build_mock_llm_service([payload])
    engine = SQLGenerationEngine(llm_svc)

    result = engine.generate_sql(
        "What is the average salary by department?",
        extracted_schema,
        dialect="sqlite",
    )
    assert result.can_answer is False
    assert result.sql == ""
    assert result.uncertainty_level == "high"
    assert "salary column" in result.missing_schema_elements
    assert "no employee or salary" in (result.schema_gap_message or "")


def test_repair_sql_marks_repair_metadata(
    extracted_schema: DatabaseSchema,
) -> None:
    payload = json.dumps(
        {
            "can_answer": True,
            "sql": "SELECT SUM(amount) AS total_revenue FROM orders WHERE status = 'completed'",
            "explanation": "Replaced invalid column revenue with amount.",
            "tables_involved": ["orders"],
            "columns_involved": ["orders.amount", "orders.status"],
            "confidence": 0.9,
        }
    )
    llm_svc, _ = build_mock_llm_service([payload])
    engine = SQLGenerationEngine(llm_svc)

    repaired = engine.repair_sql(
        question="Total revenue",
        failed_sql="SELECT SUM(revenue) FROM orders",
        error_feedback="Column 'revenue' does not exist on table 'orders'.",
        schema=extracted_schema,
        dialect="sqlite",
        attempt=1,
    )
    assert repaired.was_repaired is True
    assert repaired.repair_attempts == 1
    assert "amount" in repaired.sql
    assert repaired.uncertainty_level == "low"


def test_empty_sql_when_can_answer_true_raises_error(
    extracted_schema: DatabaseSchema,
) -> None:
    payload = json.dumps({"can_answer": True, "sql": "   ", "explanation": "missing"})
    llm_svc, _ = build_mock_llm_service([payload])
    engine = SQLGenerationEngine(llm_svc)

    with pytest.raises(SQLGenerationError):
        engine.generate_sql("Show customers", extracted_schema, dialect="sqlite")

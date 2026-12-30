"""Tests for the Intelligent Clarification Engine."""

from __future__ import annotations

import json

import pytest

from backend.clarification_engine import ClarificationEngine
from backend.models import (
    AmbiguityType,
    ClarificationAnswer,
    ClarificationStatus,
    ConversationContext,
    DatabaseSchema,
)
from tests.conftest import build_mock_llm_service
from utils.exceptions import ClarificationError


def test_clear_question_marks_ready_for_sql_without_unnecessary_questions(
    extracted_schema: DatabaseSchema,
) -> None:
    payload = json.dumps(
        {
            "status": "READY_FOR_SQL",
            "is_ambiguous": False,
            "confidence": 0.97,
            "summary": "Unambiguous city customer count query.",
            "ambiguity_types": [],
            "detected_ambiguities": [],
            "best_guess_interpretation": "Count customers grouped by city.",
            "questions": [],
        }
    )
    llm_svc, _ = build_mock_llm_service([payload])
    engine = ClarificationEngine(llm_svc, max_clarification_rounds=5)

    analysis = engine.analyze(
        "Count customers by city",
        extracted_schema,
        dialect="sqlite",
    )
    assert analysis.status == ClarificationStatus.READY_FOR_SQL
    assert analysis.is_ambiguous is False
    assert analysis.current_question is None
    assert analysis.questions == []
    assert analysis.confidence == pytest.approx(0.97)


def test_enforces_one_question_at_a_time_even_if_llm_returns_multiple(
    extracted_schema: DatabaseSchema,
) -> None:
    payload = json.dumps(
        {
            "status": "NEEDS_CLARIFICATION",
            "is_ambiguous": True,
            "confidence": 0.42,
            "summary": "Top 5 customers requires ranking criteria and status filter.",
            "ambiguity_types": ["ambiguous_ranking_criteria", "ambiguous_reference"],
            "detected_ambiguities": ["ranking metric", "order status filter"],
            "questions": [
                {
                    "id": "q1",
                    "question": "Should customers be ranked by total spending, number of orders, or average order value?",
                    "ambiguity_type": "ambiguous_ranking_criteria",
                    "rationale": "Different ranking metrics produce different top 5 customers.",
                    "options": [
                        "Total spending (SUM of orders.amount)",
                        "Number of orders (COUNT of orders)",
                        "Average order value (AVG of orders.amount)",
                    ],
                },
                {
                    "id": "q2",
                    "question": "Should cancelled or refunded orders be excluded?",
                    "ambiguity_type": "ambiguous_reference",
                    "options": ["Completed orders only", "All orders"],
                },
            ],
        }
    )
    llm_svc, _ = build_mock_llm_service([payload])
    engine = ClarificationEngine(llm_svc, max_clarification_rounds=5)

    analysis = engine.analyze(
        "Show top 5 customers.",
        extracted_schema,
        dialect="sqlite",
    )
    assert analysis.status == ClarificationStatus.NEEDS_CLARIFICATION
    assert analysis.is_ambiguous is True
    assert len(analysis.questions) == 1
    assert analysis.current_question is not None
    assert (
        analysis.current_question.ambiguity_type == AmbiguityType.AMBIGUOUS_RANKING
    )
    assert len(analysis.current_question.options) == 3
    assert set(analysis.ambiguity_types) == {
        AmbiguityType.AMBIGUOUS_RANKING,
        AmbiguityType.AMBIGUOUS_REFERENCE,
    }


def test_detects_all_seven_ambiguity_types_and_examples(
    extracted_schema: DatabaseSchema,
) -> None:
    recent_orders_payload = json.dumps(
        {
            "status": "NEEDS_CLARIFICATION",
            "is_ambiguous": True,
            "confidence": 0.4,
            "summary": "Time period for 'recent' is unclear.",
            "ambiguity_types": ["unclear_date_range"],
            "questions": [
                {
                    "question": "What time period should be considered recent?",
                    "ambiguity_type": "unclear_date_range",
                    "options": ["Last 7 days", "Last 30 days", "Last 90 days"],
                }
            ],
        }
    )
    expensive_products_payload = json.dumps(
        {
            "status": "NEEDS_CLARIFICATION",
            "is_ambiguous": True,
            "confidence": 0.45,
            "summary": "'expensive' lacks a price threshold or top-N rule.",
            "ambiguity_types": ["unclear_numerical_condition"],
            "questions": [
                {
                    "question": "Would you like to see the most expensive products or products above a specific price?",
                    "ambiguity_type": "unclear_numerical_condition",
                    "options": [
                        "Top 10 most expensive products",
                        "Products priced above $200",
                        "Products priced above $400",
                    ],
                }
            ],
        }
    )
    comparison_payload = json.dumps(
        {
            "status": "NEEDS_CLARIFICATION",
            "is_ambiguous": True,
            "confidence": 0.4,
            "summary": "Comparison baseline and grouping/aggregation are unclear.",
            "ambiguity_types": [
                "missing_aggregation_criteria",
                "missing_grouping_condition",
                "missing_comparison_criteria",
            ],
            "questions": [
                {
                    "question": "What baseline should product performance be compared against?",
                    "ambiguity_type": "missing_comparison_criteria",
                    "options": ["Previous month", "Category average"],
                }
            ],
        }
    )

    llm_svc, _ = build_mock_llm_service(
        [recent_orders_payload, expensive_products_payload, comparison_payload]
    )
    engine = ClarificationEngine(llm_svc)

    res_recent = engine.analyze("Show recent orders.", extracted_schema, dialect="sqlite")
    assert res_recent.current_question is not None
    assert res_recent.current_question.ambiguity_type == AmbiguityType.UNCLEAR_DATE_RANGE

    res_exp = engine.analyze("Show expensive products.", extracted_schema, dialect="sqlite")
    assert res_exp.current_question is not None
    assert (
        res_exp.current_question.ambiguity_type
        == AmbiguityType.UNCLEAR_NUMERICAL_CONDITION
    )

    res_cmp = engine.analyze(
        "Which products performed better?", extracted_schema, dialect="sqlite"
    )
    assert set(res_cmp.ambiguity_types) == {
        AmbiguityType.MISSING_AGGREGATION,
        AmbiguityType.MISSING_GROUPING,
        AmbiguityType.MISSING_COMPARISON,
    }


def test_multi_round_memory_and_duplicate_question_suppression(
    extracted_schema: DatabaseSchema,
) -> None:
    round1_payload = json.dumps(
        {
            "status": "NEEDS_CLARIFICATION",
            "is_ambiguous": True,
            "summary": "Need ranking criteria first.",
            "questions": [
                {
                    "question": "Should customers be ranked by total spending, number of orders, or average order value?",
                    "ambiguity_type": "ambiguous_ranking_criteria",
                    "options": ["Total spending", "Number of orders", "Average order value"],
                }
            ],
        }
    )
    # Simulate LLM echoing the already-asked question in round 1
    duplicate_round2_payload = json.dumps(
        {
            "status": "NEEDS_CLARIFICATION",
            "is_ambiguous": True,
            "summary": "Duplicate check.",
            "questions": [
                {
                    "question": "Should customers be ranked by total spending, number of orders, or average order value?",
                    "ambiguity_type": "ambiguous_ranking_criteria",
                    "options": ["Total spending", "Number of orders"],
                }
            ],
        }
    )
    llm_svc, fake_client = build_mock_llm_service(
        [round1_payload, duplicate_round2_payload]
    )
    engine = ClarificationEngine(llm_svc, max_clarification_rounds=5)

    r1 = engine.analyze("Show top 5 customers.", extracted_schema, dialect="sqlite")
    assert r1.status == ClarificationStatus.NEEDS_CLARIFICATION

    ctx = ConversationContext(original_question="Show top 5 customers.")
    ctx = engine.record_answer(ctx, r1.current_question, "Total spending")
    assert ctx.clarification_round == 1
    assert len(ctx.clarification_history) == 1
    assert "Total spending" in ctx.enriched_question

    r2 = engine.analyze(
        ctx.original_question,
        extracted_schema,
        dialect="sqlite",
        clarification_history=ctx.clarification_history,
        clarification_round=ctx.clarification_round,
    )
    assert r2.status == ClarificationStatus.READY_FOR_SQL
    assert r2.current_question is None
    assert "Total spending" in fake_client.chat.completions.calls[1]["messages"][1]["content"]


def test_max_clarification_rounds_marks_ready_for_sql(
    extracted_schema: DatabaseSchema,
) -> None:
    llm_svc, fake_client = build_mock_llm_service([])
    engine = ClarificationEngine(llm_svc, max_clarification_rounds=2)

    history = [
        ClarificationAnswer(
            question_id="r1_q1",
            question_text="Status?",
            answer="completed orders only",
        )
    ]
    analysis = engine.analyze(
        "What is revenue?",
        extracted_schema,
        dialect="sqlite",
        clarification_history=history,
        clarification_round=2,
    )
    assert analysis.status == ClarificationStatus.READY_FOR_SQL
    assert analysis.is_ambiguous is False
    assert len(fake_client.chat.completions.calls) == 0
    assert "completed orders only" in analysis.best_guess_interpretation


def test_empty_question_raises_clarification_error(
    extracted_schema: DatabaseSchema,
) -> None:
    llm_svc, _ = build_mock_llm_service([])
    engine = ClarificationEngine(llm_svc)
    with pytest.raises(ClarificationError):
        engine.analyze("   ", extracted_schema, dialect="sqlite")

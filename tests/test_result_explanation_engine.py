"""Tests for the AI-powered Result Explanation Engine and hallucination guards."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from backend.models import ExecutionStatus, QueryExecutionResult
from backend.result_explanation_engine import ResultExplanationEngine
from services.llm_service import LLMService
from tests.conftest import build_mock_llm_service
from utils.exceptions import ResultExplanationError


def _make_top_customers_execution() -> QueryExecutionResult:
    df = pd.DataFrame(
        {
            "customer_name": [
                "Sophia Chen",
                "Chloe Dubois",
                "Aarav Mehta",
                "Elena Rostova",
                "Noah Kim",
            ],
            "total_spending": [14992.0, 9694.0, 7956.0, 8160.0, 3264.0],
        }
    )
    return QueryExecutionResult(
        success=True,
        status=ExecutionStatus.SUCCESS,
        is_empty=False,
        sql="SELECT c.customer_name, SUM(o.amount) AS total_spending ...",
        dataframe=df,
        row_count=5,
        column_names=["customer_name", "total_spending"],
        execution_time_ms=4.2,
    )


def test_explain_top_customers_returns_grounded_observations_and_extremes() -> None:
    payload = json.dumps(
        {
            "summary": "Here are the five customers with the highest total purchase amount.",
            "key_observations": [
                "Sophia Chen leads all customers with 14,992 in total spending.",
                "Top 5 customer spending ranges from 3,264 to 14,992.",
            ],
            "highest_value": {
                "label": "Sophia Chen",
                "column": "total_spending",
                "value": "14,992",
            },
            "lowest_value": {
                "label": "Noah Kim",
                "column": "total_spending",
                "value": "3,264",
            },
            "important_trends": [],
            "record_summary": "Returned 5 records across customer_name and total_spending.",
        }
    )
    llm_svc, fake_client = build_mock_llm_service([payload])
    engine = ResultExplanationEngine(llm_svc)
    execution = _make_top_customers_execution()

    explanation = engine.explain(
        question="Who are the top 5 customers by spending?",
        sql=execution.sql,
        execution=execution,
    )
    assert explanation.is_llm_generated is True
    assert "five customers" in explanation.summary.lower()
    assert explanation.highest_value is not None
    assert explanation.highest_value.label == "Sophia Chen"
    assert explanation.highest_value.value == "14,992"
    assert explanation.lowest_value is not None
    assert explanation.lowest_value.label == "Noah Kim"
    assert "5 records" in explanation.record_summary
    assert explanation.grounded_stats["row_count"] == 5

    prompt_sent = fake_client.chat.completions.calls[0]["messages"][1]["content"]
    assert "Verified DataFrame Statistics" in prompt_sent
    assert "Sophia Chen" in prompt_sent


def test_anti_hallucination_overrides_fabricated_extreme_values() -> None:
    payload = json.dumps(
        {
            "summary": "Here are the five customers with the highest total purchase amount.",
            "key_observations": ["Customer totals retrieved."],
            "highest_value": {
                "label": "Sophia Chen",
                "column": "total_spending",
                "value": "999,999.00",
            },
            "lowest_value": {
                "label": "Fake Person",
                "column": "nonexistent_col",
                "value": "1.00",
            },
            "important_trends": [],
            "record_summary": "Returned 5 records.",
        }
    )
    llm_svc, _ = build_mock_llm_service([payload])
    engine = ResultExplanationEngine(llm_svc)
    execution = _make_top_customers_execution()

    explanation = engine.explain(
        question="Who are the top 5 customers by spending?",
        sql=execution.sql,
        execution=execution,
    )
    assert explanation.highest_value is not None
    assert explanation.highest_value.value == "14,992"
    assert explanation.lowest_value is not None
    assert explanation.lowest_value.label == "Noah Kim"
    assert explanation.lowest_value.value == "3,264"


def test_trend_detection_and_deterministic_fallback_when_llm_unavailable() -> None:
    df = pd.DataFrame(
        {
            "order_month": ["2026-01", "2026-02", "2026-03"],
            "monthly_revenue": [4000.0, 5000.0, 7500.0],
        }
    )
    execution = QueryExecutionResult(
        success=True,
        status=ExecutionStatus.SUCCESS,
        is_empty=False,
        sql="SELECT strftime('%Y-%m', order_date) AS order_month, SUM(amount) AS monthly_revenue FROM orders GROUP BY 1",
        dataframe=df,
        row_count=3,
        column_names=["order_month", "monthly_revenue"],
        execution_time_ms=3.1,
    )
    unconfigured_llm = LLMService(
        api_key="",
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
    )
    engine = ResultExplanationEngine(unconfigured_llm)

    explanation = engine.explain(
        question="Show monthly revenue trend",
        sql=execution.sql,
        execution=execution,
    )
    assert explanation.is_llm_generated is False
    assert explanation.highest_value is not None and explanation.highest_value.value == "7,500"
    assert explanation.lowest_value is not None and explanation.lowest_value.value == "4,000"
    assert len(explanation.important_trends) == 1
    assert "upward" in explanation.important_trends[0]
    assert "3 record(s)" in explanation.record_summary


def test_empty_results_and_failed_execution_handling() -> None:
    llm_svc, _ = build_mock_llm_service([])
    engine = ResultExplanationEngine(llm_svc)

    empty_exec = QueryExecutionResult(
        success=True,
        status=ExecutionStatus.EMPTY,
        is_empty=True,
        sql="SELECT order_id, amount FROM orders WHERE order_id = -1",
        dataframe=pd.DataFrame(columns=["order_id", "amount"]),
        row_count=0,
        column_names=["order_id", "amount"],
        summary_message="Query executed successfully in 1.20 ms and returned 0 records.",
    )
    empty_exp = engine.explain(
        question="Find order -1", sql=empty_exec.sql, execution=empty_exec
    )
    assert "no matching records" in empty_exp.summary.lower()
    assert empty_exp.highest_value is None
    assert empty_exp.lowest_value is None

    failed_exec = QueryExecutionResult(
        success=False,
        status=ExecutionStatus.FAILED,
        sql="SELECT bad FROM orders",
        error_message="no such column: bad",
    )
    with pytest.raises(ResultExplanationError):
        engine.explain(question="Bad query", sql=failed_exec.sql, execution=failed_exec)

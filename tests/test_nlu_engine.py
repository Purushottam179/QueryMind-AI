"""Tests for the Natural Language Understanding (NLU) Engine."""

from __future__ import annotations

import json

import pytest

from backend.models import DatabaseSchema
from backend.nlu_engine import NaturalLanguageUnderstandingEngine
from tests.conftest import build_mock_llm_service
from utils.exceptions import NLUError


def test_nlu_top_customers_identifies_missing_ranking_criteria(
    extracted_schema: DatabaseSchema,
) -> None:
    payload = json.dumps(
        {
            "user_intent": "ranking",
            "intent_summary": "Rank top customers.",
            "required_tables": ["customers", "orders"],
            "relevant_columns": [
                "customers.customer_id",
                "customers.customer_name",
                "orders.amount",
            ],
            "aggregations": [
                {
                    "function": "unspecified",
                    "target_column": "orders.amount",
                    "metric_concept": "customer value / spend or order count",
                    "group_by_columns": ["customers.customer_id", "customers.customer_name"],
                    "description": "Aggregate customer activity to rank top customers.",
                }
            ],
            "filters": [],
            "sorting": {
                "sort_by": None,
                "direction": "desc",
                "limit": None,
                "is_criteria_specified": False,
                "description": "Top customers ranking criteria and limit not specified.",
            },
            "date_time_constraints": [],
            "missing_information": [
                "ranking criteria (e.g., total spend vs. order count)",
                "number of top customers to return",
            ],
            "ambiguous_expressions": [
                {
                    "expression": "top",
                    "ambiguity_reason": "Ranking metric and top-N limit are missing.",
                    "possible_interpretations": [
                        "Top 5 or 10 by SUM(orders.amount)",
                        "Top 5 or 10 by COUNT(orders.order_id)",
                    ],
                    "requires_clarification": True,
                }
            ],
            "confidence": 0.92,
        }
    )
    llm_svc, fake_client = build_mock_llm_service([payload])
    engine = NaturalLanguageUnderstandingEngine(llm_svc)

    result = engine.analyze("Show top customers.", extracted_schema)
    result_dict = result.to_json_dict()

    assert result.user_intent == "ranking"
    assert set(result.required_tables) == {"customers", "orders"}
    assert "customers.customer_name" in result.relevant_columns
    assert result.sorting is not None and result.sorting.is_criteria_specified is False
    assert any("ranking criteria" in item for item in result.missing_information)
    assert any(expr.expression == "top" for expr in result.ambiguous_expressions)
    assert "sql" not in result_dict

    sent_prompt = fake_client.chat.completions.calls[0]["messages"][1]["content"]
    assert "TABLE customers" in sent_prompt
    assert "Do NOT generate SQL" in sent_prompt


def test_nlu_sales_last_month_identifies_date_filter_and_aggregation(
    extracted_schema: DatabaseSchema,
) -> None:
    payload = json.dumps(
        {
            "user_intent": "aggregation",
            "intent_summary": "Calculate total sales for last month.",
            "required_tables": ["orders"],
            "relevant_columns": ["orders.order_date", "orders.amount", "orders.status"],
            "aggregations": [
                {
                    "function": "SUM",
                    "target_column": "orders.amount",
                    "metric_concept": "sales",
                    "group_by_columns": [],
                    "description": "Sum sales amount over the last month.",
                }
            ],
            "filters": [
                {
                    "column": "orders.status",
                    "concept": "valid sales status",
                    "operator": "=",
                    "value": None,
                    "is_explicit": False,
                    "description": "Whether to exclude cancelled or refunded orders.",
                }
            ],
            "sorting": None,
            "date_time_constraints": [
                {
                    "expression": "last month",
                    "target_column": "orders.order_date",
                    "granularity": "month",
                    "is_relative": True,
                    "requires_clarification": True,
                    "description": "Relative date filter requiring calendar month boundaries.",
                }
            ],
            "missing_information": ["whether cancelled/refunded orders should be excluded"],
            "ambiguous_expressions": [
                {
                    "expression": "sales",
                    "ambiguity_reason": "Could mean gross order amounts or completed orders only.",
                    "possible_interpretations": ["Completed orders amount", "All orders amount"],
                    "requires_clarification": True,
                }
            ],
            "confidence": 0.9,
        }
    )
    llm_svc, _ = build_mock_llm_service([payload])
    engine = NaturalLanguageUnderstandingEngine(llm_svc)

    json_output = engine.analyze_to_json("Show sales last month.", extracted_schema)
    parsed = json.loads(json_output)

    assert parsed["user_intent"] == "aggregation"
    assert parsed["required_tables"] == ["orders"]
    assert parsed["aggregations"][0]["function"] == "SUM"
    assert parsed["date_time_constraints"][0]["expression"] == "last month"
    assert parsed["date_time_constraints"][0]["is_relative"] is True
    assert "sql" not in parsed


def test_nlu_expensive_products_identifies_subjective_threshold_ambiguity(
    extracted_schema: DatabaseSchema,
) -> None:
    payload = json.dumps(
        {
            "user_intent": "filtering",
            "intent_summary": "Find expensive products.",
            "required_tables": ["products"],
            "relevant_columns": ["products.product_name", "products.price", "products.category"],
            "aggregations": [],
            "filters": [
                {
                    "column": "products.price",
                    "concept": "expensive",
                    "operator": ">",
                    "value": None,
                    "is_explicit": False,
                    "description": "Subjective price filter without numeric threshold.",
                }
            ],
            "sorting": {
                "sort_by": "products.price",
                "direction": "desc",
                "limit": None,
                "is_criteria_specified": False,
                "description": "May require sorting descending by price if top-N is preferred.",
            },
            "date_time_constraints": [],
            "missing_information": [
                "minimum price threshold for 'expensive' or top-N product count"
            ],
            "ambiguous_expressions": [
                {
                    "expression": "expensive",
                    "ambiguity_reason": "'expensive' is subjective without a numeric price cutoff or top-N limit.",
                    "possible_interpretations": [
                        "Products with price > $300",
                        "Top 5 highest-priced products",
                    ],
                    "requires_clarification": True,
                }
            ],
            "confidence": 0.88,
        }
    )
    llm_svc, _ = build_mock_llm_service([payload])
    engine = NaturalLanguageUnderstandingEngine(llm_svc)

    result = engine.analyze("Find expensive products.", extracted_schema)
    assert result.required_tables == ["products"]
    assert result.filters[0].column == "products.price"
    assert result.ambiguous_expressions[0].expression == "expensive"
    assert result.has_ambiguities_or_gaps() is True


def test_nlu_normalizes_case_and_handles_empty_question(
    extracted_schema: DatabaseSchema,
) -> None:
    payload = json.dumps(
        {
            "user_intent": "lookup",
            "required_tables": ["CUSTOMERS"],
            "relevant_columns": ["city"],
            "aggregations": ["count customers"],
            "filters": ["city filter"],
            "date_time_constraints": ["2026"],
            "missing_information": [],
            "ambiguous_expressions": [],
        }
    )
    llm_svc, _ = build_mock_llm_service([payload])
    engine = NaturalLanguageUnderstandingEngine(llm_svc)

    res = engine.analyze("List customer cities", extracted_schema)
    assert res.required_tables == ["customers"]
    assert res.relevant_columns == ["customers.city"]
    assert res.aggregations[0].metric_concept == "count customers"
    assert res.filters[0].concept == "city filter"
    assert res.date_time_constraints[0].expression == "2026"

    with pytest.raises(NLUError):
        engine.analyze("   ", extracted_schema)

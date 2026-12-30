"""Tests for Multiple Interpretation Detection, selection pause, SQL generation flow, and UI."""

from __future__ import annotations

import json

from streamlit.testing.v1 import AppTest

from backend.clarification_engine import ClarificationEngine
from backend.interpretation_detector import InterpretationDetector
from backend.models import (
    ClarificationStatus,
    ConversationContext,
    ConversationSession,
    DatabaseSchema,
    PipelineResponse,
    PipelineStage,
)
from backend.pipeline import TextToSQLPipeline
from backend.query_execution_engine import QueryExecutionEngine
from backend.sql_generation_engine import SQLGenerationEngine
from backend.sql_validation_engine import SQLValidationEngine
from backend.visualization_engine import VisualizationEngine
from database.connection_manager import DatabaseConnectionManager
from services.schema_service import SchemaExtractionService
from tests.conftest import build_mock_llm_service


def test_detects_monthly_customer_performance_four_interpretations(
    extracted_schema: DatabaseSchema,
) -> None:
    detector = InterpretationDetector(llm_service=None)
    result = detector.detect(
        "Show monthly customer performance.",
        extracted_schema,
        use_llm=False,
    )

    assert result.has_multiple_interpretations is True
    assert result.selection_required is True
    titles = [item.title.lower() for item in result.interpretations]
    assert len(titles) == 4
    assert any("spending" in t for t in titles)
    assert any("number of orders" in t for t in titles)
    assert any("unique customers" in t for t in titles)
    assert any("average order value" in t for t in titles)


def test_unambiguous_question_skips_interpretation_prompt(
    extracted_schema: DatabaseSchema,
) -> None:
    llm_svc, fake_client = build_mock_llm_service([])
    detector = InterpretationDetector(llm_svc)

    res_count = detector.detect("Count customers by city", extracted_schema)
    assert res_count.has_multiple_interpretations is False
    assert res_count.selection_required is False
    assert len(fake_client.chat.completions.calls) == 0

    res_price = detector.detect("List top 5 products by price", extracted_schema)
    assert res_price.has_multiple_interpretations is False
    assert res_price.selection_required is False
    assert len(fake_client.chat.completions.calls) == 0


def test_llm_discovered_interpretations_merged_and_ranked(
    extracted_schema: DatabaseSchema,
) -> None:
    llm_payload = json.dumps(
        {
            "has_multiple_interpretations": True,
            "selection_required": True,
            "summary": "Monthly sales can represent completed revenue or gross line-item volume.",
            "interpretations": [
                {
                    "id": "i1",
                    "title": "Monthly completed order revenue",
                    "description": "Sum of completed orders.amount per month.",
                    "metric_formula": "ROUND(SUM(orders.amount), 2)",
                    "tables_involved": ["orders"],
                    "result_impact": "Excludes pending/cancelled/refunded revenue.",
                    "relevance_score": 0.94,
                },
                {
                    "id": "i2",
                    "title": "Monthly item unit volume",
                    "description": "Sum of order_items.quantity per month.",
                    "metric_formula": "SUM(order_items.quantity)",
                    "tables_involved": ["orders", "order_items"],
                    "result_impact": "Returns unit counts instead of dollar totals.",
                    "relevance_score": 0.85,
                },
            ],
        }
    )
    llm_svc, _ = build_mock_llm_service([llm_payload])
    detector = InterpretationDetector(llm_svc)

    result = detector.detect("Show monthly sales", extracted_schema)
    assert result.has_multiple_interpretations is True
    assert result.selection_required is True
    assert len(result.interpretations) == 2
    assert result.interpretations[0].title == "Monthly completed order revenue"


def test_pipeline_does_not_silently_choose_and_uses_selected_interpretation_for_sql(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    llm_responses = [
        # 1. After user picks interpretation -> clarification sees selection and marks READY_FOR_SQL
        json.dumps(
            {
                "status": "READY_FOR_SQL",
                "is_ambiguous": False,
                "confidence": 0.95,
                "summary": "User explicitly selected Monthly number of unique customers.",
                "questions": [],
            }
        ),
        # 2. SQL Generation strictly honoring the selected interpretation
        json.dumps(
            {
                "can_answer": True,
                "sql": (
                    "SELECT strftime('%Y-%m', order_date) AS order_month, "
                    "COUNT(DISTINCT customer_id) AS unique_customers "
                    "FROM orders GROUP BY strftime('%Y-%m', order_date) "
                    "ORDER BY order_month"
                ),
                "explanation": "Computes monthly count of unique ordering customers.",
                "tables_involved": ["orders"],
                "columns_involved": ["orders.order_date", "orders.customer_id"],
                "confidence": 0.96,
            }
        ),
        # 3. Switching to alternative interpretation ("Monthly average order value")
        json.dumps(
            {
                "status": "READY_FOR_SQL",
                "is_ambiguous": False,
                "confidence": 0.96,
                "summary": "Switched to Monthly average order value.",
                "questions": [],
            }
        ),
        # 4. Alternative SQL Generation
        json.dumps(
            {
                "can_answer": True,
                "sql": (
                    "SELECT strftime('%Y-%m', order_date) AS order_month, "
                    "ROUND(AVG(amount), 2) AS avg_order_value "
                    "FROM orders GROUP BY strftime('%Y-%m', order_date) "
                    "ORDER BY order_month"
                ),
                "explanation": "Computes monthly average order value.",
                "tables_involved": ["orders"],
                "columns_involved": ["orders.order_date", "orders.amount"],
                "confidence": 0.96,
            }
        ),
    ]
    llm_svc, fake_client = build_mock_llm_service(llm_responses)

    # Use schema/NLU interpretation detector with llm_service=None so mock queue maps cleanly
    pipeline = TextToSQLPipeline(
        connection_manager=connection_manager,
        schema_service=schema_service,
        nlu_engine=None,
        interpretation_detector=InterpretationDetector(llm_service=None),
        clarification_engine=ClarificationEngine(llm_svc),
        sql_generator=SQLGenerationEngine(llm_svc),
        sql_validator=SQLValidationEngine(),
        query_executor=QueryExecutionEngine(connection_manager),
        visualization_engine=VisualizationEngine(),
    )

    session = ConversationSession()
    # Even with bypass_clarification=True, must NOT silently choose one when materially different
    step1 = pipeline.start_query(
        "Show monthly customer performance.",
        bypass_clarification=True,
        session=session,
    )
    assert step1.stage == PipelineStage.AWAITING_INTERPRETATION
    assert step1.validation is None
    assert step1.execution is None
    assert step1.interpretation_detection is not None
    assert len(step1.interpretation_detection.interpretations) == 4

    unique_cust_option = next(
        item
        for item in step1.interpretation_detection.interpretations
        if "unique customers" in item.title.lower()
    )
    step2 = pipeline.submit_interpretation(
        step1.context, unique_cust_option, session=session
    )
    assert step2.stage == PipelineStage.COMPLETED
    assert step2.context.selected_interpretation is not None
    assert "unique customers" in step2.context.selected_interpretation.title.lower()
    assert step2.execution is not None and step2.execution.success
    assert "unique_customers" in step2.execution.dataframe.columns

    # Verify SQL prompt explicitly mandated the user-selected interpretation
    sql_prompt_sent = fake_client.chat.completions.calls[1]["messages"][1]["content"]
    assert "User-Selected Interpretation (MANDATORY" in sql_prompt_sent
    assert unique_cust_option.title in sql_prompt_sent
    assert "COUNT(DISTINCT orders.customer_id)" in sql_prompt_sent

    # Verify user can also switch to another interpretation cleanly
    aov_option = next(
        item
        for item in step1.interpretation_detection.interpretations
        if "average order value" in item.title.lower()
    )
    step3 = pipeline.submit_interpretation(step2.context, aov_option, session=session)
    assert step3.stage == PipelineStage.COMPLETED
    assert "avg_order_value" in step3.execution.dataframe.columns


def test_apptest_displays_and_selects_multiple_interpretations() -> None:
    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception

    services = next(
        val
        for val in at.session_state.filtered_state.values()
        if hasattr(val, "schema_service") and hasattr(val, "history_service")
    )
    schema = services.schema_service.extract_schema()
    detection = InterpretationDetector().detect(
        "Show monthly customer performance.",
        schema,
        use_llm=False,
    )
    assert len(detection.interpretations) == 4

    ctx = ConversationContext(
        original_question="Show monthly customer performance.",
        enriched_question="Show monthly customer performance.",
        detected_interpretations=detection,
    )
    resp = PipelineResponse(
        stage=PipelineStage.AWAITING_INTERPRETATION,
        context=ctx,
        clarification_status=ClarificationStatus.NEEDS_CLARIFICATION,
        interpretation_detection=detection,
    )

    at.button(key="nav_btn_AI Query Assistant").click().run()
    if "active_pipeline_response" in at.session_state:
        at.session_state["active_pipeline_response"] = resp
    at.run()

    assert not at.exception
    for interp in detection.interpretations:
        assert at.button(key=f"interp_select_btn_{interp.id}") is not None
    assert at.text_input(key="interp_custom_input") is not None

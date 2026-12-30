"""Tests for the 0-100 AmbiguityDetector, clarification supporting signals, and UI display."""

from __future__ import annotations

import json

from streamlit.testing.v1 import AppTest

from backend.ambiguity_detector import AmbiguityDetector
from backend.clarification_engine import ClarificationEngine
from backend.models import (
    AmbiguityLevel,
    AmbiguityType,
    AmbiguousExpression,
    ClarificationAnswer,
    ClarificationQuestion,
    ClarificationStatus,
    ConversationContext,
    DatabaseSchema,
    FilterCondition,
    NLUAnalysis,
    PipelineResponse,
    PipelineStage,
    SortingRequirement,
    TemporalConstraint,
    classify_ambiguity_score,
)
from backend.pipeline import TextToSQLPipeline
from backend.query_execution_engine import QueryExecutionEngine
from backend.sql_generation_engine import SQLGenerationEngine
from backend.sql_validation_engine import SQLValidationEngine
from backend.visualization_engine import VisualizationEngine
from database.connection_manager import DatabaseConnectionManager
from services.schema_service import SchemaExtractionService
from tests.conftest import build_mock_llm_service


def test_score_classification_boundaries() -> None:
    assert classify_ambiguity_score(0) == AmbiguityLevel.LOW
    assert classify_ambiguity_score(25) == AmbiguityLevel.LOW
    assert classify_ambiguity_score(26) == AmbiguityLevel.MODERATE
    assert classify_ambiguity_score(50) == AmbiguityLevel.MODERATE
    assert classify_ambiguity_score(51) == AmbiguityLevel.HIGH
    assert classify_ambiguity_score(75) == AmbiguityLevel.HIGH
    assert classify_ambiguity_score(76) == AmbiguityLevel.VERY_HIGH
    assert classify_ambiguity_score(100) == AmbiguityLevel.VERY_HIGH
    assert classify_ambiguity_score(-5) == AmbiguityLevel.LOW
    assert classify_ambiguity_score(140) == AmbiguityLevel.VERY_HIGH


def test_scores_span_all_four_ambiguity_levels(
    extracted_schema: DatabaseSchema,
) -> None:
    detector = AmbiguityDetector()

    low_clear = detector.evaluate("Count customers by city", extracted_schema)
    assert 0 <= low_clear.score <= 25
    assert low_clear.level == AmbiguityLevel.LOW
    assert low_clear.recommended_action == "proceed_to_sql"
    assert "Low ambiguity" in low_clear.explanation

    low_explicit_rank = detector.evaluate(
        "List the top 5 products by price", extracted_schema
    )
    assert 0 <= low_explicit_rank.score <= 25
    assert low_explicit_rank.level == AmbiguityLevel.LOW

    moderate_rev = detector.evaluate("What is revenue by city?", extracted_schema)
    assert 26 <= moderate_rev.score <= 50
    assert moderate_rev.level == AmbiguityLevel.MODERATE
    assert moderate_rev.recommended_action == "consider_clarification"

    high_recent = detector.evaluate("Show recent orders", extracted_schema)
    assert 51 <= high_recent.score <= 75
    assert high_recent.level == AmbiguityLevel.HIGH
    assert high_recent.recommended_action == "ask_clarification"

    high_expensive = detector.evaluate("Find expensive products", extracted_schema)
    assert 51 <= high_expensive.score <= 75
    assert high_expensive.level == AmbiguityLevel.HIGH

    very_high_vague = detector.evaluate(
        "How are things going lately?", extracted_schema
    )
    assert 76 <= very_high_vague.score <= 100
    assert very_high_vague.level == AmbiguityLevel.VERY_HIGH
    assert very_high_vague.recommended_action == "ask_clarification"

    very_high_top = detector.evaluate("Show top customers", extracted_schema)
    assert 76 <= very_high_top.score <= 100
    assert very_high_top.level == AmbiguityLevel.VERY_HIGH


def test_all_six_ambiguity_dimensions_detected_with_nlu_and_direct_cues(
    extracted_schema: DatabaseSchema,
) -> None:
    detector = AmbiguityDetector()

    # Combine NLU signals explicitly across dimensions
    nlu = NLUAnalysis(
        user_intent="ranking",
        required_tables=[],
        filters=[
            FilterCondition(
                column="products.price",
                concept="expensive",
                operator=">",
                value=None,
                is_explicit=False,
            )
        ],
        sorting=SortingRequirement(
            sort_by=None, direction="desc", limit=None, is_criteria_specified=False
        ),
        date_time_constraints=[
            TemporalConstraint(
                expression="recently",
                is_relative=True,
                requires_clarification=True,
            )
        ],
        missing_information=["aggregation metric", "status filter"],
        ambiguous_expressions=[
            AmbiguousExpression(
                expression="things",
                ambiguity_reason="Vague entity reference.",
                possible_interpretations=["orders revenue", "product sales"],
                requires_clarification=True,
            )
        ],
    )
    assessment = detector.evaluate(
        "Show top expensive things recently",
        extracted_schema,
        nlu_analysis=nlu,
    )
    dims = {f.dimension for f in assessment.factors}
    assert {
        "missing_filters",
        "unclear_ranking_criteria",
        "ambiguous_date_ranges",
        "missing_aggregation_requirements",
        "unclear_entity_references",
        "multiple_interpretations",
    }.issubset(dims)
    assert assessment.score == 100
    assert assessment.level == AmbiguityLevel.VERY_HIGH


def test_score_decays_as_clarifications_resolve_ambiguities(
    extracted_schema: DatabaseSchema,
) -> None:
    detector = AmbiguityDetector()

    initial = detector.evaluate("Show top customers", extracted_schema)
    assert initial.score >= 76

    after_metric = detector.evaluate(
        "Show top customers",
        extracted_schema,
        clarification_history=[
            ClarificationAnswer(
                question_id="r1_q1",
                question_text="Should customers be ranked by total spending or order count?",
                answer="Total spending",
                ambiguity_type=AmbiguityType.AMBIGUOUS_RANKING,
            )
        ],
    )
    assert after_metric.score < initial.score
    assert "unclear_ranking_criteria" in after_metric.resolved_dimensions

    after_all = detector.evaluate(
        "Show top customers",
        extracted_schema,
        clarification_history=[
            ClarificationAnswer(
                question_id="r1_q1",
                question_text="Should customers be ranked by total spending or order count?",
                answer="Total spending, top 10",
                ambiguity_type=AmbiguityType.AMBIGUOUS_RANKING,
            ),
            ClarificationAnswer(
                question_id="r2_q1",
                question_text="Which order statuses should be included?",
                answer="Completed orders only",
                ambiguity_type=AmbiguityType.AMBIGUOUS_REFERENCE,
            ),
        ],
    )
    assert after_all.score <= 25
    assert after_all.level == AmbiguityLevel.LOW


def test_clarification_engine_uses_score_as_supporting_signal(
    extracted_schema: DatabaseSchema,
) -> None:
    # 1. Even if mock LLM tries to return READY_FOR_SQL on a high-ambiguity question,
    # high ambiguity score supports generating a targeted fallback clarification question.
    ready_payload = json.dumps(
        {
            "status": "READY_FOR_SQL",
            "is_ambiguous": False,
            "confidence": 0.9,
            "summary": "Premature ready response.",
            "questions": [],
        }
    )
    # 2. On a very clear low-ambiguity question, even if mock LLM raises a nitpick,
    # low score supports proceeding directly to SQL generation.
    nitpick_payload = json.dumps(
        {
            "status": "NEEDS_CLARIFICATION",
            "is_ambiguous": True,
            "confidence": 0.85,
            "summary": "Minor formatting preference.",
            "questions": [
                {
                    "id": "q1",
                    "question": "Sort cities alphabetically or by count?",
                    "ambiguity_type": "missing_grouping_condition",
                    "options": ["By count descending", "Alphabetically"],
                }
            ],
        }
    )

    llm_svc, fake_client = build_mock_llm_service([ready_payload, nitpick_payload])
    engine = ClarificationEngine(llm_svc, max_clarification_rounds=5)

    high_res = engine.analyze("Show top 5 customers", extracted_schema, dialect="sqlite")
    assert high_res.ambiguity_assessment is not None
    assert high_res.ambiguity_assessment.score >= 51
    assert high_res.status == ClarificationStatus.NEEDS_CLARIFICATION
    assert high_res.current_question is not None
    sent_prompt = fake_client.chat.completions.calls[0]["messages"][1]["content"]
    assert "Ambiguity Score Assessment" in sent_prompt
    assert "High ambiguity" in sent_prompt

    low_res = engine.analyze("Count customers by city", extracted_schema, dialect="sqlite")
    assert low_res.ambiguity_assessment is not None
    assert low_res.ambiguity_assessment.score <= 25
    assert low_res.status == ClarificationStatus.READY_FOR_SQL
    assert low_res.current_question is None


def test_pipeline_populates_ambiguity_assessment_for_low_and_high_queries(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    responses = [
        # High ambiguity -> fallback question triggers even if mock omits it
        json.dumps(
            {
                "status": "NEEDS_CLARIFICATION",
                "is_ambiguous": True,
                "summary": "Time period needed.",
                "ambiguity_types": ["unclear_date_range"],
                "questions": [
                    {
                        "id": "q1",
                        "question": "What time period should be considered recent?",
                        "ambiguity_type": "unclear_date_range",
                        "options": ["Last 7 days", "Last 30 days"],
                    }
                ],
            }
        ),
        # Low ambiguity -> proceeds straight to SQL generation
        json.dumps(
            {
                "status": "READY_FOR_SQL",
                "is_ambiguous": False,
                "summary": "Clear query.",
                "questions": [],
            }
        ),
        json.dumps(
            {
                "can_answer": True,
                "sql": "SELECT city, COUNT(*) AS customer_count FROM customers GROUP BY city",
                "explanation": "Counts customers per city.",
                "tables_involved": ["customers"],
            }
        ),
    ]
    llm_svc, _ = build_mock_llm_service(responses)
    pipeline = TextToSQLPipeline(
        connection_manager=connection_manager,
        schema_service=schema_service,
        nlu_engine=None,
        clarification_engine=ClarificationEngine(llm_svc),
        sql_generator=SQLGenerationEngine(llm_svc),
        sql_validator=SQLValidationEngine(),
        query_executor=QueryExecutionEngine(connection_manager),
        visualization_engine=VisualizationEngine(),
    )

    high_resp = pipeline.start_query("Show recent orders")
    assert high_resp.stage == PipelineStage.AWAITING_CLARIFICATION
    assert high_resp.ambiguity_assessment is not None
    assert high_resp.ambiguity_assessment.score >= 51
    assert high_resp.ambiguity_assessment.level == AmbiguityLevel.HIGH

    low_resp = pipeline.start_query("Count customers by city")
    assert low_resp.stage == PipelineStage.COMPLETED
    assert low_resp.ambiguity_assessment is not None
    assert low_resp.ambiguity_assessment.score <= 25
    assert low_resp.ambiguity_assessment.level == AmbiguityLevel.LOW


def test_apptest_displays_ambiguity_score_and_explanation() -> None:
    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception

    services = next(
        val
        for val in at.session_state.filtered_state.values()
        if hasattr(val, "schema_service") and hasattr(val, "history_service")
    )
    schema = services.schema_service.extract_schema()
    assessment = AmbiguityDetector().evaluate("Show top 5 customers", schema)
    assert assessment.score >= 51

    ctx = ConversationContext(
        original_question="Show top 5 customers",
        enriched_question="Show top 5 customers",
        ambiguity_assessment=assessment,
    )
    resp = PipelineResponse(
        stage=PipelineStage.AWAITING_CLARIFICATION,
        context=ctx,
        clarification_status=ClarificationStatus.NEEDS_CLARIFICATION,
        ambiguity_assessment=assessment,
        ambiguity_analysis={
            "status": "NEEDS_CLARIFICATION",
            "is_ambiguous": True,
            "confidence": 0.45,
            "summary": "Need ranking metric.",
            "ambiguity_types": ["ambiguous_ranking_criteria"],
            "ambiguity_assessment": assessment,
            "current_question": ClarificationQuestion(
                id="r1_q1",
                question="Should customers be ranked by total spending or order count?",
                ambiguity_type=AmbiguityType.AMBIGUOUS_RANKING,
                options=["Total spending", "Order count"],
            ),
            "questions": [
                ClarificationQuestion(
                    id="r1_q1",
                    question="Should customers be ranked by total spending or order count?",
                    ambiguity_type=AmbiguityType.AMBIGUOUS_RANKING,
                    options=["Total spending", "Order count"],
                )
            ],
        },
    )

    at.button(key="nav_btn_AI Query Assistant").click().run()
    # Store active response into Streamlit session state via public helper
    for key in list(at.session_state.filtered_state.keys()):
        if key == "active_pipeline_response":
            at.session_state[key] = resp
    at.run()

    assert not at.exception
    metric_values = [m.value for m in at.metric]
    assert f"{assessment.score} / 100" in metric_values
    assert any(assessment.explanation in md.value for md in at.markdown)

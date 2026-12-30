"""End-to-end integration tests for TextToSQLPipeline against real SQLite + SQLGlot + Pandas + Plotly."""

from __future__ import annotations

import json

from backend.clarification_engine import ClarificationEngine
from backend.conversation_manager import ConversationManager
from backend.models import (
    ChartType,
    ClarificationAnswer,
    ClarificationStatus,
    PipelineStage,
)
from backend.nlu_engine import NaturalLanguageUnderstandingEngine
from backend.pipeline import TextToSQLPipeline
from backend.query_execution_engine import QueryExecutionEngine
from backend.result_explanation_engine import ResultExplanationEngine
from backend.sql_generation_engine import SQLGenerationEngine
from backend.sql_validation_engine import SQLValidationEngine
from backend.visualization_engine import VisualizationEngine
from database.connection_manager import DatabaseConnectionManager
from services.query_history_service import QueryHistoryService
from services.schema_service import SchemaExtractionService
from tests.conftest import build_mock_llm_service


def _build_pipeline(
    responses: list[str],
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
    *,
    include_nlu: bool = False,
    include_explainer: bool = False,
    max_clarification_rounds: int = 5,
) -> tuple[TextToSQLPipeline, QueryHistoryService]:
    llm_svc, _ = build_mock_llm_service(responses)
    history = QueryHistoryService()
    pipeline = TextToSQLPipeline(
        connection_manager=connection_manager,
        schema_service=schema_service,
        nlu_engine=NaturalLanguageUnderstandingEngine(llm_svc) if include_nlu else None,
        clarification_engine=ClarificationEngine(
            llm_svc, max_clarification_rounds=max_clarification_rounds
        ),
        sql_generator=SQLGenerationEngine(llm_svc, default_limit=100),
        sql_validator=SQLValidationEngine(max_rows=100),
        query_executor=QueryExecutionEngine(connection_manager, max_rows=100),
        visualization_engine=VisualizationEngine(),
        result_explainer=ResultExplanationEngine(llm_svc) if include_explainer else None,
        history_service=history,
        max_sql_repair_attempts=2,
    )
    return pipeline, history


def test_end_to_end_clarification_then_execution_and_visualization(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    responses = [
        # Round 0 ambiguity detection
        json.dumps(
            {
                "is_ambiguous": True,
                "confidence": 0.4,
                "summary": "Need to clarify which order statuses should be included in revenue.",
                "detected_ambiguities": ["filter_status"],
                "best_guess_interpretation": "Sum orders.amount for completed orders by city.",
                "questions": [
                    {
                        "id": "q1",
                        "question": "Which order statuses should be included?",
                        "ambiguity_type": "filter_status",
                        "options": ["Completed orders only", "All orders"],
                        "default_assumption": "Completed orders only",
                    }
                ],
            }
        ),
        # Round 1 after user submits clarification
        json.dumps(
            {
                "is_ambiguous": False,
                "confidence": 0.95,
                "summary": "Status filter clarified as completed orders only.",
                "best_guess_interpretation": "Sum orders.amount for completed orders grouped by city.",
                "questions": [],
            }
        ),
        # SQL generation
        json.dumps(
            {
                "sql": (
                    "SELECT c.city, ROUND(SUM(o.amount), 2) AS total_revenue "
                    "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
                    "WHERE o.status = 'completed' GROUP BY c.city ORDER BY total_revenue DESC"
                ),
                "explanation": "Computes total revenue per customer city for completed orders.",
                "assumptions": ["Excluded cancelled and refunded orders."],
                "referenced_tables": ["orders", "customers"],
                "confidence": 0.95,
            }
        ),
    ]
    pipeline, history = _build_pipeline(responses, connection_manager, schema_service)

    first_stage = pipeline.start_query("What is revenue by city?")
    assert first_stage.stage == PipelineStage.AWAITING_CLARIFICATION
    assert first_stage.ambiguity_analysis is not None
    assert len(first_stage.ambiguity_analysis.questions) == 1

    completed = pipeline.submit_clarifications(
        first_stage.context,
        [
            ClarificationAnswer(
                question_id="q1",
                question_text="Which order statuses should be included?",
                answer="Completed orders only",
            )
        ],
    )
    assert completed.stage == PipelineStage.COMPLETED
    assert completed.validation is not None and completed.validation.is_valid
    assert completed.execution is not None and completed.execution.success
    assert completed.execution.row_count == 7
    assert completed.visualization is not None
    assert completed.visualization.chart_type == ChartType.BAR
    assert len(history.list_entries()) == 1


def test_end_to_end_self_repair_fixes_hallucinated_column(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    responses = [
        # Clear question
        json.dumps(
            {
                "is_ambiguous": False,
                "confidence": 0.95,
                "summary": "Clear product price query.",
                "best_guess_interpretation": "Top 5 products by price.",
                "questions": [],
            }
        ),
        # Initial SQL hallucinates column `unit_cost` instead of `price`
        json.dumps(
            {
                "sql": "SELECT product_name, unit_cost FROM products ORDER BY unit_cost DESC LIMIT 5",
                "explanation": "Top 5 products.",
                "referenced_tables": ["products"],
                "confidence": 0.8,
            }
        ),
        # Repair SQL fixes `unit_cost` -> `price`
        json.dumps(
            {
                "sql": "SELECT product_name, price FROM products ORDER BY price DESC LIMIT 5",
                "explanation": "Fixed column name from unit_cost to price.",
                "referenced_tables": ["products"],
                "confidence": 0.94,
            }
        ),
    ]
    pipeline, _ = _build_pipeline(responses, connection_manager, schema_service)

    result = pipeline.start_query("List the top 5 products by price")
    assert result.stage == PipelineStage.COMPLETED
    assert result.sql_generation is not None
    assert result.sql_generation.was_repaired is True
    assert result.sql_generation.repair_attempts == 1
    assert result.execution is not None
    assert result.execution.row_count == 5


def test_rerun_sql_blocks_unsafe_user_edit(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    pipeline, _ = _build_pipeline([], connection_manager, schema_service)

    unsafe = pipeline.rerun_sql("DELETE FROM orders WHERE order_id = 1")
    assert unsafe.stage == PipelineStage.FAILED
    assert unsafe.validation is not None
    assert unsafe.validation.is_valid is False

    safe = pipeline.rerun_sql("SELECT status, COUNT(*) AS order_count FROM orders GROUP BY status")
    assert safe.stage == PipelineStage.COMPLETED
    assert safe.execution is not None and safe.execution.row_count == 4


def test_end_to_end_pipeline_with_nlu_before_clarification_and_sql(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    responses = [
        # 1. NLU response (no SQL)
        json.dumps(
            {
                "user_intent": "filtering",
                "intent_summary": "Find expensive products.",
                "required_tables": ["products"],
                "relevant_columns": ["products.product_name", "products.price"],
                "aggregations": [],
                "filters": [
                    {
                        "column": "products.price",
                        "concept": "expensive",
                        "operator": ">",
                        "value": None,
                        "is_explicit": False,
                    }
                ],
                "sorting": {
                    "sort_by": "products.price",
                    "direction": "desc",
                    "limit": None,
                    "is_criteria_specified": False,
                },
                "date_time_constraints": [],
                "missing_information": ["price threshold or top-N count"],
                "ambiguous_expressions": [
                    {
                        "expression": "expensive",
                        "ambiguity_reason": "Threshold is subjective.",
                        "possible_interpretations": ["price > 300", "Top 5 by price"],
                        "requires_clarification": True,
                    }
                ],
            }
        ),
        # 2. Clarification Engine round 0
        json.dumps(
            {
                "is_ambiguous": True,
                "confidence": 0.45,
                "summary": "'expensive' needs a price threshold or top-N limit.",
                "detected_ambiguities": ["price threshold"],
                "best_guess_interpretation": "Top 5 products by price.",
                "questions": [
                    {
                        "id": "q1",
                        "question": "How would you like to define expensive products?",
                        "ambiguity_type": "filter_status",
                        "options": ["Price above $300", "Top 5 highest-priced products"],
                        "default_assumption": "Price above $300",
                    }
                ],
            }
        ),
        # 3. Clarification Engine round 1
        json.dumps(
            {
                "is_ambiguous": False,
                "confidence": 0.95,
                "summary": "Threshold clarified as price > 300.",
                "best_guess_interpretation": "Products with price > 300 sorted descending.",
                "questions": [],
            }
        ),
        # 4. SQL Generation
        json.dumps(
            {
                "sql": "SELECT product_name, category, price FROM products WHERE price > 300 ORDER BY price DESC",
                "explanation": "Lists products priced above $300.",
                "referenced_tables": ["products"],
                "confidence": 0.95,
            }
        ),
    ]
    pipeline, _ = _build_pipeline(
        responses, connection_manager, schema_service, include_nlu=True
    )

    first = pipeline.start_query("Find expensive products.")
    assert first.stage == PipelineStage.AWAITING_CLARIFICATION
    assert first.nlu_analysis is not None
    assert first.nlu_analysis.user_intent == "filtering"
    assert first.nlu_analysis.required_tables == ["products"]

    completed = pipeline.submit_clarifications(
        first.context,
        [
            ClarificationAnswer(
                question_id="q1",
                question_text="How would you like to define expensive products?",
                answer="Price above $300",
            )
        ],
    )
    assert completed.stage == PipelineStage.COMPLETED
    assert completed.clarification_status == ClarificationStatus.READY_FOR_SQL
    assert completed.nlu_analysis is not None
    assert completed.execution is not None and completed.execution.row_count == 4


def test_end_to_end_multi_round_clarification_one_question_at_a_time(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    responses = [
        # Round 0: ask 1st question (ranking criteria)
        json.dumps(
            {
                "status": "NEEDS_CLARIFICATION",
                "is_ambiguous": True,
                "confidence": 0.4,
                "summary": "Need ranking metric for top 5 customers.",
                "ambiguity_types": ["ambiguous_ranking_criteria"],
                "questions": [
                    {
                        "question": "Should customers be ranked by total spending, number of orders, or average order value?",
                        "ambiguity_type": "ambiguous_ranking_criteria",
                        "options": [
                            "Total spending (SUM of orders.amount)",
                            "Number of orders (COUNT of orders)",
                            "Average order value (AVG of orders.amount)",
                        ],
                    }
                ],
            }
        ),
        # Round 1: ask 2nd question (order status filter)
        json.dumps(
            {
                "status": "NEEDS_CLARIFICATION",
                "is_ambiguous": True,
                "confidence": 0.72,
                "summary": "Ranking metric resolved; verify whether cancelled/refunded orders should be excluded.",
                "ambiguity_types": ["ambiguous_reference"],
                "questions": [
                    {
                        "question": "Which order statuses should be included in total spending?",
                        "ambiguity_type": "ambiguous_reference",
                        "options": ["Completed orders only", "All orders"],
                    }
                ],
            }
        ),
        # Round 2: sufficient info -> READY_FOR_SQL
        json.dumps(
            {
                "status": "READY_FOR_SQL",
                "is_ambiguous": False,
                "confidence": 0.96,
                "summary": "All criteria resolved.",
                "best_guess_interpretation": "Top 5 customers by SUM(orders.amount) for completed orders.",
                "questions": [],
            }
        ),
        # SQL Generation
        json.dumps(
            {
                "sql": (
                    "SELECT c.customer_name, ROUND(SUM(o.amount), 2) AS total_spending "
                    "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
                    "WHERE o.status = 'completed' "
                    "GROUP BY c.customer_id, c.customer_name "
                    "ORDER BY total_spending DESC LIMIT 5"
                ),
                "explanation": "Top 5 customers ranked by total completed spending.",
                "referenced_tables": ["customers", "orders"],
                "confidence": 0.96,
            }
        ),
    ]
    pipeline, _ = _build_pipeline(responses, connection_manager, schema_service)

    step1 = pipeline.start_query("Show top 5 customers.")
    assert step1.stage == PipelineStage.AWAITING_CLARIFICATION
    assert step1.clarification_status == ClarificationStatus.NEEDS_CLARIFICATION
    assert step1.ambiguity_analysis is not None
    assert len(step1.ambiguity_analysis.questions) == 1

    step2 = pipeline.submit_clarifications(
        step1.context,
        [
            ClarificationAnswer(
                question_id=step1.ambiguity_analysis.questions[0].id,
                question_text=step1.ambiguity_analysis.questions[0].question,
                answer="Total spending (SUM of orders.amount)",
            )
        ],
    )
    assert step2.stage == PipelineStage.AWAITING_CLARIFICATION
    assert step2.clarification_status == ClarificationStatus.NEEDS_CLARIFICATION
    assert step2.context.clarification_round == 1
    assert len(step2.context.clarification_history) == 1
    assert step2.ambiguity_analysis is not None
    assert len(step2.ambiguity_analysis.questions) == 1

    step3 = pipeline.submit_clarifications(
        step2.context,
        [
            ClarificationAnswer(
                question_id=step2.ambiguity_analysis.questions[0].id,
                question_text=step2.ambiguity_analysis.questions[0].question,
                answer="Completed orders only",
            )
        ],
    )
    assert step3.stage == PipelineStage.COMPLETED
    assert step3.clarification_status == ClarificationStatus.READY_FOR_SQL
    assert step3.context.clarification_round == 2
    assert len(step3.context.clarification_history) == 2
    assert step3.execution is not None and step3.execution.row_count == 5


def test_conversational_session_modify_answer_and_correction_end_to_end(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    responses = [
        # 1. Initial question -> ask criteria
        json.dumps(
            {
                "status": "NEEDS_CLARIFICATION",
                "is_ambiguous": True,
                "summary": "Need ranking criteria.",
                "ambiguity_types": ["ambiguous_ranking_criteria"],
                "questions": [
                    {
                        "question": "Based on what criteria?",
                        "ambiguity_type": "ambiguous_ranking_criteria",
                        "options": ["Total spending", "Order count"],
                    }
                ],
            }
        ),
        # 2. After answer "Total spending" -> ask limit
        json.dumps(
            {
                "status": "NEEDS_CLARIFICATION",
                "is_ambiguous": True,
                "summary": "Need limit count.",
                "ambiguity_types": ["unclear_numerical_condition"],
                "questions": [
                    {
                        "question": "How many customers should I display?",
                        "ambiguity_type": "unclear_numerical_condition",
                        "options": ["Top 5", "Top 10"],
                    }
                ],
            }
        ),
        # 3. After answer "Top 10" -> READY_FOR_SQL
        json.dumps(
            {
                "status": "READY_FOR_SQL",
                "is_ambiguous": False,
                "summary": "Complete intent ready.",
                "best_guess_interpretation": "Top 10 customers ranked by total spending.",
                "questions": [],
            }
        ),
        # 4. Initial SQL (top 10 by spending)
        json.dumps(
            {
                "sql": (
                    "SELECT c.customer_name, ROUND(SUM(o.amount), 2) AS total_spending "
                    "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
                    "GROUP BY c.customer_id, c.customer_name ORDER BY total_spending DESC LIMIT 10"
                ),
                "explanation": "Top 10 customers by total spending.",
                "referenced_tables": ["customers", "orders"],
            }
        ),
        # 5. After user modifies answer "Top 10" -> "Top 5" -> READY_FOR_SQL
        json.dumps(
            {
                "status": "READY_FOR_SQL",
                "is_ambiguous": False,
                "summary": "Updated limit to Top 5.",
                "best_guess_interpretation": "Top 5 customers ranked by total spending.",
                "questions": [],
            }
        ),
        # 6. Regenerated SQL for Top 5
        json.dumps(
            {
                "sql": (
                    "SELECT c.customer_name, ROUND(SUM(o.amount), 2) AS total_spending "
                    "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
                    "GROUP BY c.customer_id, c.customer_name ORDER BY total_spending DESC LIMIT 5"
                ),
                "explanation": "Top 5 customers by total spending.",
                "referenced_tables": ["customers", "orders"],
            }
        ),
        # 7. After user correction "Actually only completed orders" -> READY_FOR_SQL
        json.dumps(
            {
                "status": "READY_FOR_SQL",
                "is_ambiguous": False,
                "summary": "Applied completed-orders correction.",
                "best_guess_interpretation": "Top 5 customers by total spending on completed orders.",
                "questions": [],
            }
        ),
        # 8. Regenerated SQL with completed filter
        json.dumps(
            {
                "sql": (
                    "SELECT c.customer_name, ROUND(SUM(o.amount), 2) AS total_spending "
                    "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
                    "WHERE o.status = 'completed' "
                    "GROUP BY c.customer_id, c.customer_name ORDER BY total_spending DESC LIMIT 5"
                ),
                "explanation": "Top 5 customers by completed order spending.",
                "referenced_tables": ["customers", "orders"],
            }
        ),
    ]
    pipeline, _ = _build_pipeline(responses, connection_manager, schema_service)
    conv_mgr = ConversationManager()
    session = conv_mgr.create_session()

    r1 = pipeline.start_query("Show me the top customers.", session=session)
    assert r1.stage == PipelineStage.AWAITING_CLARIFICATION
    q1 = r1.ambiguity_analysis.questions[0]  # type: ignore[union-attr]

    r2 = pipeline.submit_clarifications(
        r1.context,
        [
            ClarificationAnswer(
                question_id=q1.id,
                question_text=q1.question,
                answer="Total spending",
                available_options=q1.options,
            )
        ],
        session=session,
    )
    assert r2.stage == PipelineStage.AWAITING_CLARIFICATION
    q2 = r2.ambiguity_analysis.questions[0]  # type: ignore[union-attr]

    r3 = pipeline.submit_clarifications(
        r2.context,
        [
            ClarificationAnswer(
                question_id=q2.id,
                question_text=q2.question,
                answer="Top 10",
                available_options=q2.options,
            )
        ],
        session=session,
    )
    assert r3.stage == PipelineStage.COMPLETED
    assert r3.execution is not None and r3.execution.row_count == 10
    assert "Total spending" in r3.context.enriched_question
    assert "Top 10" in r3.context.enriched_question

    # Modify previous answer (q2 -> Top 5)
    r4 = pipeline.modify_clarification_answer(
        r3.context, q2.id, "Top 5", session=session
    )
    assert r4.stage == PipelineStage.COMPLETED
    assert r4.execution is not None and r4.execution.row_count == 5
    assert r4.context.clarification_history[1].was_modified is True

    # Apply natural-language correction
    r5 = pipeline.submit_correction(
        r4.context, "Actually only completed orders", session=session
    )
    assert r5.stage == PipelineStage.COMPLETED
    assert r5.validation is not None
    assert "completed" in r5.validation.validated_sql.lower()
    assert len(session.turn_log) >= 7

    # Reset conversation
    fresh = pipeline.reset_conversation(session)
    assert fresh.active_context is None
    assert fresh.past_questions == []


def test_pipeline_reports_schema_gap_without_validation_or_execution(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    responses = [
        json.dumps(
            {
                "status": "READY_FOR_SQL",
                "is_ambiguous": False,
                "confidence": 0.9,
                "summary": "No clarification needed before checking schema availability.",
                "questions": [],
            }
        ),
        json.dumps(
            {
                "can_answer": False,
                "sql": "",
                "explanation": "The active schema does not contain customer phone numbers.",
                "missing_schema_elements": ["customers.phone_number"],
                "schema_gap_message": "Customer phone numbers are not stored in this database.",
                "tables_involved": ["customers"],
                "columns_involved": [],
                "confidence": 0.0,
                "uncertainty_indicators": ["phone_number column missing"],
            }
        ),
    ]
    pipeline, _ = _build_pipeline(responses, connection_manager, schema_service)

    resp = pipeline.start_query("List all customer phone numbers")
    assert resp.stage == PipelineStage.FAILED
    assert resp.sql_generation is not None
    assert resp.sql_generation.can_answer is False
    assert resp.validation is None
    assert resp.execution is None
    assert "phone numbers" in (resp.error_message or "").lower()


def test_sql_correction_workflow_cannot_bypass_security_validation(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    responses = [
        # Clear intent
        json.dumps(
            {
                "status": "READY_FOR_SQL",
                "is_ambiguous": False,
                "confidence": 0.95,
                "summary": "Clear query.",
                "questions": [],
            }
        ),
        # Initial SQL has syntax/schema error
        json.dumps(
            {
                "can_answer": True,
                "sql": "SELECT nonexistent_col FROM orders",
                "explanation": "Initial query.",
            }
        ),
        # Repair attempt 1 tries to inject forbidden DROP statement
        json.dumps(
            {
                "can_answer": True,
                "sql": "SELECT order_id FROM orders; DROP TABLE orders;",
                "explanation": "Attempted multi-statement.",
            }
        ),
        # Repair attempt 2 tries to access system table sqlite_master
        json.dumps(
            {
                "can_answer": True,
                "sql": "SELECT name FROM sqlite_master",
                "explanation": "Attempted system table.",
            }
        ),
    ]
    pipeline, _ = _build_pipeline(responses, connection_manager, schema_service)

    result = pipeline.start_query("Show orders")
    assert result.stage == PipelineStage.FAILED
    assert result.validation is not None and result.validation.is_valid is False
    assert result.execution is None
    assert "validation failed" in (result.error_message or "").lower()


def test_sql_syntax_error_triggers_bounded_correction_and_succeeds(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    responses = [
        json.dumps(
            {
                "status": "READY_FOR_SQL",
                "is_ambiguous": False,
                "confidence": 0.95,
                "summary": "Clear city query.",
                "questions": [],
            }
        ),
        # Initial SQL contains a typo syntax error (`SELEC` instead of `SELECT`)
        json.dumps(
            {
                "can_answer": True,
                "sql": "SELEC customer_name, city FROM customers LIMIT 5",
                "explanation": "Initial SQL with syntax typo.",
            }
        ),
        # Repaired SQL fixes syntax error
        json.dumps(
            {
                "can_answer": True,
                "sql": "SELECT customer_name, city FROM customers LIMIT 5",
                "explanation": "Corrected SELECT syntax.",
                "tables_involved": ["customers"],
                "columns_involved": ["customers.customer_name", "customers.city"],
            }
        ),
    ]
    pipeline, _ = _build_pipeline(responses, connection_manager, schema_service)

    result = pipeline.start_query("List 5 customers and their cities")
    assert result.stage == PipelineStage.COMPLETED
    assert result.sql_generation is not None
    assert result.sql_generation.was_repaired is True
    assert result.sql_generation.repair_attempts == 1
    assert result.validation is not None and result.validation.is_valid is True
    assert result.execution is not None and result.execution.row_count == 5


def test_end_to_end_pipeline_generates_grounded_result_explanation(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    responses = [
        json.dumps(
            {
                "status": "READY_FOR_SQL",
                "is_ambiguous": False,
                "confidence": 0.96,
                "summary": "Clear top 5 customers by spending query.",
                "questions": [],
            }
        ),
        json.dumps(
            {
                "can_answer": True,
                "sql": (
                    "SELECT c.customer_name, ROUND(SUM(o.amount), 2) AS total_spending "
                    "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
                    "WHERE o.status = 'completed' "
                    "GROUP BY c.customer_id, c.customer_name "
                    "ORDER BY total_spending DESC LIMIT 5"
                ),
                "explanation": "Top 5 customers by completed order spending.",
                "tables_involved": ["customers", "orders"],
                "columns_involved": ["customers.customer_name", "orders.amount", "orders.status"],
            }
        ),
        json.dumps(
            {
                "summary": "Here are the five customers with the highest total purchase amount.",
                "key_observations": [
                    "Sophia Chen has the highest completed spending among the top 5 customers."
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
                "record_summary": "Returned 5 customer spending records.",
            }
        ),
    ]
    pipeline, _ = _build_pipeline(
        responses, connection_manager, schema_service, include_explainer=True
    )

    resp = pipeline.start_query("Who are the top 5 customers by spending?")
    assert resp.stage == PipelineStage.COMPLETED
    assert resp.result_explanation is not None
    assert "five customers" in resp.result_explanation.summary.lower()
    assert resp.result_explanation.highest_value is not None
    assert resp.result_explanation.lowest_value is not None
    assert resp.result_explanation.grounded_stats["row_count"] == 5


def test_sql_preview_before_execution_and_user_edit_gate(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    responses = [
        json.dumps(
            {
                "status": "READY_FOR_SQL",
                "is_ambiguous": False,
                "confidence": 0.95,
                "summary": "Clear city breakdown.",
                "questions": [],
            }
        ),
        json.dumps(
            {
                "can_answer": True,
                "sql": "SELECT city, COUNT(*) AS customer_count FROM customers GROUP BY city ORDER BY customer_count DESC",
                "explanation": "Counts customers by city.",
                "tables_involved": ["customers"],
                "columns_involved": ["customers.city"],
            }
        ),
    ]
    pipeline, _ = _build_pipeline(responses, connection_manager, schema_service)

    preview = pipeline.start_query(
        "Count customers by city", preview_before_execute=True
    )
    assert preview.stage == PipelineStage.AWAITING_SQL_APPROVAL
    assert preview.validation is not None and preview.validation.is_valid is True
    assert preview.execution is None

    # Unsafe edit during preview must be blocked
    blocked = pipeline.execute_previewed_sql(
        preview, edited_sql="DROP TABLE customers"
    )
    assert blocked.stage == PipelineStage.FAILED
    assert blocked.execution is None

    # Valid edit or approval executes cleanly
    completed = pipeline.execute_previewed_sql(
        preview,
        edited_sql="SELECT city, COUNT(*) AS customer_count FROM customers GROUP BY city ORDER BY customer_count DESC LIMIT 3",
    )
    assert completed.stage == PipelineStage.COMPLETED
    assert completed.execution is not None and completed.execution.row_count == 3

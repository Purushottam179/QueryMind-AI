"""Tests for AI-assisted SQLOptimizationEngine, validation gating, and side-by-side UI."""

from __future__ import annotations

import json

from streamlit.testing.v1 import AppTest

from backend.clarification_engine import ClarificationEngine
from backend.models import (
    ClarificationStatus,
    ConversationContext,
    DatabaseSchema,
    OptimizationCategory,
    PipelineResponse,
    PipelineStage,
    SQLGenerationResult,
)
from backend.pipeline import TextToSQLPipeline
from backend.query_execution_engine import QueryExecutionEngine
from backend.sql_generation_engine import SQLGenerationEngine
from backend.sql_optimization_engine import SQLOptimizationEngine
from backend.sql_validation_engine import SQLValidationEngine
from backend.visualization_engine import VisualizationEngine
from database.connection_manager import DatabaseConnectionManager
from services.schema_service import SchemaExtractionService
from tests.conftest import build_mock_llm_service


def test_identifies_and_prunes_unnecessary_joins(
    extracted_schema: DatabaseSchema,
) -> None:
    validator = SQLValidationEngine(max_rows=500)
    optimizer = SQLOptimizationEngine(llm_service=None, sql_validator=validator)

    sql = """
    SELECT o.order_id, SUM(o.amount) AS total_amount
    FROM orders o
    LEFT JOIN customers c ON o.customer_id = c.customer_id
    WHERE o.status = 'completed'
    GROUP BY o.order_id
    """
    result = optimizer.optimize(sql, extracted_schema, dialect="sqlite", use_llm=False)

    assert result.executed_automatically is False
    assert result.is_optimized_valid is True
    assert result.optimized_validation is not None
    assert result.optimized_validation.is_valid is True
    assert result.has_improvements is True
    assert any(
        f.category == OptimizationCategory.UNNECESSARY_JOIN for f in result.findings
    )
    assert "customers" not in result.optimized_sql.lower()


def test_identifies_redundant_conditions_inefficient_structures_expensive_ops_and_indexes(
    extracted_schema: DatabaseSchema,
) -> None:
    validator = SQLValidationEngine(max_rows=500)
    optimizer = SQLOptimizationEngine(llm_service=None, sql_validator=validator)

    sql = """
    SELECT DISTINCT o.order_id, o.customer_id, SUM(o.amount) AS total_amount
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE 1 = 1
      AND o.status = 'completed'
      AND o.status = 'completed'
      AND strftime('%Y', o.order_date) = '2026'
      AND o.customer_id IN (
          SELECT c.customer_id FROM customers c WHERE c.city LIKE '%ton%'
      )
    GROUP BY o.order_id, o.customer_id
    """
    result = optimizer.optimize(sql, extracted_schema, dialect="sqlite", use_llm=False)

    categories = {f.category for f in result.findings}
    assert OptimizationCategory.REDUNDANT_CONDITION in categories
    assert OptimizationCategory.INEFFICIENT_STRUCTURE in categories
    assert OptimizationCategory.EXPENSIVE_OPERATION in categories
    assert len(result.index_recommendations) >= 1
    assert any("CREATE INDEX" in idx.create_statement for idx in result.index_recommendations)
    assert len(result.alternative_structures) >= 1
    assert "1 = 1" not in result.optimized_sql
    assert "SELECT DISTINCT" not in result.optimized_sql.upper()
    assert result.is_optimized_valid is True


def test_blocks_unsafe_llm_optimized_sql_and_never_executes_without_validation(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    schema = schema_service.extract_schema()
    unsafe_opt_payload = json.dumps(
        {
            "has_improvements": True,
            "optimized_sql": "DROP TABLE orders",
            "summary": "Unsafe statement returned by mock LLM.",
            "findings": [
                {
                    "category": "inefficient_structure",
                    "severity": "high",
                    "title": "Unsafe rewrite",
                    "explanation": "Should be caught by SQLValidationEngine.",
                }
            ],
            "index_recommendations": [],
            "alternative_structures": [],
        }
    )
    llm_svc, _ = build_mock_llm_service([unsafe_opt_payload])
    validator = SQLValidationEngine(max_rows=100)
    optimizer = SQLOptimizationEngine(llm_svc, sql_validator=validator)

    opt_result = optimizer.optimize(
        "SELECT order_id, amount FROM orders LIMIT 10",
        schema,
        dialect="sqlite",
    )
    assert opt_result.is_optimized_valid is False
    assert opt_result.executed_automatically is False
    assert opt_result.optimized_validation is not None
    assert opt_result.optimized_validation.is_valid is False
    assert len(opt_result.validation_errors) >= 1

    pipeline = TextToSQLPipeline(
        connection_manager=connection_manager,
        schema_service=schema_service,
        clarification_engine=ClarificationEngine(llm_svc),
        sql_generator=SQLGenerationEngine(llm_svc),
        sql_validator=validator,
        sql_optimizer=optimizer,
        query_executor=QueryExecutionEngine(connection_manager),
        visualization_engine=VisualizationEngine(),
    )
    resp = PipelineResponse(
        stage=PipelineStage.AWAITING_SQL_APPROVAL,
        context=ConversationContext(original_question="Show orders"),
        sql_optimization=opt_result,
    )
    exec_attempt = pipeline.execute_optimized_sql(resp)
    assert exec_attempt.stage == PipelineStage.FAILED
    assert exec_attempt.execution is None
    assert "validation" in (exec_attempt.error_message or "").lower()


def test_pipeline_generates_optimization_without_auto_executing_and_executes_on_confirm(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    responses = [
        # Clarification READY_FOR_SQL
        json.dumps(
            {
                "status": "READY_FOR_SQL",
                "is_ambiguous": False,
                "summary": "Clear order query.",
                "questions": [],
            }
        ),
        # SQL Generation (contains an unnecessary LEFT JOIN to customers + duplicate filter)
        json.dumps(
            {
                "can_answer": True,
                "sql": (
                    "SELECT o.order_id, o.amount FROM orders o "
                    "LEFT JOIN customers c ON o.customer_id = c.customer_id "
                    "WHERE o.status = 'completed' AND o.status = 'completed' "
                    "LIMIT 5"
                ),
                "explanation": "Lists completed orders.",
                "tables_involved": ["orders", "customers"],
                "columns_involved": ["orders.order_id", "orders.amount"],
            }
        ),
        # AI Optimization suggestion
        json.dumps(
            {
                "has_improvements": True,
                "optimized_sql": (
                    "SELECT o.order_id, o.amount FROM orders o "
                    "WHERE o.status = 'completed' LIMIT 5"
                ),
                "summary": "Removed unused LEFT JOIN on customers and deduplicated status filter.",
                "findings": [
                    {
                        "category": "unnecessary_join",
                        "severity": "high",
                        "title": "Unused LEFT JOIN on customers",
                        "explanation": "Customers columns are unused.",
                        "expected_impact": "Avoids join scan.",
                    },
                    {
                        "category": "alternative_structure",
                        "severity": "info",
                        "title": "Direct single-table scan",
                        "explanation": "Querying orders directly suffices without joining customers.",
                        "expected_impact": "Simpler execution plan.",
                    },
                ],
                "index_recommendations": [
                    {
                        "table_name": "orders",
                        "columns": ["status"],
                        "index_name": "idx_orders_status",
                        "create_statement": "CREATE INDEX IF NOT EXISTS idx_orders_status ON orders (status);",
                        "rationale": "Speeds up completed status filter.",
                    }
                ],
                "alternative_structures": [
                    "Query `orders` directly when customer profile attributes are not selected."
                ],
            }
        ),
    ]
    llm_svc, _ = build_mock_llm_service(responses)
    validator = SQLValidationEngine(max_rows=100)
    optimizer = SQLOptimizationEngine(llm_svc, sql_validator=validator)
    pipeline = TextToSQLPipeline(
        connection_manager=connection_manager,
        schema_service=schema_service,
        clarification_engine=ClarificationEngine(llm_svc),
        sql_generator=SQLGenerationEngine(llm_svc),
        sql_validator=validator,
        sql_optimizer=optimizer,
        query_executor=QueryExecutionEngine(connection_manager),
        visualization_engine=VisualizationEngine(),
    )

    preview = pipeline.start_query(
        "List 5 completed orders", preview_before_execute=True
    )
    assert preview.stage == PipelineStage.AWAITING_SQL_APPROVAL
    assert preview.execution is None
    assert preview.sql_optimization is not None
    assert preview.sql_optimization.executed_automatically is False
    assert preview.sql_optimization.is_optimized_valid is True
    assert preview.sql_optimization.has_improvements is True
    assert "customers" not in preview.sql_optimization.optimized_sql.lower()

    # Now explicitly validate & execute the optimized SQL
    completed = pipeline.execute_optimized_sql(preview)
    assert completed.stage == PipelineStage.COMPLETED
    assert completed.execution is not None and completed.execution.success is True
    assert completed.execution.row_count == 5


def test_apptest_displays_side_by_side_optimization_and_blocks_unsafe_edit() -> None:
    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception

    services = next(
        val
        for val in at.session_state.filtered_state.values()
        if hasattr(val, "schema_service") and hasattr(val, "sql_validator")
    )
    schema = services.schema_service.extract_schema()
    orig_sql = (
        "SELECT o.order_id, o.amount FROM orders o "
        "LEFT JOIN customers c ON o.customer_id = c.customer_id "
        "WHERE o.status = 'completed' AND o.status = 'completed' LIMIT 5"
    )
    orig_val = services.sql_validator.validate(orig_sql, schema, dialect="sqlite")
    opt_res = SQLOptimizationEngine(
        llm_service=None, sql_validator=services.sql_validator
    ).optimize(orig_sql, schema, dialect="sqlite", use_llm=False)

    assert opt_res.is_optimized_valid is True
    assert opt_res.has_improvements is True

    resp = PipelineResponse(
        stage=PipelineStage.AWAITING_SQL_APPROVAL,
        context=ConversationContext(
            original_question="Show 5 completed orders",
            enriched_question="Show 5 completed orders",
            clarification_status=ClarificationStatus.READY_FOR_SQL,
        ),
        clarification_status=ClarificationStatus.READY_FOR_SQL,
        sql_generation=SQLGenerationResult(
            sql=orig_val.validated_sql,
            explanation="Lists completed orders.",
            referenced_tables=["orders", "customers"],
        ),
        validation=orig_val,
        sql_optimization=opt_res,
    )

    at.button(key="nav_btn_AI Query Assistant").click().run()
    if "active_pipeline_response" in at.session_state:
        at.session_state["active_pipeline_response"] = resp
    at.run()

    assert not at.exception
    assert any("Original Generated SQL" in md.value for md in at.markdown)
    assert any("Optimized SQL (Validated Before Execution)" in md.value for md in at.markdown)

    editor_key = f"preview_opt_editor_{abs(hash(opt_res.optimized_sql))}"
    assert at.text_area(key=editor_key).value == opt_res.optimized_sql

    # Tampering optimized SQL with unsafe DDL must be blocked by SQLValidationEngine
    at.text_area(key=editor_key).set_value("DROP TABLE orders").run()
    at.button(key="preview_opt_exec_btn").click().run()
    assert not at.exception
    assert any("blocked" in err.value.lower() for err in at.error)

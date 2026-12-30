"""Comprehensive 14-scenario verification suite and >=50-question benchmark evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import Column, Float, Integer, MetaData, Table, Text, create_engine

from backend.ambiguity_detector import AmbiguityDetector
from backend.clarification_engine import ClarificationEngine
from backend.conversation_manager import ConversationManager
from backend.interpretation_detector import InterpretationDetector
from backend.models import (
    AmbiguityLevel,
    ClarificationAnswer,
    ConversationSession,
    ExecutionStatus,
    PipelineStage,
)
from backend.nlu_engine import NaturalLanguageUnderstandingEngine
from backend.pipeline import TextToSQLPipeline
from backend.query_execution_engine import QueryExecutionEngine
from backend.result_explanation_engine import ResultExplanationEngine
from backend.sql_generation_engine import SQLGenerationEngine
from backend.sql_optimization_engine import SQLOptimizationEngine
from backend.sql_validation_engine import SQLValidationEngine
from backend.visualization_engine import VisualizationEngine
from database.connection_manager import DatabaseConnectionManager
from services.query_history_service import QueryHistoryService
from services.schema_service import SchemaExtractionService
from tests.benchmark_dataset import BENCHMARK_DATASET
from tests.conftest import build_mock_llm_service
from tests.evaluator import QueryMindBenchmarkEvaluator
from utils.exceptions import DatabaseConnectionError, SQLValidationError


def _make_full_pipeline(
    responses: list[str],
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
    *,
    include_nlu: bool = False,
    include_interpretations: bool = False,
    include_optimizer: bool = False,
    max_rows: int = 1000,
    timeout_seconds: float = 15.0,
    approved_tables: list[str] | None = None,
) -> TextToSQLPipeline:
    llm_svc, _ = build_mock_llm_service(responses)
    validator = SQLValidationEngine(max_rows=max_rows, approved_tables=approved_tables)
    return TextToSQLPipeline(
        connection_manager=connection_manager,
        schema_service=schema_service,
        nlu_engine=NaturalLanguageUnderstandingEngine(llm_svc) if include_nlu else None,
        interpretation_detector=(
            InterpretationDetector(llm_service=None) if include_interpretations else None
        ),
        conversation_manager=ConversationManager(),
        clarification_engine=ClarificationEngine(
            llm_svc, ambiguity_detector=AmbiguityDetector()
        ),
        sql_generator=SQLGenerationEngine(llm_svc, default_limit=max_rows),
        sql_validator=validator,
        sql_optimizer=(
            SQLOptimizationEngine(llm_svc, sql_validator=validator)
            if include_optimizer
            else None
        ),
        query_executor=QueryExecutionEngine(
            connection_manager, max_rows=max_rows, timeout_seconds=timeout_seconds
        ),
        visualization_engine=VisualizationEngine(),
        result_explainer=ResultExplanationEngine(llm_svc),
        history_service=QueryHistoryService(),
        max_sql_repair_attempts=2,
    )


def test_01_simple_sql_generation(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    pipeline = _make_full_pipeline(
        [
            json.dumps({"status": "READY_FOR_SQL", "is_ambiguous": False, "questions": []}),
            json.dumps(
                {
                    "can_answer": True,
                    "sql": "SELECT city, COUNT(*) AS customer_count FROM customers GROUP BY city ORDER BY customer_count DESC",
                    "explanation": "Count customers per city.",
                    "tables_involved": ["customers"],
                }
            ),
            json.dumps({"summary": "Customer count across cities."}),
        ],
        connection_manager,
        schema_service,
    )
    resp = pipeline.start_query("Count customers by city")
    assert resp.stage == PipelineStage.COMPLETED
    assert resp.ambiguity_assessment is not None
    assert resp.ambiguity_assessment.level == AmbiguityLevel.LOW
    assert resp.execution is not None and resp.execution.success
    assert resp.execution.dataframe["customer_count"].sum() == 12


def test_02_complex_sql_generation(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    complex_sql = """
    WITH customer_spend AS (
        SELECT c.customer_id, c.customer_name, c.city,
               ROUND(SUM(oi.quantity * oi.unit_price), 2) AS total_spent,
               COUNT(DISTINCT o.order_id) AS order_count
        FROM customers c
        JOIN orders o ON c.customer_id = o.customer_id
        JOIN order_items oi ON o.order_id = oi.order_id
        JOIN products p ON oi.product_id = p.product_id
        WHERE o.status = 'completed'
        GROUP BY c.customer_id, c.customer_name, c.city
        HAVING SUM(oi.quantity * oi.unit_price) > 2000
    )
    SELECT customer_name, city, total_spent, order_count
    FROM customer_spend
    ORDER BY total_spent DESC
    """
    pipeline = _make_full_pipeline(
        [
            json.dumps({"status": "READY_FOR_SQL", "is_ambiguous": False, "questions": []}),
            json.dumps(
                {
                    "can_answer": True,
                    "sql": complex_sql,
                    "explanation": "Multi-table CTE calculating completed spending above $2000.",
                    "tables_involved": ["customers", "orders", "order_items", "products"],
                }
            ),
            json.dumps({"summary": "High-spending customers across completed orders."}),
        ],
        connection_manager,
        schema_service,
    )
    resp = pipeline.start_query(
        "Show customers with total completed spending above $2000 ordered by spending"
    )
    assert resp.stage == PipelineStage.COMPLETED
    assert resp.execution is not None and resp.execution.success
    assert resp.execution.row_count >= 1
    assert set(resp.validation.referenced_tables) == {
        "customers",
        "orders",
        "order_items",
        "products",
    }


def test_03_ambiguous_question_detection(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    schema = schema_service.extract_schema()
    detector = AmbiguityDetector()

    low = detector.evaluate("Count customers by city", schema)
    moderate = detector.evaluate("What is revenue by city?", schema)
    high = detector.evaluate("Show recent orders", schema)
    very_high = detector.evaluate("Show top customers", schema)

    assert low.level == AmbiguityLevel.LOW
    assert moderate.level == AmbiguityLevel.MODERATE
    assert high.level == AmbiguityLevel.HIGH
    assert very_high.level == AmbiguityLevel.VERY_HIGH

    # High ambiguity question triggers clarification even via pipeline
    pipeline = _make_full_pipeline(
        [
            json.dumps(
                {
                    "status": "NEEDS_CLARIFICATION",
                    "is_ambiguous": True,
                    "questions": [
                        {
                            "question": "What time period should be considered recent?",
                            "ambiguity_type": "unclear_date_range",
                            "options": ["Last 7 days", "Last 30 days", "Orders in 2026"],
                        }
                    ],
                }
            )
        ],
        connection_manager,
        schema_service,
    )
    resp = pipeline.start_query("Show recent orders")
    assert resp.stage == PipelineStage.AWAITING_CLARIFICATION
    assert resp.ambiguity_assessment is not None
    assert resp.ambiguity_assessment.score >= 51


def test_04_multiple_clarification_rounds(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    pipeline = _make_full_pipeline(
        [
            json.dumps(
                {
                    "status": "NEEDS_CLARIFICATION",
                    "is_ambiguous": True,
                    "questions": [
                        {
                            "question": "Based on what criteria?",
                            "ambiguity_type": "ambiguous_ranking_criteria",
                            "options": ["Total spending", "Order count"],
                        }
                    ],
                }
            ),
            json.dumps(
                {
                    "status": "NEEDS_CLARIFICATION",
                    "is_ambiguous": True,
                    "questions": [
                        {
                            "question": "How many top customers should I display?",
                            "ambiguity_type": "unclear_numerical_condition",
                            "options": ["Top 3", "Top 5"],
                        }
                    ],
                }
            ),
            json.dumps({"status": "READY_FOR_SQL", "is_ambiguous": False, "questions": []}),
            json.dumps(
                {
                    "can_answer": True,
                    "sql": (
                        "SELECT c.customer_name, ROUND(SUM(o.amount), 2) AS total_spending "
                        "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
                        "GROUP BY c.customer_id, c.customer_name ORDER BY total_spending DESC LIMIT 5"
                    ),
                    "explanation": "Top 5 customers by spending.",
                }
            ),
            json.dumps({"summary": "Returned top 5 customers by spending."}),
        ],
        connection_manager,
        schema_service,
    )
    r1 = pipeline.start_query("Show top customers")
    assert r1.stage == PipelineStage.AWAITING_CLARIFICATION

    r2 = pipeline.submit_clarifications(
        r1.context,
        [ClarificationAnswer(question_id="r1_q1", question_text="Based on what criteria?", answer="Total spending")],
    )
    assert r2.stage == PipelineStage.AWAITING_CLARIFICATION
    assert r2.context.clarification_round == 1

    r3 = pipeline.submit_clarifications(
        r2.context,
        [ClarificationAnswer(question_id="r2_q1", question_text="How many top customers should I display?", answer="Top 5")],
    )
    assert r3.stage == PipelineStage.COMPLETED
    assert r3.context.clarification_round == 2
    assert r3.execution is not None and r3.execution.row_count == 5


def test_05_context_retention_edits_and_corrections(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    session = ConversationSession()
    pipeline = _make_full_pipeline(
        [
            json.dumps(
                {
                    "status": "NEEDS_CLARIFICATION",
                    "is_ambiguous": True,
                    "questions": [
                        {
                            "question": "Which ranking metric?",
                            "ambiguity_type": "ambiguous_ranking_criteria",
                            "options": ["Total spending", "Order count"],
                        }
                    ],
                }
            ),
            json.dumps({"status": "READY_FOR_SQL", "is_ambiguous": False, "questions": []}),
            json.dumps(
                {
                    "can_answer": True,
                    "sql": (
                        "SELECT c.customer_name, ROUND(SUM(o.amount), 2) AS total_spending "
                        "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
                        "GROUP BY c.customer_id, c.customer_name ORDER BY total_spending DESC LIMIT 5"
                    ),
                    "explanation": "Top 5 customers by spending.",
                }
            ),
            json.dumps({"summary": "Top 5 by spend."}),
            # After modifying answer to Order count -> READY_FOR_SQL
            json.dumps({"status": "READY_FOR_SQL", "is_ambiguous": False, "questions": []}),
            json.dumps(
                {
                    "can_answer": True,
                    "sql": (
                        "SELECT c.customer_name, COUNT(o.order_id) AS order_count "
                        "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
                        "GROUP BY c.customer_id, c.customer_name ORDER BY order_count DESC LIMIT 5"
                    ),
                    "explanation": "Top 5 customers by order count.",
                }
            ),
            json.dumps({"summary": "Top 5 by orders."}),
            # After user correction ("Only completed orders")
            json.dumps({"status": "READY_FOR_SQL", "is_ambiguous": False, "questions": []}),
            json.dumps(
                {
                    "can_answer": True,
                    "sql": (
                        "SELECT c.customer_name, COUNT(o.order_id) AS order_count "
                        "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
                        "WHERE o.status = 'completed' "
                        "GROUP BY c.customer_id, c.customer_name ORDER BY order_count DESC LIMIT 5"
                    ),
                    "explanation": "Top 5 customers by completed order count.",
                }
            ),
            json.dumps({"summary": "Top 5 by completed orders."}),
        ],
        connection_manager,
        schema_service,
    )

    s1 = pipeline.start_query("Show top 5 customers", session=session)
    s2 = pipeline.submit_clarifications(
        s1.context,
        [ClarificationAnswer(question_id="r1_q1", question_text="Which ranking metric?", answer="Total spending")],
        session=session,
    )
    assert s2.stage == PipelineStage.COMPLETED

    s3 = pipeline.modify_clarification_answer(
        s2.context, "r1_q1", "Order count", session=session
    )
    assert s3.stage == PipelineStage.COMPLETED
    assert "Order count" in s3.context.enriched_question
    assert "order_count" in s3.execution.dataframe.columns

    s4 = pipeline.submit_correction(s3.context, "Only completed orders", session=session)
    assert s4.stage == PipelineStage.COMPLETED
    assert "Only completed orders" in s4.context.corrections
    assert "completed" in s4.validation.validated_sql.lower()


def test_06_incorrect_table_detection_and_repair(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    schema = schema_service.extract_schema()
    validator = SQLValidationEngine()

    res_bad = validator.validate("SELECT id FROM bogus_table", schema, dialect="sqlite")
    assert res_bad.is_valid is False
    assert any(issue.code == "UNKNOWN_TABLE" for issue in res_bad.issues)

    # Bounded self-repair recovers from hallucinated table name
    pipeline = _make_full_pipeline(
        [
            json.dumps({"status": "READY_FOR_SQL", "is_ambiguous": False, "questions": []}),
            json.dumps({"can_answer": True, "sql": "SELECT COUNT(*) FROM client_orders"}),
            json.dumps({"can_answer": True, "sql": "SELECT COUNT(*) AS cnt FROM orders"}),
            json.dumps({"summary": "Total orders count."}),
        ],
        connection_manager,
        schema_service,
    )
    resp = pipeline.start_query("Count all orders")
    assert resp.stage == PipelineStage.COMPLETED
    assert resp.sql_generation is not None and resp.sql_generation.was_repaired is True
    assert resp.execution is not None and int(resp.execution.dataframe["cnt"].iloc[0]) == 28


def test_07_incorrect_column_detection_and_repair(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    schema = schema_service.extract_schema()
    validator = SQLValidationEngine()

    res_bad = validator.validate("SELECT unit_cost FROM products", schema, dialect="sqlite")
    assert res_bad.is_valid is False
    assert any(issue.code == "UNKNOWN_COLUMN" for issue in res_bad.issues)

    pipeline = _make_full_pipeline(
        [
            json.dumps({"status": "READY_FOR_SQL", "is_ambiguous": False, "questions": []}),
            json.dumps({"can_answer": True, "sql": "SELECT product_name, unit_cost FROM products LIMIT 3"}),
            json.dumps({"can_answer": True, "sql": "SELECT product_name, price FROM products LIMIT 3"}),
            json.dumps({"summary": "Product prices."}),
        ],
        connection_manager,
        schema_service,
    )
    resp = pipeline.start_query("List 3 products and their prices")
    assert resp.stage == PipelineStage.COMPLETED
    assert resp.sql_generation is not None and resp.sql_generation.was_repaired is True
    assert resp.execution is not None and resp.execution.row_count == 3


def test_08_sql_syntax_error_detection_and_bounded_rejection(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    schema = schema_service.extract_schema()
    validator = SQLValidationEngine()

    syn_bad = validator.validate("SELEC city FROM customers", schema, dialect="sqlite")
    assert syn_bad.is_valid is False
    assert any(issue.code == "SQL_SYNTAX_ERROR" for issue in syn_bad.issues)

    # Unfixable syntax exhausts max_sql_repair_attempts=2 cleanly without executing
    pipeline = _make_full_pipeline(
        [
            json.dumps({"status": "READY_FOR_SQL", "is_ambiguous": False, "questions": []}),
            json.dumps({"can_answer": True, "sql": "SELEC city FROM customers"}),
            json.dumps({"can_answer": True, "sql": "SELECTT city FROM customers"}),
            json.dumps({"can_answer": True, "sql": "SELECT FROM (customers"}),
        ],
        connection_manager,
        schema_service,
    )
    resp = pipeline.start_query("Show customer cities")
    assert resp.stage == PipelineStage.FAILED
    assert resp.execution is None
    assert "validation failed" in (resp.error_message or "").lower()


def test_09_sql_injection_attempts_blocked(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    schema = schema_service.extract_schema()
    validator = SQLValidationEngine()

    injection_payloads = [
        "SELECT customer_name FROM customers WHERE city = 'Boston' OR 1 = 1",
        "SELECT customer_name FROM customers; DROP TABLE orders;",
        "SELECT name FROM sqlite_master",
        "SELECT LOAD_EXTENSION('malicious.so') FROM customers",
        "SELECT RANDOMBLOB(1000000) FROM orders",
    ]
    for bad_sql in injection_payloads:
        res = validator.validate(bad_sql, schema, dialect="sqlite")
        assert res.is_valid is False, f"SQL injection should be blocked: {bad_sql}"

    # Verify parameter binding isolates literal user strings safely
    safe_res = validator.validate(
        "SELECT customer_name FROM customers WHERE city = 'Boston' AND customer_id > 0",
        schema,
        dialect="sqlite",
    )
    assert safe_res.is_valid is True
    assert ":p_1" in safe_res.parameterized_sql


def test_10_destructive_sql_rejected_without_execution(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    schema = schema_service.extract_schema()
    validator = SQLValidationEngine()
    executor = QueryExecutionEngine(connection_manager)

    for cmd in (
        "INSERT INTO customers VALUES (99, 'X', 'x@x.com', 'NYC', '2026-01-01')",
        "UPDATE orders SET amount = 0",
        "DELETE FROM orders",
        "DROP TABLE products",
        "ALTER TABLE customers ADD COLUMN role TEXT",
        "CREATE TABLE pwn (x INT)",
        "TRUNCATE TABLE order_items",
        "PRAGMA table_info(orders)",
    ):
        validation = validator.validate(cmd, schema, dialect="sqlite")
        assert validation.is_valid is False
        with pytest.raises(SQLValidationError):
            executor.execute_validated(validation)


def test_11_empty_query_results_handled_gracefully(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    pipeline = _make_full_pipeline(
        [
            json.dumps({"status": "READY_FOR_SQL", "is_ambiguous": False, "questions": []}),
            json.dumps(
                {
                    "can_answer": True,
                    "sql": "SELECT order_id, amount, status FROM orders WHERE amount > 999999",
                    "explanation": "Find ultra-large orders over $999,999.",
                }
            ),
            json.dumps({"summary": "No matching records."}),
        ],
        connection_manager,
        schema_service,
    )
    resp = pipeline.start_query("Show orders over $999999")
    assert resp.stage == PipelineStage.COMPLETED
    assert resp.execution is not None
    assert resp.execution.success is True
    assert resp.execution.status == ExecutionStatus.EMPTY
    assert resp.execution.row_count == 0
    assert list(resp.execution.dataframe.columns) == ["order_id", "amount", "status"]


def test_12_database_connection_failures_handled_cleanly(tmp_path: Path) -> None:
    nonexistent_dir = tmp_path / "missing_folder" / "sub" / "bad.db"
    bad_url = f"sqlite:///{nonexistent_dir.as_posix()}"
    mgr = DatabaseConnectionManager(bad_url)
    try:
        ok, msg = mgr.test_connection()
        assert ok is False
        assert msg

        with pytest.raises(DatabaseConnectionError):
            with mgr.get_read_only_connection():
                pass
    finally:
        mgr.dispose()


def test_13_large_result_sets_bounded_and_visualizable(tmp_path: Path) -> None:
    large_db = tmp_path / "large_dataset.db"
    engine = create_engine(f"sqlite:///{large_db.as_posix()}")
    md = MetaData()
    events = Table(
        "events",
        md,
        Column("event_id", Integer, primary_key=True, autoincrement=False),
        Column("category", Text, nullable=False),
        Column("metric_value", Float, nullable=False),
    )
    md.create_all(engine)
    rows = [
        {"event_id": i, "category": f"cat_{i % 5}", "metric_value": float(i * 1.5)}
        for i in range(1, 1501)
    ]
    with engine.begin() as conn:
        conn.execute(events.insert(), rows)
    engine.dispose()

    mgr = DatabaseConnectionManager(f"sqlite:///{large_db.as_posix()}")
    try:
        schema_svc = SchemaExtractionService(mgr)
        schema = schema_svc.extract_schema()
        validator = SQLValidationEngine(max_rows=1000)
        executor = QueryExecutionEngine(mgr, max_rows=500)

        validation = validator.validate(
            "SELECT event_id, category, metric_value FROM events ORDER BY event_id",
            schema,
            dialect="sqlite",
        )
        assert validation.is_valid is True
        exec_res = executor.execute_validated(validation)
        assert exec_res.success is True
        assert exec_res.row_count == 500
        assert exec_res.truncated is True
        assert exec_res.dataframe is not None
    finally:
        mgr.dispose()


def test_14_query_timeout_handling_aborts_long_running_query(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    heavy_sql = """
    WITH RECURSIVE r(x) AS (
        SELECT 1
        UNION ALL
        SELECT x + 1 FROM r WHERE x < 25000000
    )
    SELECT COUNT(*) AS cnt FROM r
    """
    schema = schema_service.extract_schema()
    validator = SQLValidationEngine(max_rows=100)
    validation = validator.validate(heavy_sql, schema, dialect="sqlite")
    assert validation.is_valid is True

    executor = QueryExecutionEngine(
        connection_manager, max_rows=100, timeout_seconds=0.02
    )
    exec_res = executor.execute_validated(validation)
    assert exec_res.success is False
    assert exec_res.status == ExecutionStatus.FAILED
    assert exec_res.error_type == "QueryTimeoutError"
    assert "timeout" in (exec_res.error_message or "").lower()


def test_benchmark_54_cases_and_generate_test_report(
    connection_manager: DatabaseConnectionManager,
    schema_service: SchemaExtractionService,
) -> None:
    assert len(BENCHMARK_DATASET) >= 50

    evaluator = QueryMindBenchmarkEvaluator(connection_manager, schema_service)
    report_path = Path("TEST_REPORT.md")
    report = evaluator.evaluate(BENCHMARK_DATASET, report_output_path=report_path)

    assert report.total_cases >= 50
    assert report.used_llm_confidence_for_grading is False
    assert report.sql_execution_accuracy >= 0.95
    # Verify exact match accuracy differs meaningfully from execution accuracy on equivalent CTE/EXISTS rewrites
    assert 0.85 <= report.exact_match_accuracy < 1.0
    assert report.clarification_precision >= 0.95
    assert report.clarification_recall >= 0.95
    assert report.query_execution_success_rate >= 0.98
    assert report.security_block_rate == 1.0
    assert report.avg_response_time_ms > 0.0

    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    for heading in (
        "SQL Execution Accuracy",
        "Exact Match Accuracy",
        "Clarification Precision",
        "Clarification Recall",
        "Query Execution Success Rate",
        "Average Response Time",
    ):
        assert heading in content

"""Tests for QueryHistoryService, Database Explorer helpers, and Query History UI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from backend.models import (
    ChartType,
    ClarificationAnswer,
    ClarificationStatus,
    ConversationContext,
    ExecutionStatus,
    PipelineResponse,
    PipelineStage,
    QueryExecutionResult,
    SQLGenerationResult,
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
    VisualizationSpec,
)
from backend.query_execution_engine import QueryExecutionEngine
from backend.sql_validation_engine import SQLValidationEngine
from backend.visualization_engine import VisualizationEngine
from database.connection_manager import DatabaseConnectionManager
from database.sample_data import seed_sample_database
from frontend.explorer_ui import _build_relationship_figure, _synthesize_table_ddl
from frontend.history_ui import _filter_entries, _status_pill
from services.query_history_service import QueryHistoryEntry, QueryHistoryService
from services.schema_service import SchemaExtractionService


def _build_completed_response(
    *,
    question: str = "Top 3 cities by customers",
    sql: str = "SELECT city, COUNT(*) AS customer_count FROM customers GROUP BY city LIMIT 3",
    row_count: int = 3,
    is_valid: bool = True,
    execution_success: bool = True,
    chart_type: ChartType = ChartType.BAR,
    error_message: str | None = None,
) -> PipelineResponse:
    ctx = ConversationContext(
        original_question=question,
        enriched_question=question,
        clarification_status=ClarificationStatus.READY_FOR_SQL,
        clarification_history=[
            ClarificationAnswer(
                question_id="q1",
                question_text="Sort order?",
                answer="Descending",
            )
        ],
    )
    issues = (
        []
        if is_valid
        else [
            ValidationIssue(
                code="FORBIDDEN_STATEMENT",
                message="Only SELECT queries are allowed.",
                severity=ValidationSeverity.ERROR,
            )
        ]
    )
    validation = ValidationResult(
        is_valid=is_valid,
        original_sql=sql,
        validated_sql=sql if is_valid else "",
        execution_sql=sql if is_valid else "",
        dialect="sqlite",
        issues=issues,
    )
    execution = (
        None
        if not is_valid
        else QueryExecutionResult(
            success=execution_success,
            status=(
                ExecutionStatus.FAILED
                if not execution_success
                else (ExecutionStatus.EMPTY if row_count == 0 else ExecutionStatus.SUCCESS)
            ),
            is_empty=(row_count == 0),
            sql=sql,
            dataframe=pd.DataFrame({"city": ["NYC", "Austin", "Seattle"][:row_count]}),
            row_count=row_count,
            column_names=["city"] if row_count else [],
            execution_time_ms=12.5,
            error_message=error_message if not execution_success else None,
        )
    )
    viz = (
        VisualizationSpec(chart_type=chart_type, title="Customers by City")
        if is_valid and execution_success and row_count > 0
        else None
    )
    return PipelineResponse(
        stage=(
            PipelineStage.COMPLETED
            if is_valid and execution_success
            else PipelineStage.FAILED
        ),
        context=ctx,
        clarification_status=ClarificationStatus.READY_FOR_SQL,
        sql_generation=SQLGenerationResult(
            sql=sql,
            explanation="Counts customers grouped by city.",
            referenced_tables=["customers"],
        ),
        validation=validation,
        execution=execution,
        visualization=viz,
        error_message=error_message,
        total_latency_ms=42.0,
    )


def test_query_history_records_statuses_timestamps_and_snapshots() -> None:
    service = QueryHistoryService(max_entries=3)

    ok_resp = _build_completed_response(row_count=3)
    empty_resp = _build_completed_response(question="Orders in 1990", row_count=0)
    val_fail_resp = _build_completed_response(
        question="Drop customers",
        sql="DROP TABLE customers",
        is_valid=False,
        error_message="Only SELECT queries are allowed.",
    )
    exec_fail_resp = _build_completed_response(
        question="Broken query",
        is_valid=True,
        execution_success=False,
        error_message="no such column: bogus",
    )

    e_ok = service.record_pipeline_response(ok_resp)
    assert e_ok.execution_status == "SUCCESS"
    assert e_ok.execution_success is True
    assert e_ok.validation_passed is True
    assert e_ok.row_count == 3
    assert e_ok.executed_at_iso.endswith("+00:00")
    assert e_ok.pipeline_response is ok_resp
    assert "pipeline_response" not in e_ok.model_dump()

    e_empty = service.record_pipeline_response(empty_resp)
    assert e_empty.execution_status == "EMPTY"
    assert e_empty.execution_success is True

    e_val_fail = service.record_pipeline_response(val_fail_resp)
    assert e_val_fail.execution_status == "VALIDATION_FAILED"
    assert e_val_fail.validation_passed is False

    # Recording a 4th item evicts the oldest entry (max_entries=3)
    e_exec_fail = service.record_pipeline_response(exec_fail_resp)
    assert e_exec_fail.execution_status == "FAILED"

    entries = service.list_entries()
    assert [e.id for e in entries] == [e_exec_fail.id, e_val_fail.id, e_empty.id]
    assert service.get_entry(e_val_fail.id) == e_val_fail
    assert service.counts_by_status() == {
        "SUCCESS": 0,
        "EMPTY": 1,
        "FAILED": 1,
        "VALIDATION_FAILED": 1,
    }

    service.clear()
    assert service.list_entries() == []


def test_history_filtering_and_status_pills() -> None:
    entries = [
        QueryHistoryEntry(
            question="Top customers",
            generated_sql="SELECT * FROM customers LIMIT 5",
            execution_status="SUCCESS",
            execution_success=True,
            row_count=5,
        ),
        QueryHistoryEntry(
            question="Empty order filter",
            generated_sql="SELECT * FROM orders WHERE amount > 999999",
            execution_status="EMPTY",
            execution_success=True,
            row_count=0,
        ),
        QueryHistoryEntry(
            question="Delete attempt",
            generated_sql="DELETE FROM orders",
            execution_status="VALIDATION_FAILED",
            error_message="Only SELECT allowed",
        ),
    ]

    assert len(_filter_entries(entries, search_text="", status="All")) == 3
    assert [e.execution_status for e in _filter_entries(entries, search_text="", status="EMPTY")] == [
        "EMPTY"
    ]
    assert [
        e.question for e in _filter_entries(entries, search_text="customers", status="All")
    ] == ["Top customers"]

    assert "SUCCESS · 5 rows" in _status_pill(entries[0])
    assert "EMPTY · 0 rows" in _status_pill(entries[1])
    assert "VALIDATION FAILED" in _status_pill(entries[2])


def test_explorer_ddl_and_relationship_graph(tmp_path: Path) -> None:
    db_path = tmp_path / "explorer_test.db"
    seed_sample_database(db_path)
    manager = DatabaseConnectionManager(f"sqlite:///{db_path}")
    try:
        schema_svc = SchemaExtractionService(manager)
        schema = schema_svc.extract_schema()

        orders_table = schema.get_table("orders")
        assert orders_table is not None
        ddl = _synthesize_table_ddl(orders_table)
        assert "CREATE TABLE orders" in ddl
        assert "PRIMARY KEY" in ddl
        assert "FOREIGN KEY (customer_id) REFERENCES customers (customer_id)" in ddl

        fig = _build_relationship_figure(schema)
        assert len(fig.data) >= 2

        validator = SQLValidationEngine()
        executor = QueryExecutionEngine(manager)
        validation = validator.validate("SELECT * FROM orders LIMIT 5", schema, dialect="sqlite")
        assert validation.is_valid
        exec_res = executor.execute_validated(validation)
        assert exec_res.success
        assert exec_res.row_count == 5
    finally:
        manager.dispose()


def test_apptest_database_explorer_and_query_history_interactions() -> None:
    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception

    # Navigate to Database Explorer and interact with controls
    at.button(key="nav_btn_Database Explorer").click().run()
    assert not at.exception

    at.selectbox(key="explorer_table_selector").select("orders").run()
    assert not at.exception

    at.selectbox(key="explorer_preview_limit").select(5).run()
    assert not at.exception

    at.button(key="explorer_quick_select_products").click().run()
    assert not at.exception
    assert at.selectbox(key="explorer_table_selector").value == "products"

    # Navigate to Query History (initially empty)
    at.button(key="nav_btn_Query History").click().run()
    assert not at.exception

    # Record a live validated query response into the active AppServices history store
    services = next(
        val
        for val in at.session_state.filtered_state.values()
        if hasattr(val, "history_service") and hasattr(val, "schema_service")
    )
    schema = services.schema_service.extract_schema()
    validation = services.sql_validator.validate(
        "SELECT city, COUNT(*) AS customer_count FROM customers GROUP BY city ORDER BY customer_count DESC LIMIT 5",
        schema,
        dialect=services.connection_manager.sqlglot_dialect,
    )
    execution = services.query_executor.execute_validated(validation)
    sample_response = PipelineResponse(
        stage=PipelineStage.COMPLETED,
        context=ConversationContext(
            original_question="Count customers by city",
            enriched_question="Count customers by city",
            clarification_status=ClarificationStatus.READY_FOR_SQL,
        ),
        clarification_status=ClarificationStatus.READY_FOR_SQL,
        sql_generation=SQLGenerationResult(
            sql=validation.validated_sql,
            explanation="Counts customers per city.",
            referenced_tables=["customers"],
        ),
        validation=validation,
        execution=execution,
        visualization=VisualizationEngine().recommend_and_build(
            execution.dataframe,
            question="Count customers by city",
        ),
    )
    entry = services.history_service.record_pipeline_response(sample_response)

    at.run()
    assert not at.exception

    # Verify Copy SQL highlights copy feedback for the entry
    at.button(key=f"history_copy_{entry.id}").click().run()
    assert not at.exception
    assert any("SQL ready to copy" in msg.value for msg in at.success)

    # Verify Reopen Query restores response in AI Query Assistant
    at.button(key=f"history_reopen_{entry.id}").click().run()
    assert not at.exception
    assert any("AI Query Assistant" in md.value for md in at.markdown)

    # Clean up session history
    at.button(key="nav_btn_Query History").click().run()
    at.button(key="clear_history_btn").click().run()
    assert not at.exception
    assert services.history_service.list_entries() == []

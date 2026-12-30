"""Tests for the Query Execution Engine including validation gate, empty results, metadata, and timeouts."""

from __future__ import annotations

import pandas as pd
import pytest

from backend.models import DatabaseSchema, ExecutionStatus, ValidationResult
from backend.query_execution_engine import QueryExecutionEngine
from backend.sql_validation_engine import SQLValidationEngine
from database.connection_manager import DatabaseConnectionManager
from utils.exceptions import SQLValidationError


def test_executes_validated_select_into_dataframe_with_metadata(
    connection_manager: DatabaseConnectionManager,
    extracted_schema: DatabaseSchema,
) -> None:
    validator = SQLValidationEngine(max_rows=100)
    executor = QueryExecutionEngine(connection_manager, max_rows=100, timeout_seconds=10.0)

    valid = validator.validate(
        "SELECT order_id, order_date, amount FROM orders WHERE status = 'completed' ORDER BY order_id LIMIT 5",
        extracted_schema,
        dialect="sqlite",
    )
    assert valid.is_valid is True

    res = executor.execute(valid)
    assert res.success is True
    assert res.status == ExecutionStatus.SUCCESS
    assert res.is_empty is False
    assert res.row_count == 5
    assert res.truncated is False
    assert res.column_names == ["order_id", "order_date", "amount"]
    assert isinstance(res.dataframe, pd.DataFrame)
    assert pd.api.types.is_datetime64_any_dtype(res.dataframe["order_date"])
    assert res.execution_time_ms >= 0.0
    assert res.bind_param_count == 1

    meta = res.metadata_dict()
    assert meta["status"] == "SUCCESS"
    assert meta["row_count"] == 5
    assert meta["dialect"] == "sqlite"
    assert meta["timeout_seconds"] == 10.0


def test_handles_empty_results_with_preserved_columns_and_metadata(
    connection_manager: DatabaseConnectionManager,
    extracted_schema: DatabaseSchema,
) -> None:
    validator = SQLValidationEngine(max_rows=100)
    executor = QueryExecutionEngine(connection_manager, max_rows=100)

    valid = validator.validate(
        "SELECT order_id, amount, status FROM orders WHERE order_id = -999",
        extracted_schema,
        dialect="sqlite",
    )
    assert valid.is_valid is True

    res = executor.execute_validated(valid)
    assert res.success is True
    assert res.status == ExecutionStatus.EMPTY
    assert res.is_empty is True
    assert res.row_count == 0
    assert res.column_names == ["order_id", "amount", "status"]
    assert isinstance(res.dataframe, pd.DataFrame)
    assert res.dataframe.empty
    assert list(res.dataframe.columns) == ["order_id", "amount", "status"]
    assert "0 records" in res.summary_message


def test_refuses_unvalidated_raw_sql_and_failed_validation_results(
    connection_manager: DatabaseConnectionManager,
    extracted_schema: DatabaseSchema,
) -> None:
    validator = SQLValidationEngine(max_rows=50)
    executor = QueryExecutionEngine(connection_manager, max_rows=50)

    with pytest.raises(SQLValidationError, match="unvalidated SQL"):
        executor.execute("SELECT 1")  # type: ignore[arg-type]

    invalid = validator.validate(
        "DROP TABLE orders", extracted_schema, dialect="sqlite"
    )
    assert invalid.is_valid is False
    with pytest.raises(SQLValidationError, match="Refused to execute unvalidated"):
        executor.execute(invalid)
    with pytest.raises(SQLValidationError, match="Refused to execute unvalidated"):
        executor.execute_validated(invalid)


def test_query_execution_timeout_cancels_long_running_query(
    connection_manager: DatabaseConnectionManager,
) -> None:
    executor = QueryExecutionEngine(
        connection_manager, max_rows=100, timeout_seconds=0.05
    )
    heavy_sql = """
    WITH RECURSIVE cnt(x) AS (
        SELECT 1
        UNION ALL
        SELECT x + 1 FROM cnt WHERE x < 20000000
    )
    SELECT SUM(x) AS total FROM cnt
    """
    validated_heavy = ValidationResult(
        is_valid=True,
        original_sql=heavy_sql,
        validated_sql=heavy_sql,
        parameterized_sql=heavy_sql,
        dialect="sqlite",
    )
    res = executor.execute(validated_heavy)
    assert res.success is False
    assert res.status == ExecutionStatus.FAILED
    assert res.error_type == "QueryTimeoutError"
    assert "timeout" in (res.error_message or "").lower()


def test_detects_row_truncation_at_max_rows(
    connection_manager: DatabaseConnectionManager,
    extracted_schema: DatabaseSchema,
) -> None:
    validator = SQLValidationEngine(max_rows=10)
    executor = QueryExecutionEngine(connection_manager, max_rows=3)

    valid = validator.validate(
        "SELECT order_id FROM orders ORDER BY order_id",
        extracted_schema,
        dialect="sqlite",
    )
    res = executor.execute(valid)
    assert res.success is True
    assert res.status == ExecutionStatus.SUCCESS
    assert res.row_count == 3
    assert res.truncated is True


def test_runtime_sql_error_returns_structured_failure(
    connection_manager: DatabaseConnectionManager,
) -> None:
    executor = QueryExecutionEngine(connection_manager, max_rows=100)
    simulated_valid = ValidationResult(
        is_valid=True,
        original_sql="SELECT missing_column FROM orders",
        validated_sql="SELECT missing_column FROM orders",
        parameterized_sql="SELECT missing_column FROM orders",
        dialect="sqlite",
    )
    res = executor.execute(simulated_valid)
    assert res.success is False
    assert res.status == ExecutionStatus.FAILED
    assert res.error_type is not None
    assert res.error_message is not None

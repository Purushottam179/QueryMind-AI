"""Query Execution Engine enforcing validated SQL, parameterization, row caps, and timeouts."""

from __future__ import annotations

import re
import time
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.models import ExecutionStatus, QueryExecutionResult, ValidationResult
from database.connection_manager import DatabaseConnectionManager
from utils.exceptions import DatabaseConnectionError, SQLValidationError
from utils.logger import get_logger

logger = get_logger(__name__)

_ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?$")


class QueryExecutionEngine:
    """Executes SQLGlot-validated read-only queries into normalized Pandas DataFrames."""

    def __init__(
        self,
        connection_manager: DatabaseConnectionManager,
        *,
        max_rows: int = 1000,
        timeout_seconds: float = 15.0,
    ) -> None:
        self._connection_manager = connection_manager
        self._max_rows = max_rows
        self._timeout_seconds = max(0.01, float(timeout_seconds))

    @property
    def max_rows(self) -> int:
        """Return configured maximum result rows."""
        return self._max_rows

    @property
    def timeout_seconds(self) -> float:
        """Return configured execution timeout in seconds."""
        return self._timeout_seconds

    def update_limits(
        self,
        *,
        max_rows: int | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        """Update execution row cap and timeout at runtime."""
        if max_rows is not None and max_rows >= 1:
            self._max_rows = max_rows
        if timeout_seconds is not None and timeout_seconds > 0:
            self._timeout_seconds = float(timeout_seconds)

    def execute_validated(self, validation: ValidationResult) -> QueryExecutionResult:
        """Execute a validated SQLGlot ValidationResult against the active database."""
        return self.execute(validation)

    def execute(self, validation: ValidationResult) -> QueryExecutionResult:
        """Execute ONLY a passing ValidationResult and return structured Pandas results."""
        if not isinstance(validation, ValidationResult):
            logger.error(
                "Blocked direct SQL execution attempt with non-ValidationResult type '%s'.",
                type(validation).__name__,
            )
            raise SQLValidationError(
                "Refused to execute unvalidated SQL: queries must pass SQLValidationEngine first."
            )

        if not validation.is_valid:
            errors = "; ".join(validation.errors) or "validation failed."
            logger.warning("Blocked execution of invalid SQL: %s", errors)
            raise SQLValidationError(
                f"Refused to execute unvalidated or invalid SQL: {errors}"
            )

        sql = validation.execution_sql
        bind_params = dict(validation.bind_params or {})
        dialect = self._connection_manager.raw_dialect

        logger.info(
            "Executing validated %s query (max_rows=%d, timeout=%.2fs, bind_params=%d).",
            dialect,
            self._max_rows,
            self._timeout_seconds,
            len(bind_params),
        )
        return self._execute_sql(sql=sql, bind_params=bind_params, dialect=dialect)

    def _execute_sql(
        self,
        *,
        sql: str,
        bind_params: dict[str, Any],
        dialect: str,
    ) -> QueryExecutionResult:
        start = time.perf_counter()
        driver_conn: Any = None
        progress_installed = False

        try:
            with self._connection_manager.get_read_only_connection() as conn:
                driver_conn = self._extract_sqlite_driver(conn)
                if driver_conn is not None and hasattr(
                    driver_conn, "set_progress_handler"
                ):
                    deadline = time.monotonic() + self._timeout_seconds

                    def _abort_on_timeout() -> int:
                        return 1 if time.monotonic() > deadline else 0

                    driver_conn.set_progress_handler(_abort_on_timeout, 5000)
                    progress_installed = True
                elif dialect in ("postgresql", "postgres"):
                    timeout_ms = int(self._timeout_seconds * 1000)
                    conn.execute(text(f"SET LOCAL statement_timeout = {timeout_ms}"))

                try:
                    result = conn.execute(text(sql), bind_params)
                    column_names = [str(col) for col in result.keys()]
                    raw_rows = result.fetchmany(self._max_rows + 1)
                finally:
                    if progress_installed and driver_conn is not None:
                        try:
                            driver_conn.set_progress_handler(None, 0)
                        except Exception:
                            pass

            truncated = len(raw_rows) > self._max_rows
            bounded_rows = raw_rows[: self._max_rows]

            df = pd.DataFrame(bounded_rows, columns=column_names)
            df = self._normalize_dataframe(df)
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            col_types = {str(col): str(df[col].dtype) for col in df.columns}
            row_count = len(df)
            is_empty = row_count == 0
            status = ExecutionStatus.EMPTY if is_empty else ExecutionStatus.SUCCESS

            if is_empty:
                summary = (
                    f"Query executed successfully in {elapsed_ms:.2f} ms and returned 0 records."
                )
                logger.info("Query succeeded with 0 rows in %.2f ms.", elapsed_ms)
            else:
                trunc_note = " (truncated to row limit)" if truncated else ""
                summary = (
                    f"Query executed successfully in {elapsed_ms:.2f} ms; "
                    f"returned {row_count} record(s){trunc_note}."
                )
                logger.info(
                    "Executed SQL in %.2f ms (%d rows, truncated=%s, params=%d).",
                    elapsed_ms,
                    row_count,
                    truncated,
                    len(bind_params),
                )

            return QueryExecutionResult(
                success=True,
                status=status,
                is_empty=is_empty,
                sql=sql,
                dataframe=df,
                row_count=row_count,
                column_names=column_names,
                column_types=col_types,
                execution_time_ms=elapsed_ms,
                truncated=truncated,
                dialect=dialect,
                max_rows_limit=self._max_rows,
                timeout_seconds=self._timeout_seconds,
                bind_param_count=len(bind_params),
                summary_message=summary,
            )
        except (DatabaseConnectionError, SQLAlchemyError) as exc:
            return self._build_failure_result(sql, bind_params, dialect, start, exc)
        except Exception as exc:
            logger.exception("Unexpected failure during SQL query execution.")
            return self._build_failure_result(sql, bind_params, dialect, start, exc)

    def _build_failure_result(
        self,
        sql: str,
        bind_params: dict[str, Any],
        dialect: str,
        start: float,
        exc: Exception,
    ) -> QueryExecutionResult:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        msg = str(exc)
        if "interrupted" in msg.lower():
            timeout_msg = (
                f"Query exceeded execution timeout of {self._timeout_seconds:g}s "
                "and was safely cancelled."
            )
            logger.warning(timeout_msg)
            return QueryExecutionResult(
                success=False,
                status=ExecutionStatus.FAILED,
                is_empty=False,
                sql=sql,
                dataframe=None,
                row_count=0,
                execution_time_ms=elapsed_ms,
                dialect=dialect,
                max_rows_limit=self._max_rows,
                timeout_seconds=self._timeout_seconds,
                bind_param_count=len(bind_params),
                summary_message=timeout_msg,
                error_type="QueryTimeoutError",
                error_message=timeout_msg,
            )

        error_type = type(
            getattr(exc, "original_error", None) or exc
        ).__name__
        logger.warning("SQL execution failed (%s): %s", error_type, msg)
        return QueryExecutionResult(
            success=False,
            status=ExecutionStatus.FAILED,
            is_empty=False,
            sql=sql,
            dataframe=None,
            row_count=0,
            execution_time_ms=elapsed_ms,
            dialect=dialect,
            max_rows_limit=self._max_rows,
            timeout_seconds=self._timeout_seconds,
            bind_param_count=len(bind_params),
            summary_message=f"Query execution failed ({error_type}).",
            error_type=error_type,
            error_message=msg,
        )

    def _extract_sqlite_driver(self, conn: Any) -> Any:
        if self._connection_manager.raw_dialect != "sqlite":
            return None
        raw_wrapper = getattr(conn, "connection", None)
        if raw_wrapper is None:
            return None
        return getattr(
            raw_wrapper,
            "driver_connection",
            getattr(raw_wrapper, "dbapi_connection", raw_wrapper),
        )

    def _normalize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        normalized = df.copy()
        for col in normalized.columns:
            series = normalized[col]
            if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
                non_null = series.dropna().astype(str)
                if not non_null.empty and all(
                    _ISO_DATE_PATTERN.match(val.strip()) for val in non_null.head(20)
                ):
                    parsed = pd.to_datetime(series, errors="coerce")
                    if parsed.notna().sum() == series.notna().sum():
                        normalized[col] = parsed
        return normalized

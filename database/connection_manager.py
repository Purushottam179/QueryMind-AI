"""SQLAlchemy database connection manager with read-only execution safeguards."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import SQLAlchemyError

from utils.exceptions import DatabaseConnectionError
from utils.helpers import map_sqlalchemy_to_sqlglot_dialect, mask_database_url
from utils.logger import get_logger

logger = get_logger(__name__)


class DatabaseConnectionManager:
    """Manages SQLAlchemy engine lifecycle, health checks, and read-only query connections."""

    def __init__(
        self,
        database_url: str,
        *,
        read_only_execution: bool = True,
        query_timeout_seconds: int = 15,
    ) -> None:
        if not database_url or not database_url.strip():
            raise DatabaseConnectionError("Database URL cannot be empty.")

        self._database_url = database_url.strip()
        self._read_only_execution = read_only_execution
        self._query_timeout_seconds = query_timeout_seconds
        self._engine: Engine = self._build_engine(self._database_url)

    def _build_engine(self, database_url: str) -> Engine:
        connect_args: dict[str, object] = {}
        if database_url.startswith("sqlite"):
            connect_args = {
                "check_same_thread": False,
                "timeout": self._query_timeout_seconds,
            }
        try:
            engine = create_engine(
                database_url,
                connect_args=connect_args,
                pool_pre_ping=True,
                future=True,
            )
            if database_url.startswith("sqlite"):
                @event.listens_for(engine, "connect")
                def _enable_sqlite_foreign_keys(dbapi_connection: Any, _: Any) -> None:
                    cursor = dbapi_connection.cursor()
                    cursor.execute("PRAGMA foreign_keys = ON")
                    cursor.close()
            return engine
        except Exception as exc:
            raise DatabaseConnectionError(
                f"Failed to initialize SQLAlchemy engine for {mask_database_url(database_url)}: {exc}",
                original_error=exc,
            ) from exc

    @property
    def engine(self) -> Engine:
        """Return active SQLAlchemy Engine."""
        return self._engine

    @property
    def database_url(self) -> str:
        """Return raw SQLAlchemy database URL."""
        return self._database_url

    @property
    def masked_url(self) -> str:
        """Return database URL with password masked for logging/UI display."""
        return mask_database_url(self._database_url)

    @property
    def raw_dialect(self) -> str:
        """Return SQLAlchemy dialect name (e.g. sqlite, postgresql)."""
        return self._engine.dialect.name.lower()

    @property
    def sqlglot_dialect(self) -> str:
        """Return corresponding SQLGlot dialect identifier."""
        return map_sqlalchemy_to_sqlglot_dialect(self.raw_dialect)

    @property
    def database_display_name(self) -> str:
        """Return friendly short database name for schema and UI display."""
        if self.raw_dialect == "sqlite":
            raw_path = self._database_url.replace("sqlite:///", "", 1)
            if raw_path in (":memory:", ""):
                return "sqlite-memory"
            return Path(raw_path).name
        return self.masked_url

    def test_connection(self) -> tuple[bool, str]:
        """Verify active database connectivity with a lightweight probe."""
        try:
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True, f"Connected ({self.raw_dialect}: {self.database_display_name})"
        except SQLAlchemyError as exc:
            logger.warning("Database connection check failed: %s", exc)
            return False, f"Connection failed: {exc}"

    @contextmanager
    def get_connection(self) -> Iterator[Connection]:
        """Yield a standard SQLAlchemy Connection (used for schema inspection)."""
        conn: Connection | None = None
        try:
            conn = self._engine.connect()
            yield conn
        except SQLAlchemyError as exc:
            raise DatabaseConnectionError(
                f"Database operation failed: {exc}",
                original_error=exc,
            ) from exc
        finally:
            if conn is not None:
                conn.close()

    @contextmanager
    def get_read_only_connection(self) -> Iterator[Connection]:
        """Yield a SQLAlchemy Connection hardened for read-only query execution."""
        conn: Connection | None = None
        sqlite_ro_applied = False
        try:
            conn = self._engine.connect()
            if self._read_only_execution and self.raw_dialect == "sqlite":
                conn.execute(text("PRAGMA query_only = ON"))
                sqlite_ro_applied = True
            yield conn
        except SQLAlchemyError as exc:
            raise DatabaseConnectionError(
                f"Read-only query connection failed: {exc}",
                original_error=exc,
            ) from exc
        finally:
            if conn is not None:
                try:
                    conn.rollback()
                except Exception:
                    pass
                if sqlite_ro_applied:
                    try:
                        conn.execute(text("PRAGMA query_only = OFF"))
                    except Exception:
                        pass
                conn.close()

    def switch_database(self, new_database_url: str) -> None:
        """Switch to a new database URL atomically after verifying connectivity."""
        cleaned_url = new_database_url.strip()
        if not cleaned_url:
            raise DatabaseConnectionError("Target database URL cannot be empty.")

        candidate_engine = self._build_engine(cleaned_url)
        try:
            with candidate_engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception as exc:
            candidate_engine.dispose()
            raise DatabaseConnectionError(
                f"Cannot connect to target database ({mask_database_url(cleaned_url)}): {exc}",
                original_error=exc,
            ) from exc

        old_engine = self._engine
        self._engine = candidate_engine
        self._database_url = cleaned_url
        old_engine.dispose()
        logger.info("Switched active database to %s", self.masked_url)

    def dispose(self) -> None:
        """Release all engine connection pool resources."""
        self._engine.dispose()

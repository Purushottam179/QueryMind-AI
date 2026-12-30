"""Automatic first-start database initialization helper for local & cloud deployments."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import tempfile

from sqlalchemy.exc import SQLAlchemyError

from database.connection_manager import DatabaseConnectionManager
from database.sample_data import seed_sample_database
from utils.config import AppSettings
from utils.logger import get_logger

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_sqlite_target(raw_sqlite_path: str) -> Path:
    candidate = Path(raw_sqlite_path)
    if candidate.is_absolute():
        return candidate
    return _PROJECT_ROOT / candidate


def ensure_database_initialized(settings: AppSettings) -> Path | None:
    """Initialize and seed the default SQLite database on first startup if configured."""
    if not settings.auto_seed_sample_db:
        return None

    db_url = settings.database_url.strip()
    if not db_url.startswith("sqlite:///"):
        return None

    raw_sqlite_path = db_url.replace("sqlite:///", "", 1)
    if raw_sqlite_path in (":memory:", ""):
        return None

    target_path = _resolve_sqlite_target(raw_sqlite_path)
    try:
        seeded_path = seed_sample_database(target_path)
        logger.info("Verified database initialization at %s", seeded_path)
        return seeded_path
    except (OSError, SQLAlchemyError, sqlite3.Error) as exc:
        # Cloud or read-only app directories (e.g., Streamlit Cloud /mount/src)
        # raise OSError or sqlite/SQLAlchemy OperationalError; fall back to writable temp storage.
        fallback_path = Path(tempfile.gettempdir()) / "querymind_ai" / target_path.name
        logger.warning(
            "Primary DB path %s unavailable (%s); initializing SQLite DB at %s.",
            target_path,
            exc,
            fallback_path,
        )
        seeded_path = seed_sample_database(fallback_path)
        return seeded_path


def resolve_sample_database_url(settings: AppSettings) -> str:
    """Ensure sample SQLite database exists in primary or temp location and return its SQLAlchemy URL."""
    seeded_path = ensure_database_initialized(settings)
    effective_url = settings.database_url
    if (
        seeded_path is not None
        and settings.database_url.strip().startswith("sqlite:///")
    ):
        effective_url = f"sqlite:///{seeded_path.resolve().as_posix()}"
    return effective_url


def create_connection_manager(settings: AppSettings) -> DatabaseConnectionManager:
    """Ensure initial database exists (if SQLite) and return connected manager."""
    effective_url = resolve_sample_database_url(settings)

    return DatabaseConnectionManager(
        effective_url,
        read_only_execution=True,
        query_timeout_seconds=settings.query_timeout_seconds,
    )

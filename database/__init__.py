"""Database connectivity, auto-initialization, and sample SQLite bootstrap package."""

from database.connection_manager import DatabaseConnectionManager
from database.initializer import create_connection_manager, ensure_database_initialized
from database.sample_data import build_sample_metadata, seed_sample_database

__all__ = [
    "DatabaseConnectionManager",
    "build_sample_metadata",
    "create_connection_manager",
    "ensure_database_initialized",
    "seed_sample_database",
]

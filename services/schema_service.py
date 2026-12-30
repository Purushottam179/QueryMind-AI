"""Schema extraction service backed by SQLAlchemy introspection."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import inspect, text
from sqlalchemy.exc import SQLAlchemyError

from backend.models import (
    ColumnSchema,
    DatabaseSchema,
    ForeignKeySchema,
    TableRelationship,
    TableSchema,
)
from database.connection_manager import DatabaseConnectionManager
from utils.exceptions import SchemaExtractionError
from utils.logger import get_logger

logger = get_logger(__name__)


_KNOWN_COLUMN_DESCRIPTIONS: dict[tuple[str, str], str] = {
    ("customers", "customer_id"): "Unique customer identifier (primary key).",
    ("customers", "customer_name"): "Full name of the customer.",
    ("customers", "email"): "Unique customer email address.",
    ("customers", "city"): "City where the customer is located.",
    ("customers", "registration_date"): "ISO date (YYYY-MM-DD) when the customer registered.",
    ("orders", "order_id"): "Unique order identifier (primary key).",
    ("orders", "customer_id"): "Foreign key referencing customers.customer_id.",
    ("orders", "order_date"): "ISO date (YYYY-MM-DD) when the order was placed.",
    ("orders", "amount"): "Total monetary value of the order in USD.",
    ("orders", "status"): "Order lifecycle status (e.g., completed, pending, cancelled, refunded).",
    ("products", "product_id"): "Unique product identifier (primary key).",
    ("products", "product_name"): "Display name of the product.",
    ("products", "category"): "Product category (Electronics, Software, Office, Accessories).",
    ("products", "price"): "Current catalog unit selling price in USD.",
    ("products", "stock_quantity"): "Available inventory unit count on hand.",
    ("order_items", "item_id"): "Unique order line-item identifier (primary key).",
    ("order_items", "order_id"): "Foreign key referencing orders.order_id.",
    ("order_items", "product_id"): "Foreign key referencing products.product_id.",
    ("order_items", "quantity"): "Number of units purchased in this order line item.",
    ("order_items", "unit_price"): "Unit price in USD applied to this line item.",
}


def _infer_column_description(
    table_name: str, col_name: str, raw_comment: str | None, is_pk: bool
) -> str:
    if raw_comment and raw_comment.strip():
        return raw_comment.strip()
    known = _KNOWN_COLUMN_DESCRIPTIONS.get((table_name.lower(), col_name.lower()))
    if known:
        return known
    lower = col_name.lower()
    if is_pk:
        return f"Primary key identifier for {table_name}."
    if lower.endswith("_date") or lower.endswith("_at"):
        return f"Date/timestamp value for {col_name.replace('_', ' ')}."
    if lower.endswith("_id"):
        return f"Identifier / reference key for {col_name[:-3].replace('_', ' ')}."
    if "price" in lower or "amount" in lower or "total" in lower or "cost" in lower:
        return f"Monetary amount for {col_name.replace('_', ' ')}."
    return f"{col_name.replace('_', ' ').capitalize()} attribute of {table_name}."


def _serialize_cell(value: Any) -> Any:
    """Convert database cell values into JSON-safe primitives for prompts/UI."""
    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, str) and len(value) > 80:
            return f"{value[:77]}..."
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    return str(value)


class SchemaExtractionService:
    """Extracts tables, columns, types, PKs, FKs, and table relationships via SQLAlchemy."""

    def __init__(
        self,
        connection_manager: DatabaseConnectionManager,
        *,
        sample_rows_per_table: int = 3,
    ) -> None:
        self._connection_manager = connection_manager
        self._sample_rows_per_table = sample_rows_per_table
        self._cache: dict[str, DatabaseSchema] = {}

    def invalidate_cache(self) -> None:
        """Clear cached schema snapshots."""
        self._cache.clear()

    def extract_schema(self, *, force_refresh: bool = False) -> DatabaseSchema:
        """Inspect connected database and return structured DatabaseSchema."""
        cache_key = self._connection_manager.database_url
        if not force_refresh and cache_key in self._cache:
            return self._cache[cache_key]

        try:
            with self._connection_manager.get_connection() as conn:
                inspector = inspect(conn)
                preparer = self._connection_manager.engine.dialect.identifier_preparer

                raw_tables = inspector.get_table_names()
                user_tables = [
                    name for name in raw_tables if not name.lower().startswith("sqlite_")
                ]

                tables: list[TableSchema] = []
                relationships: list[TableRelationship] = []

                for table_name in user_tables:
                    pk_info = inspector.get_pk_constraint(table_name) or {}
                    pk_column_names = list(pk_info.get("constrained_columns") or [])
                    pk_cols_lower = {col.lower() for col in pk_column_names}

                    unique_col_sets = self._get_unique_column_sets(
                        inspector, table_name, pk_cols_lower
                    )

                    columns: list[ColumnSchema] = []
                    for col_meta in inspector.get_columns(table_name):
                        col_name = str(col_meta["name"])
                        is_pk = col_name.lower() in pk_cols_lower
                        raw_comment = col_meta.get("comment")
                        columns.append(
                            ColumnSchema(
                                name=col_name,
                                data_type=str(col_meta.get("type", "TEXT")),
                                nullable=bool(col_meta.get("nullable", True)),
                                primary_key=is_pk,
                                default=(
                                    str(col_meta["default"])
                                    if col_meta.get("default") is not None
                                    else None
                                ),
                                description=_infer_column_description(
                                    table_name,
                                    col_name,
                                    str(raw_comment) if raw_comment else None,
                                    is_pk,
                                ),
                            )
                        )

                    foreign_keys: list[ForeignKeySchema] = []
                    for fk_meta in inspector.get_foreign_keys(table_name):
                        referred_table = fk_meta.get("referred_table")
                        constrained = list(fk_meta.get("constrained_columns") or [])
                        referred_cols = list(fk_meta.get("referred_columns") or [])
                        if not (referred_table and constrained and referred_cols):
                            continue

                        fk_schema = ForeignKeySchema(
                            constrained_columns=constrained,
                            referred_table=str(referred_table),
                            referred_columns=referred_cols,
                            constraint_name=(
                                str(fk_meta["name"])
                                if fk_meta.get("name") is not None
                                else None
                            ),
                        )
                        foreign_keys.append(fk_schema)

                        fk_col_set = frozenset(col.lower() for col in constrained)
                        rel_type = (
                            "one-to-one"
                            if fk_col_set in unique_col_sets
                            else "many-to-one"
                        )
                        join_clauses = [
                            f"{table_name}.{src} = {referred_table}.{dst}"
                            for src, dst in zip(constrained, referred_cols)
                        ]
                        relationships.append(
                            TableRelationship(
                                source_table=table_name,
                                source_columns=constrained,
                                target_table=str(referred_table),
                                target_columns=referred_cols,
                                relationship_type=rel_type,
                                join_condition=" AND ".join(join_clauses),
                            )
                        )

                    quoted_table = preparer.quote(table_name)
                    row_count = self._fetch_row_count(conn, quoted_table)
                    sample_rows = self._fetch_sample_rows(conn, quoted_table)

                    tables.append(
                        TableSchema(
                            name=table_name,
                            columns=columns,
                            primary_keys=pk_column_names,
                            foreign_keys=foreign_keys,
                            row_count=row_count,
                            sample_rows=sample_rows,
                        )
                    )

                schema = DatabaseSchema(
                    dialect=self._connection_manager.sqlglot_dialect,
                    database_name=self._connection_manager.database_display_name,
                    tables=tables,
                    relationships=relationships,
                )
                self._cache[cache_key] = schema
                logger.info(
                    "Extracted schema for %s (%d tables, %d relationships).",
                    schema.database_name,
                    len(schema.tables),
                    len(schema.relationships),
                )
                return schema
        except SQLAlchemyError as exc:
            raise SchemaExtractionError(
                f"Failed to inspect database schema: {exc}",
                original_error=exc,
            ) from exc
        except Exception as exc:
            if isinstance(exc, SchemaExtractionError):
                raise
            raise SchemaExtractionError(
                f"Unexpected error extracting database schema: {exc}",
                original_error=exc,
            ) from exc

    def get_relationships(self, *, force_refresh: bool = False) -> list[TableRelationship]:
        """Return extracted table-to-table relationships for the active database."""
        return self.extract_schema(force_refresh=force_refresh).relationships

    def _get_unique_column_sets(
        self,
        inspector: Any,
        table_name: str,
        pk_cols_lower: set[str],
    ) -> set[frozenset[str]]:
        unique_sets: set[frozenset[str]] = set()
        if pk_cols_lower:
            unique_sets.add(frozenset(pk_cols_lower))
        try:
            for uc in inspector.get_unique_constraints(table_name):
                cols = uc.get("column_names") or []
                if cols:
                    unique_sets.add(frozenset(col.lower() for col in cols))
            for idx in inspector.get_indexes(table_name):
                if idx.get("unique") and idx.get("column_names"):
                    unique_sets.add(
                        frozenset(
                            col.lower()
                            for col in idx["column_names"]
                            if col is not None
                        )
                    )
        except SQLAlchemyError:
            pass
        return unique_sets

    def _fetch_row_count(self, conn: Any, quoted_table: str) -> int:
        try:
            count_val = conn.execute(
                text(f"SELECT COUNT(*) FROM {quoted_table}")
            ).scalar()
            return int(count_val or 0)
        except SQLAlchemyError:
            return 0

    def _fetch_sample_rows(self, conn: Any, quoted_table: str) -> list[dict[str, Any]]:
        if self._sample_rows_per_table <= 0:
            return []
        try:
            result = conn.execute(
                text(f"SELECT * FROM {quoted_table} LIMIT :lim"),
                {"lim": self._sample_rows_per_table},
            )
            keys = list(result.keys())
            rows = result.fetchall()
            return [
                {col: _serialize_cell(val) for col, val in zip(keys, row)}
                for row in rows
            ]
        except SQLAlchemyError:
            return []

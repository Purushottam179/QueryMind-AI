"""Tests for SQLAlchemy connectivity, auto-initialization, sample SQLite DB, and schema extraction."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import text

from database.connection_manager import DatabaseConnectionManager
from database.initializer import ensure_database_initialized
from database.sample_data import seed_sample_database
from services.schema_service import SchemaExtractionService
from utils.config import AppSettings
from utils.exceptions import DatabaseConnectionError
from utils.helpers import mask_database_url


def test_seed_sample_database_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "sample.db"
    first = seed_sample_database(db_path)
    second = seed_sample_database(db_path)
    assert first.exists()
    assert first == second


def test_ensure_database_initialized_runs_on_first_start(tmp_path: Path) -> None:
    db_file = tmp_path / "first_start.db"
    assert not db_file.exists()

    settings = AppSettings(
        database_url=f"sqlite:///{db_file.as_posix()}",
        auto_seed_sample_db=True,
    )
    seeded = ensure_database_initialized(settings)

    assert seeded == db_file
    assert db_file.exists()

    mgr = DatabaseConnectionManager(settings.database_url)
    try:
        schema = SchemaExtractionService(mgr).extract_schema()
        assert set(schema.table_names()) == {
            "customers",
            "orders",
            "products",
            "order_items",
        }
    finally:
        mgr.dispose()


def test_connection_manager_health_fk_pragma_and_read_only_protection(
    connection_manager: DatabaseConnectionManager,
) -> None:
    ok, msg = connection_manager.test_connection()
    assert ok is True
    assert "sqlite" in msg.lower()
    assert connection_manager.sqlglot_dialect == "sqlite"

    with connection_manager.get_connection() as conn:
        fk_enabled = conn.execute(text("PRAGMA foreign_keys")).scalar()
        assert fk_enabled == 1

    with pytest.raises(DatabaseConnectionError):
        with connection_manager.get_read_only_connection() as conn:
            conn.execute(text("DELETE FROM order_items"))


def test_connection_manager_switch_failure_preserves_existing(
    connection_manager: DatabaseConnectionManager,
) -> None:
    original_url = connection_manager.database_url
    with pytest.raises(DatabaseConnectionError):
        connection_manager.switch_database("invalid_dialect:///bad/path")

    assert connection_manager.database_url == original_url
    ok, _ = connection_manager.test_connection()
    assert ok is True


def test_mask_database_url_hides_password() -> None:
    masked = mask_database_url("postgresql+psycopg2://admin:supersecret@db.host:5432/prod")
    assert "supersecret" not in masked
    assert "***" in masked


def test_schema_extraction_identifies_tables_columns_types_keys_and_relationships(
    schema_service: SchemaExtractionService,
) -> None:
    schema = schema_service.extract_schema()
    assert set(schema.table_names()) == {
        "customers",
        "orders",
        "products",
        "order_items",
    }

    customers = schema.get_table("customers")
    orders = schema.get_table("orders")
    products = schema.get_table("products")
    order_items = schema.get_table("order_items")
    assert customers and orders and products and order_items

    # Exact column names & primary keys
    assert customers.column_names() == [
        "customer_id",
        "customer_name",
        "email",
        "city",
        "registration_date",
    ]
    assert customers.primary_keys == ["customer_id"]
    assert customers.columns[0].primary_key is True
    assert "INT" in customers.columns[0].data_type.upper()

    assert orders.column_names() == [
        "order_id",
        "customer_id",
        "order_date",
        "amount",
        "status",
    ]
    assert orders.primary_keys == ["order_id"]
    assert orders.row_count == 28
    amount_col = next(c for c in orders.columns if c.name == "amount")
    assert "USD" in amount_col.description

    assert products.column_names() == [
        "product_id",
        "product_name",
        "category",
        "price",
        "stock_quantity",
    ]
    assert products.primary_keys == ["product_id"]

    assert order_items.column_names() == [
        "item_id",
        "order_id",
        "product_id",
        "quantity",
        "unit_price",
    ]
    assert order_items.primary_keys == ["item_id"]

    # Foreign keys
    assert any(
        fk.constrained_columns == ["customer_id"] and fk.referred_table == "customers"
        for fk in orders.foreign_keys
    )
    assert {fk.referred_table for fk in order_items.foreign_keys} == {
        "orders",
        "products",
    }

    # Explicit table-to-table relationships
    assert len(schema.relationships) == 3
    join_conditions = {rel.join_condition for rel in schema.relationships}
    assert "orders.customer_id = customers.customer_id" in join_conditions
    assert "order_items.order_id = orders.order_id" in join_conditions
    assert "order_items.product_id = products.product_id" in join_conditions
    assert len(schema.get_relationships_for_table("orders")) == 2

    prompt_text = schema.to_prompt_context(include_samples=True)
    assert "TABLE orders" in prompt_text
    assert "FK (customer_id) -> customers(customer_id)" in prompt_text
    assert "RELATIONSHIPS:" in prompt_text

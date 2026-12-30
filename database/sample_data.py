"""Realistic sample SQLite retail database builder using SQLAlchemy Core."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import (
    Column,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    Table,
    Text,
    create_engine,
    event,
    inspect,
)

from utils.logger import get_logger

logger = get_logger(__name__)

_EXPECTED_SCHEMA: dict[str, set[str]] = {
    "customers": {
        "customer_id",
        "customer_name",
        "email",
        "city",
        "registration_date",
    },
    "orders": {
        "order_id",
        "customer_id",
        "order_date",
        "amount",
        "status",
    },
    "products": {
        "product_id",
        "product_name",
        "category",
        "price",
        "stock_quantity",
    },
    "order_items": {
        "item_id",
        "order_id",
        "product_id",
        "quantity",
        "unit_price",
    },
}


def build_sample_metadata() -> tuple[MetaData, dict[str, Table]]:
    """Define SQLAlchemy Core schema for customers, orders, products, and order_items."""
    metadata = MetaData()

    customers = Table(
        "customers",
        metadata,
        Column("customer_id", Integer, primary_key=True, autoincrement=False),
        Column("customer_name", Text, nullable=False),
        Column("email", Text, nullable=False, unique=True),
        Column("city", Text, nullable=False),
        Column("registration_date", Text, nullable=False),
    )

    orders = Table(
        "orders",
        metadata,
        Column("order_id", Integer, primary_key=True, autoincrement=False),
        Column(
            "customer_id",
            Integer,
            ForeignKey("customers.customer_id", name="fk_orders_customer_id"),
            nullable=False,
        ),
        Column("order_date", Text, nullable=False),
        Column("amount", Float, nullable=False),
        Column("status", Text, nullable=False),
    )

    products = Table(
        "products",
        metadata,
        Column("product_id", Integer, primary_key=True, autoincrement=False),
        Column("product_name", Text, nullable=False),
        Column("category", Text, nullable=False),
        Column("price", Float, nullable=False),
        Column("stock_quantity", Integer, nullable=False),
    )

    order_items = Table(
        "order_items",
        metadata,
        Column("item_id", Integer, primary_key=True, autoincrement=False),
        Column(
            "order_id",
            Integer,
            ForeignKey("orders.order_id", name="fk_order_items_order_id"),
            nullable=False,
        ),
        Column(
            "product_id",
            Integer,
            ForeignKey("products.product_id", name="fk_order_items_product_id"),
            nullable=False,
        ),
        Column("quantity", Integer, nullable=False),
        Column("unit_price", Float, nullable=False),
    )

    return metadata, {
        "customers": customers,
        "orders": orders,
        "products": products,
        "order_items": order_items,
    }


_CUSTOMERS: list[dict[str, Any]] = [
    {"customer_id": 1, "customer_name": "Aarav Mehta", "email": "aarav.mehta@example.com", "city": "New York", "registration_date": "2024-01-15"},
    {"customer_id": 2, "customer_name": "Sophia Chen", "email": "sophia.chen@example.com", "city": "San Francisco", "registration_date": "2024-02-20"},
    {"customer_id": 3, "customer_name": "Liam O'Connor", "email": "liam.oconnor@example.com", "city": "Boston", "registration_date": "2024-03-11"},
    {"customer_id": 4, "customer_name": "Maya Patel", "email": "maya.patel@example.com", "city": "Austin", "registration_date": "2024-05-04"},
    {"customer_id": 5, "customer_name": "Ethan Brooks", "email": "ethan.brooks@example.com", "city": "Seattle", "registration_date": "2024-06-18"},
    {"customer_id": 6, "customer_name": "Elena Rostova", "email": "elena.rostova@example.com", "city": "New York", "registration_date": "2024-07-09"},
    {"customer_id": 7, "customer_name": "Noah Kim", "email": "noah.kim@example.com", "city": "San Francisco", "registration_date": "2024-08-22"},
    {"customer_id": 8, "customer_name": "Priya Nair", "email": "priya.nair@example.com", "city": "Chicago", "registration_date": "2024-09-14"},
    {"customer_id": 9, "customer_name": "Lucas Meyer", "email": "lucas.meyer@example.com", "city": "Denver", "registration_date": "2024-10-03"},
    {"customer_id": 10, "customer_name": "Chloe Dubois", "email": "chloe.dubois@example.com", "city": "Boston", "registration_date": "2024-11-19"},
    {"customer_id": 11, "customer_name": "Daniel Foster", "email": "daniel.foster@example.com", "city": "Chicago", "registration_date": "2025-01-08"},
    {"customer_id": 12, "customer_name": "Hannah Wright", "email": "hannah.wright@example.com", "city": "Austin", "registration_date": "2025-02-12"},
]

_PRODUCTS: list[dict[str, Any]] = [
    {"product_id": 1, "product_name": "ProDock Thunderbolt Hub", "category": "Electronics", "price": 199.0, "stock_quantity": 45},
    {"product_id": 2, "product_name": "UltraView 27in 4K Monitor", "category": "Electronics", "price": 499.0, "stock_quantity": 28},
    {"product_id": 3, "product_name": "KeyMaster Mechanical Keyboard", "category": "Electronics", "price": 129.0, "stock_quantity": 64},
    {"product_id": 4, "product_name": "DataPulse Analytics Seat", "category": "Software", "price": 600.0, "stock_quantity": 150},
    {"product_id": 5, "product_name": "CloudVault Backup Pro", "category": "Software", "price": 240.0, "stock_quantity": 200},
    {"product_id": 6, "product_name": "ErgoLift Standing Desk", "category": "Office", "price": 450.0, "stock_quantity": 18},
    {"product_id": 7, "product_name": "AeroMesh Task Chair", "category": "Office", "price": 380.0, "stock_quantity": 22},
    {"product_id": 8, "product_name": "Precision Wireless Mouse", "category": "Accessories", "price": 59.0, "stock_quantity": 110},
    {"product_id": 9, "product_name": "NoiseCancel Studio Headset", "category": "Accessories", "price": 179.0, "stock_quantity": 52},
    {"product_id": 10, "product_name": "USB-C Travel Adapter", "category": "Accessories", "price": 39.0, "stock_quantity": 85},
]

# (order_id, customer_id, order_date, status, [(product_id, quantity, unit_price), ...])
_ORDER_SPECS: list[tuple[int, int, str, str, list[tuple[int, int, float]]]] = [
    (1, 1, "2025-10-03", "completed", [(2, 4, 499.0), (4, 3, 600.0)]),
    (2, 2, "2025-10-12", "completed", [(4, 5, 600.0), (1, 5, 199.0)]),
    (3, 5, "2025-10-19", "completed", [(3, 1, 129.0), (8, 2, 59.0)]),
    (4, 3, "2025-10-28", "cancelled", [(6, 2, 450.0)]),
    (5, 4, "2025-11-04", "completed", [(7, 3, 380.0), (9, 3, 179.0)]),
    (6, 6, "2025-11-11", "completed", [(4, 6, 600.0), (5, 6, 240.0)]),
    (7, 8, "2025-11-16", "refunded", [(2, 1, 499.0)]),
    (8, 7, "2025-11-24", "completed", [(1, 4, 199.0), (3, 4, 129.0)]),
    (9, 10, "2025-12-02", "completed", [(2, 6, 499.0), (6, 4, 450.0)]),
    (10, 9, "2025-12-09", "completed", [(5, 4, 240.0), (9, 2, 179.0)]),
    (11, 11, "2025-12-15", "cancelled", [(10, 2, 39.0)]),
    (12, 12, "2025-12-22", "completed", [(7, 2, 380.0), (8, 5, 59.0)]),
    (13, 1, "2026-01-08", "completed", [(4, 4, 600.0), (5, 4, 240.0)]),
    (14, 2, "2026-01-17", "completed", [(2, 5, 499.0), (7, 5, 380.0)]),
    (15, 3, "2026-01-25", "completed", [(1, 2, 199.0), (9, 2, 179.0)]),
    (16, 4, "2026-02-05", "refunded", [(6, 1, 450.0), (8, 2, 59.0)]),
    (17, 6, "2026-02-14", "completed", [(4, 8, 600.0)]),
    (18, 5, "2026-02-23", "completed", [(3, 2, 129.0), (8, 1, 59.0)]),
    (19, 10, "2026-03-04", "completed", [(6, 5, 450.0), (7, 5, 380.0)]),
    (20, 7, "2026-03-14", "completed", [(2, 3, 499.0), (1, 3, 199.0)]),
    (21, 9, "2026-03-21", "completed", [(5, 5, 240.0), (3, 3, 129.0)]),
    (22, 12, "2026-04-02", "completed", [(9, 4, 179.0), (1, 2, 199.0)]),
    (23, 8, "2026-04-11", "completed", [(3, 1, 129.0), (9, 1, 179.0)]),
    (24, 2, "2026-04-20", "completed", [(4, 10, 600.0), (2, 4, 499.0)]),
    (25, 1, "2026-05-06", "pending", [(7, 4, 380.0), (6, 2, 450.0)]),
    (26, 6, "2026-05-15", "completed", [(2, 4, 499.0), (9, 6, 179.0)]),
    (27, 4, "2026-05-25", "completed", [(5, 3, 240.0), (8, 4, 59.0)]),
    (28, 10, "2026-06-03", "pending", [(4, 7, 600.0), (1, 4, 199.0)]),
]


def _build_sqlite_engine(target: Path):
    db_url = f"sqlite:///{target.resolve().as_posix()}"
    engine = create_engine(db_url, future=True)

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_connection: Any, _: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys = ON")
        cursor.close()

    return engine


def _schema_matches(engine: Any) -> bool:
    inspector = inspect(engine)
    existing_tables = {
        name for name in inspector.get_table_names() if not name.startswith("sqlite_")
    }
    if existing_tables != set(_EXPECTED_SCHEMA.keys()):
        return False
    for table_name, expected_cols in _EXPECTED_SCHEMA.items():
        actual_cols = {col["name"] for col in inspector.get_columns(table_name)}
        if actual_cols != expected_cols:
            return False
    return True


def seed_sample_database(db_path: str | Path, *, force: bool = False) -> Path:
    """Create and seed the sample SQLite database idempotently via SQLAlchemy."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and not force:
        probe_engine = _build_sqlite_engine(target)
        try:
            if _schema_matches(probe_engine):
                return target
            logger.info("Existing sample DB schema at %s differs; recreating.", target)
        finally:
            probe_engine.dispose()

    if target.exists():
        target.unlink()

    metadata, tables = build_sample_metadata()
    engine = _build_sqlite_engine(target)
    try:
        metadata.create_all(engine)

        orders_payload: list[dict[str, Any]] = []
        items_payload: list[dict[str, Any]] = []
        next_item_id = 1

        for order_id, customer_id, order_date, status, line_specs in _ORDER_SPECS:
            total_amount = round(sum(qty * price for _, qty, price in line_specs), 2)
            orders_payload.append(
                {
                    "order_id": order_id,
                    "customer_id": customer_id,
                    "order_date": order_date,
                    "amount": total_amount,
                    "status": status,
                }
            )
            for product_id, qty, unit_price in line_specs:
                items_payload.append(
                    {
                        "item_id": next_item_id,
                        "order_id": order_id,
                        "product_id": product_id,
                        "quantity": qty,
                        "unit_price": unit_price,
                    }
                )
                next_item_id += 1

        with engine.begin() as conn:
            conn.execute(tables["customers"].insert(), _CUSTOMERS)
            conn.execute(tables["products"].insert(), _PRODUCTS)
            conn.execute(tables["orders"].insert(), orders_payload)
            conn.execute(tables["order_items"].insert(), items_payload)
    finally:
        engine.dispose()

    logger.info("Seeded sample SQLite database at %s", target)
    return target

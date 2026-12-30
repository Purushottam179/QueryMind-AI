"""Tests for SQLGlot AST parsing, security hardening, parameterization, and allowlists."""

from __future__ import annotations

from backend.models import DatabaseSchema
from backend.sql_validation_engine import SQLValidationEngine


def test_valid_join_query_passes_receives_limit_and_parameterizes_literals(
    extracted_schema: DatabaseSchema,
) -> None:
    validator = SQLValidationEngine(max_rows=250)
    sql = """
    SELECT c.city, SUM(o.amount) AS total_revenue
    FROM orders o
    JOIN customers c ON o.customer_id = c.customer_id
    WHERE o.status = 'completed' AND o.amount > 100
    GROUP BY c.city
    ORDER BY total_revenue DESC
    """
    result = validator.validate(sql, extracted_schema, dialect="sqlite")

    assert result.is_valid is True
    assert result.limit_applied == 250
    assert "LIMIT 250" in result.validated_sql.upper()
    assert set(result.referenced_tables) == {"orders", "customers"}
    assert ":p_1" in result.parameterized_sql
    assert ":p_2" in result.parameterized_sql
    assert result.bind_params == {"p_1": "completed", "p_2": 100}

    in_between_sql = """
    SELECT order_id, order_date, status
    FROM orders
    WHERE status IN ('completed', 'pending')
      AND order_date BETWEEN '2026-01-01' AND '2026-06-30'
    """
    in_res = validator.validate(in_between_sql, extracted_schema, dialect="sqlite")
    assert in_res.is_valid is True
    assert set(in_res.bind_params.values()) == {
        "completed",
        "pending",
        "2026-01-01",
        "2026-06-30",
    }


def test_valid_cte_query_passes_and_bad_cte_column_fails(
    extracted_schema: DatabaseSchema,
) -> None:
    validator = SQLValidationEngine(max_rows=100)
    good_sql = """
    WITH monthly AS (
        SELECT strftime('%Y-%m', order_date) AS order_month,
               SUM(amount) AS monthly_revenue
        FROM orders
        WHERE status = 'completed'
        GROUP BY strftime('%Y-%m', order_date)
    )
    SELECT order_month, monthly_revenue
    FROM monthly
    ORDER BY order_month
    """
    good_res = validator.validate(good_sql, extracted_schema, dialect="sqlite")
    assert good_res.is_valid is True
    assert "orders" in good_res.referenced_tables

    bad_cte_sql = """
    WITH bad_cte AS (
        SELECT nonexistent_col FROM orders
    )
    SELECT nonexistent_col FROM bad_cte
    """
    bad_res = validator.validate(bad_cte_sql, extracted_schema, dialect="sqlite")
    assert bad_res.is_valid is False
    assert any(issue.code == "UNKNOWN_COLUMN" for issue in bad_res.issues)


def test_single_row_aggregate_does_not_force_limit(
    extracted_schema: DatabaseSchema,
) -> None:
    validator = SQLValidationEngine(max_rows=1000)
    result = validator.validate(
        "SELECT COUNT(*) AS total_orders FROM orders",
        extracted_schema,
        dialect="sqlite",
    )
    assert result.is_valid is True
    assert result.limit_applied is None


def test_blocks_all_forbidden_ddl_dml_and_multi_statements(
    extracted_schema: DatabaseSchema,
) -> None:
    validator = SQLValidationEngine()

    for bad_sql in (
        "INSERT INTO orders (order_id, customer_id, order_date, amount, status) VALUES (999, 1, '2026-01-01', 10, 'pending')",
        "UPDATE orders SET amount = 0",
        "DELETE FROM customers WHERE customer_id = 1",
        "DROP TABLE orders",
        "ALTER TABLE orders ADD COLUMN notes TEXT",
        "CREATE TABLE evil (id INT)",
        "TRUNCATE TABLE orders",
        "PRAGMA table_info(orders)",
        "SELECT customer_id FROM customers; DROP TABLE customers;",
        "SELECT customer_id FROM customers; SELECT product_id FROM products;",
    ):
        res = validator.validate(bad_sql, extracted_schema, dialect="sqlite")
        assert res.is_valid is False, f"Expected rejection for: {bad_sql}"
        assert len(res.errors) >= 1


def test_blocks_sql_injection_tautology_system_tables_and_dangerous_functions(
    extracted_schema: DatabaseSchema,
) -> None:
    validator = SQLValidationEngine()

    tautology = validator.validate(
        "SELECT customer_name FROM customers WHERE city = 'Boston' OR 1 = 1",
        extracted_schema,
        dialect="sqlite",
    )
    assert tautology.is_valid is False
    assert any(issue.code == "SQL_INJECTION_TAUTOLOGY" for issue in tautology.issues)

    sys_tbl = validator.validate(
        "SELECT name FROM sqlite_master",
        extracted_schema,
        dialect="sqlite",
    )
    assert sys_tbl.is_valid is False
    assert any(issue.code == "SYSTEM_TABLE_ACCESS_FORBIDDEN" for issue in sys_tbl.issues)

    bad_func = validator.validate(
        "SELECT LOAD_EXTENSION('evil.so') FROM customers",
        extracted_schema,
        dialect="sqlite",
    )
    assert bad_func.is_valid is False
    assert any(issue.code == "DANGEROUS_FUNCTION_FORBIDDEN" for issue in bad_func.issues)


def test_restricts_access_to_approved_tables_allowlist(
    extracted_schema: DatabaseSchema,
) -> None:
    validator = SQLValidationEngine(approved_tables=["customers", "products"])

    allowed = validator.validate(
        "SELECT customer_name, city FROM customers",
        extracted_schema,
        dialect="sqlite",
    )
    assert allowed.is_valid is True

    restricted = validator.validate(
        "SELECT order_id, amount FROM orders",
        extracted_schema,
        dialect="sqlite",
    )
    assert restricted.is_valid is False
    assert any(issue.code == "UNAPPROVED_TABLE" for issue in restricted.issues)


def test_detects_unknown_table_and_unknown_column(
    extracted_schema: DatabaseSchema,
) -> None:
    validator = SQLValidationEngine()

    bad_table = validator.validate(
        "SELECT id FROM invoices", extracted_schema, dialect="sqlite"
    )
    assert bad_table.is_valid is False
    assert any(issue.code == "UNKNOWN_TABLE" for issue in bad_table.issues)

    bad_col = validator.validate(
        "SELECT o.imaginary_metric FROM orders o", extracted_schema, dialect="sqlite"
    )
    assert bad_col.is_valid is False
    assert any(issue.code == "UNKNOWN_COLUMN" for issue in bad_col.issues)


def test_clamps_excessive_limit_and_can_forbid_select_star(
    extracted_schema: DatabaseSchema,
) -> None:
    validator = SQLValidationEngine(max_rows=100, allow_select_star=False)
    res = validator.validate(
        "SELECT * FROM products LIMIT 5000",
        extracted_schema,
        dialect="sqlite",
    )
    assert res.is_valid is False
    assert any(issue.code == "SELECT_STAR_FORBIDDEN" for issue in res.issues)

    validator_allow_star = SQLValidationEngine(max_rows=100, allow_select_star=True)
    res_ok = validator_allow_star.validate(
        "SELECT product_name, price FROM products LIMIT 5000",
        extracted_schema,
        dialect="sqlite",
    )
    assert res_ok.is_valid is True
    assert res_ok.limit_applied == 100
    assert "LIMIT 100" in res_ok.validated_sql.upper()

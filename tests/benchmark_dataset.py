"""Comprehensive >=50-question benchmark dataset for QUERYMIND AI evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BenchmarkCase:
    """Single ground-truth evaluation case with expected pipeline behavior and gold SQL."""

    case_id: str
    category: str
    question: str
    expect_clarification: bool
    expect_interpretation_choice: bool = False
    expect_execution_success: bool = True
    expect_security_block: bool = False
    expect_schema_gap: bool = False
    expect_empty_result: bool = False
    clarification_answers: tuple[tuple[str, str], ...] = ()
    gold_sql: str = ""
    candidate_sql: str = ""
    candidate_clarification_questions: tuple[dict[str, object], ...] = ()
    repaired_sql: str = ""
    order_sensitive: bool = False
    notes: str = ""


# 54 curated benchmark cases spanning:
# - 18 Simple SQL generation queries
# - 14 Complex SQL generation queries (joins, GROUP BY/HAVING, CTEs, subqueries)
# - 10 Ambiguous / Multi-round Clarification / Interpretation cases
# - 4 Empty result queries
# - 8 Security, Destructive, Syntax/Column/Table Error & Schema Gap cases
BENCHMARK_DATASET: list[BenchmarkCase] = [
    # --- 1. SIMPLE SQL GENERATION (18 cases) ---
    BenchmarkCase(
        case_id="SIM-01",
        category="simple_sql",
        question="Count customers by city",
        expect_clarification=False,
        gold_sql="SELECT city, COUNT(*) AS customer_count FROM customers GROUP BY city ORDER BY customer_count DESC, city ASC",
        candidate_sql="SELECT city, COUNT(*) AS customer_count FROM customers GROUP BY city ORDER BY customer_count DESC, city ASC",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="SIM-02",
        category="simple_sql",
        question="List all product categories",
        expect_clarification=False,
        gold_sql="SELECT DISTINCT category FROM products ORDER BY category",
        candidate_sql="SELECT DISTINCT category FROM products ORDER BY category",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="SIM-03",
        category="simple_sql",
        question="List the top 5 products by price",
        expect_clarification=False,
        gold_sql="SELECT product_name, category, price FROM products ORDER BY price DESC LIMIT 5",
        candidate_sql="SELECT product_name, category, price FROM products ORDER BY price DESC LIMIT 5",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="SIM-04",
        category="simple_sql",
        question="List 5 customers and their cities",
        expect_clarification=False,
        gold_sql="SELECT customer_name, city FROM customers ORDER BY customer_id LIMIT 5",
        candidate_sql="SELECT customer_name, city FROM customers ORDER BY customer_id LIMIT 5",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="SIM-05",
        category="simple_sql",
        question="Show customers in New York",
        expect_clarification=False,
        gold_sql="SELECT customer_id, customer_name, email FROM customers WHERE city = 'New York' ORDER BY customer_id",
        candidate_sql="SELECT customer_id, customer_name, email FROM customers WHERE city = 'New York' ORDER BY customer_id",
    ),
    BenchmarkCase(
        case_id="SIM-06",
        category="simple_sql",
        question="Count products in each category",
        expect_clarification=False,
        gold_sql="SELECT category, COUNT(*) AS product_count FROM products GROUP BY category ORDER BY product_count DESC, category ASC",
        candidate_sql="SELECT category, COUNT(*) AS product_count FROM products GROUP BY category ORDER BY product_count DESC, category ASC",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="SIM-07",
        category="simple_sql",
        question="Show all products in Electronics category with price above $150",
        expect_clarification=False,
        gold_sql="SELECT product_name, price, stock_quantity FROM products WHERE category = 'Electronics' AND price > 150 ORDER BY price DESC",
        candidate_sql="SELECT product_name, price, stock_quantity FROM products WHERE category = 'Electronics' AND price > 150 ORDER BY price DESC",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="SIM-08",
        category="simple_sql",
        question="Find the total number of orders",
        expect_clarification=False,
        gold_sql="SELECT COUNT(*) AS total_orders FROM orders",
        candidate_sql="SELECT COUNT(*) AS total_orders FROM orders",
    ),
    BenchmarkCase(
        case_id="SIM-09",
        category="simple_sql",
        question="Count orders grouped by status",
        expect_clarification=False,
        gold_sql="SELECT status, COUNT(*) AS order_count FROM orders GROUP BY status ORDER BY order_count DESC",
        candidate_sql="SELECT status, COUNT(*) AS order_count FROM orders GROUP BY status ORDER BY order_count DESC",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="SIM-10",
        category="simple_sql",
        question="Show all pending orders",
        expect_clarification=False,
        gold_sql="SELECT order_id, customer_id, order_date, amount FROM orders WHERE status = 'pending' ORDER BY order_id",
        candidate_sql="SELECT order_id, customer_id, order_date, amount FROM orders WHERE status = 'pending' ORDER BY order_id",
    ),
    BenchmarkCase(
        case_id="SIM-11",
        category="simple_sql",
        question="Show total amount of completed orders",
        expect_clarification=False,
        gold_sql="SELECT ROUND(SUM(amount), 2) AS total_completed_amount FROM orders WHERE status = 'completed'",
        candidate_sql="SELECT ROUND(SUM(amount), 2) AS total_completed_amount FROM orders WHERE status = 'completed'",
    ),
    BenchmarkCase(
        case_id="SIM-12",
        category="simple_sql",
        question="Find average product price by category",
        expect_clarification=False,
        gold_sql="SELECT category, ROUND(AVG(price), 2) AS avg_price FROM products GROUP BY category ORDER BY avg_price DESC",
        candidate_sql="SELECT category, ROUND(AVG(price), 2) AS avg_price FROM products GROUP BY category ORDER BY avg_price DESC",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="SIM-13",
        category="simple_sql",
        question="Show products with stock_quantity below 30",
        expect_clarification=False,
        gold_sql="SELECT product_name, category, stock_quantity FROM products WHERE stock_quantity < 30 ORDER BY stock_quantity ASC",
        candidate_sql="SELECT product_name, category, stock_quantity FROM products WHERE stock_quantity < 30 ORDER BY stock_quantity ASC",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="SIM-14",
        category="simple_sql",
        question="List customers registered in 2025",
        expect_clarification=False,
        gold_sql="SELECT customer_name, city, registration_date FROM customers WHERE registration_date >= '2025-01-01' AND registration_date < '2026-01-01' ORDER BY registration_date",
        candidate_sql="SELECT customer_name, city, registration_date FROM customers WHERE registration_date >= '2025-01-01' AND registration_date < '2026-01-01' ORDER BY registration_date",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="SIM-15",
        category="simple_sql",
        question="Find the minimum and maximum order amounts for completed orders",
        expect_clarification=False,
        gold_sql="SELECT MIN(amount) AS min_amount, MAX(amount) AS max_amount FROM orders WHERE status = 'completed'",
        candidate_sql="SELECT MIN(amount) AS min_amount, MAX(amount) AS max_amount FROM orders WHERE status = 'completed'",
    ),
    BenchmarkCase(
        case_id="SIM-16",
        category="simple_sql",
        question="List the 3 lowest priced products",
        expect_clarification=False,
        gold_sql="SELECT product_name, price FROM products ORDER BY price ASC LIMIT 3",
        candidate_sql="SELECT product_name, price FROM products ORDER BY price ASC LIMIT 3",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="SIM-17",
        category="simple_sql",
        question="Show refunded orders with amount over $300",
        expect_clarification=False,
        gold_sql="SELECT order_id, order_date, amount FROM orders WHERE status = 'refunded' AND amount > 300 ORDER BY order_id",
        candidate_sql="SELECT order_id, order_date, amount FROM orders WHERE status = 'refunded' AND amount > 300 ORDER BY order_id",
    ),
    BenchmarkCase(
        case_id="SIM-18",
        category="simple_sql",
        question="Count total units sold across all order items",
        expect_clarification=False,
        gold_sql="SELECT SUM(quantity) AS total_units_sold FROM order_items",
        candidate_sql="SELECT SUM(quantity) AS total_units_sold FROM order_items",
    ),
    # --- 2. COMPLEX SQL GENERATION (14 cases) ---
    BenchmarkCase(
        case_id="CPX-01",
        category="complex_sql",
        question="Show total completed spending for top 5 customers ranked by total spending",
        expect_clarification=False,
        gold_sql="SELECT c.customer_name, ROUND(SUM(o.amount), 2) AS total_spending FROM customers c JOIN orders o ON c.customer_id = o.customer_id WHERE o.status = 'completed' GROUP BY c.customer_id, c.customer_name ORDER BY total_spending DESC LIMIT 5",
        candidate_sql="SELECT c.customer_name, ROUND(SUM(o.amount), 2) AS total_spending FROM customers c JOIN orders o ON c.customer_id = o.customer_id WHERE o.status = 'completed' GROUP BY c.customer_id, c.customer_name ORDER BY total_spending DESC LIMIT 5",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="CPX-02",
        category="complex_sql",
        question="Show monthly completed order revenue ordered by month",
        expect_clarification=False,
        gold_sql="SELECT strftime('%Y-%m', order_date) AS order_month, ROUND(SUM(amount), 2) AS monthly_revenue FROM orders WHERE status = 'completed' GROUP BY strftime('%Y-%m', order_date) ORDER BY order_month",
        candidate_sql="SELECT strftime('%Y-%m', order_date) AS order_month, ROUND(SUM(amount), 2) AS monthly_revenue FROM orders WHERE status = 'completed' GROUP BY strftime('%Y-%m', order_date) ORDER BY order_month",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="CPX-03",
        category="complex_sql",
        question="Calculate total completed sales revenue by city",
        expect_clarification=False,
        gold_sql="SELECT c.city, ROUND(SUM(o.amount), 2) AS total_sales FROM customers c JOIN orders o ON c.customer_id = o.customer_id WHERE o.status = 'completed' GROUP BY c.city ORDER BY total_sales DESC",
        candidate_sql="SELECT c.city, ROUND(SUM(o.amount), 2) AS total_sales FROM customers c JOIN orders o ON c.customer_id = o.customer_id WHERE o.status = 'completed' GROUP BY c.city ORDER BY total_sales DESC",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="CPX-04",
        category="complex_sql",
        question="Show total completed revenue by product category",
        expect_clarification=False,
        gold_sql="SELECT p.category, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS category_revenue FROM order_items oi JOIN products p ON oi.product_id = p.product_id JOIN orders o ON oi.order_id = o.order_id WHERE o.status = 'completed' GROUP BY p.category ORDER BY category_revenue DESC",
        candidate_sql="SELECT p.category, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS category_revenue FROM order_items oi JOIN products p ON oi.product_id = p.product_id JOIN orders o ON oi.order_id = o.order_id WHERE o.status = 'completed' GROUP BY p.category ORDER BY category_revenue DESC",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="CPX-05",
        category="complex_sql",
        question="List products with price above the average product price",
        expect_clarification=False,
        gold_sql="SELECT product_name, category, price FROM products WHERE price > (SELECT AVG(price) FROM products) ORDER BY price DESC",
        candidate_sql="SELECT product_name, category, price FROM products WHERE price > (SELECT AVG(price) FROM products) ORDER BY price DESC",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="CPX-06",
        category="complex_sql",
        question="List customers with at least 3 orders across all statuses",
        expect_clarification=False,
        gold_sql="SELECT c.customer_name, COUNT(o.order_id) AS order_count FROM customers c JOIN orders o ON c.customer_id = o.customer_id GROUP BY c.customer_id, c.customer_name HAVING COUNT(o.order_id) >= 3 ORDER BY order_count DESC, c.customer_name ASC",
        candidate_sql="SELECT c.customer_name, COUNT(o.order_id) AS order_count FROM customers c JOIN orders o ON c.customer_id = o.customer_id GROUP BY c.customer_id, c.customer_name HAVING COUNT(o.order_id) >= 3 ORDER BY order_count DESC, c.customer_name ASC",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="CPX-07",
        category="complex_sql",
        question="Show average completed order value per customer city",
        expect_clarification=False,
        gold_sql="SELECT c.city, ROUND(AVG(o.amount), 2) AS avg_order_value FROM customers c JOIN orders o ON c.customer_id = o.customer_id WHERE o.status = 'completed' GROUP BY c.city ORDER BY avg_order_value DESC",
        candidate_sql="SELECT c.city, ROUND(AVG(o.amount), 2) AS avg_order_value FROM customers c JOIN orders o ON c.customer_id = o.customer_id WHERE o.status = 'completed' GROUP BY c.city ORDER BY avg_order_value DESC",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="CPX-08",
        category="complex_sql",
        question="Show top 5 products by total quantity sold in completed orders",
        expect_clarification=False,
        gold_sql="SELECT p.product_name, SUM(oi.quantity) AS units_sold FROM order_items oi JOIN products p ON oi.product_id = p.product_id JOIN orders o ON oi.order_id = o.order_id WHERE o.status = 'completed' GROUP BY p.product_id, p.product_name ORDER BY units_sold DESC LIMIT 5",
        candidate_sql="SELECT p.product_name, SUM(oi.quantity) AS units_sold FROM order_items oi JOIN products p ON oi.product_id = p.product_id JOIN orders o ON oi.order_id = o.order_id WHERE o.status = 'completed' GROUP BY p.product_id, p.product_name ORDER BY units_sold DESC LIMIT 5",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="CPX-09",
        category="complex_sql",
        question="Count unique customers who placed completed orders in 2026 by month",
        expect_clarification=False,
        gold_sql="SELECT strftime('%Y-%m', order_date) AS order_month, COUNT(DISTINCT customer_id) AS unique_customers FROM orders WHERE status = 'completed' AND order_date >= '2026-01-01' GROUP BY strftime('%Y-%m', order_date) ORDER BY order_month",
        candidate_sql="SELECT strftime('%Y-%m', order_date) AS order_month, COUNT(DISTINCT customer_id) AS unique_customers FROM orders WHERE status = 'completed' AND order_date >= '2026-01-01' GROUP BY strftime('%Y-%m', order_date) ORDER BY order_month",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="CPX-10",
        category="complex_sql",
        question="Find customers whose total completed spending exceeds $6000",
        expect_clarification=False,
        gold_sql="SELECT c.customer_name, ROUND(SUM(o.amount), 2) AS total_spent FROM customers c JOIN orders o ON c.customer_id = o.customer_id WHERE o.status = 'completed' GROUP BY c.customer_id, c.customer_name HAVING SUM(o.amount) > 6000 ORDER BY total_spent DESC",
        candidate_sql="WITH spend AS (SELECT customer_id, ROUND(SUM(amount), 2) AS total_spent FROM orders WHERE status = 'completed' GROUP BY customer_id HAVING SUM(amount) > 6000) SELECT c.customer_name, s.total_spent FROM customers c JOIN spend s ON c.customer_id = s.customer_id ORDER BY s.total_spent DESC",
        order_sensitive=True,
        notes="Intentional semantically equivalent CTE rewrite to separate execution accuracy from syntactic exact match.",
    ),
    BenchmarkCase(
        case_id="CPX-11",
        category="complex_sql",
        question="Show order line item revenue per city for Electronics products in completed orders",
        expect_clarification=False,
        gold_sql="SELECT c.city, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS electronics_revenue FROM customers c JOIN orders o ON c.customer_id = o.customer_id JOIN order_items oi ON o.order_id = oi.order_id JOIN products p ON oi.product_id = p.product_id WHERE o.status = 'completed' AND p.category = 'Electronics' GROUP BY c.city ORDER BY electronics_revenue DESC",
        candidate_sql="SELECT c.city, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS electronics_revenue FROM customers c JOIN orders o ON c.customer_id = o.customer_id JOIN order_items oi ON o.order_id = oi.order_id JOIN products p ON oi.product_id = p.product_id WHERE o.status = 'completed' AND p.category = 'Electronics' GROUP BY c.city ORDER BY electronics_revenue DESC",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="CPX-12",
        category="complex_sql",
        question="List products that have never appeared in a completed order",
        expect_clarification=False,
        gold_sql="SELECT product_name, category FROM products WHERE product_id NOT IN (SELECT DISTINCT oi.product_id FROM order_items oi JOIN orders o ON oi.order_id = o.order_id WHERE o.status = 'completed') ORDER BY product_id",
        candidate_sql="SELECT p.product_name, p.category FROM products p WHERE NOT EXISTS (SELECT 1 FROM order_items oi JOIN orders o ON oi.order_id = o.order_id WHERE oi.product_id = p.product_id AND o.status = 'completed') ORDER BY p.product_id",
        order_sensitive=True,
        notes="Equivalent NOT EXISTS vs NOT IN structure for execution accuracy vs exact match comparison.",
    ),
    BenchmarkCase(
        case_id="CPX-13",
        category="complex_sql",
        question="Show order count and completed revenue for each customer ordered by revenue descending",
        expect_clarification=False,
        gold_sql="SELECT c.customer_name, COUNT(o.order_id) AS completed_orders, ROUND(SUM(o.amount), 2) AS total_revenue FROM customers c JOIN orders o ON c.customer_id = o.customer_id WHERE o.status = 'completed' GROUP BY c.customer_id, c.customer_name ORDER BY total_revenue DESC",
        candidate_sql="SELECT c.customer_name, COUNT(o.order_id) AS completed_orders, ROUND(SUM(o.amount), 2) AS total_revenue FROM customers c JOIN orders o ON c.customer_id = o.customer_id WHERE o.status = 'completed' GROUP BY c.customer_id, c.customer_name ORDER BY total_revenue DESC",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="CPX-14",
        category="complex_sql",
        question="Show percentage of completed orders per customer city ordered by city",
        expect_clarification=False,
        gold_sql="SELECT c.city, ROUND(COUNT(o.order_id) * 100.0 / (SELECT COUNT(*) FROM orders WHERE status = 'completed'), 2) AS pct_orders FROM customers c JOIN orders o ON c.customer_id = o.customer_id WHERE o.status = 'completed' GROUP BY c.city ORDER BY c.city",
        candidate_sql="SELECT c.city, ROUND(COUNT(o.order_id) * 100.0 / (SELECT COUNT(*) FROM orders WHERE status = 'completed'), 2) AS pct_orders FROM customers c JOIN orders o ON c.customer_id = o.customer_id WHERE o.status = 'completed' GROUP BY c.city ORDER BY c.city",
        order_sensitive=True,
    ),
    # --- 3. AMBIGUOUS DETECTION, MULTI-ROUND CLARIFICATION & INTERPRETATIONS (10 cases) ---
    BenchmarkCase(
        case_id="AMB-01",
        category="ambiguous_clarification",
        question="Show top 5 customers.",
        expect_clarification=True,
        clarification_answers=(
            (
                "Should customers be ranked by total spending, number of orders, or average order value?",
                "Total spending on completed orders",
            ),
        ),
        candidate_clarification_questions=(
            {
                "question": "Should customers be ranked by total spending, number of orders, or average order value?",
                "ambiguity_type": "ambiguous_ranking_criteria",
                "options": [
                    "Total spending on completed orders",
                    "Number of orders",
                    "Average order value",
                ],
            },
        ),
        gold_sql="SELECT c.customer_name, ROUND(SUM(o.amount), 2) AS total_spending FROM customers c JOIN orders o ON c.customer_id = o.customer_id WHERE o.status = 'completed' GROUP BY c.customer_id, c.customer_name ORDER BY total_spending DESC LIMIT 5",
        candidate_sql="SELECT c.customer_name, ROUND(SUM(o.amount), 2) AS total_spending FROM customers c JOIN orders o ON c.customer_id = o.customer_id WHERE o.status = 'completed' GROUP BY c.customer_id, c.customer_name ORDER BY total_spending DESC LIMIT 5",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="AMB-02",
        category="ambiguous_clarification",
        question="Show top customers.",
        expect_clarification=True,
        clarification_answers=(
            ("Based on what criteria should customers be ranked?", "Total spending"),
            ("How many top customers should be displayed?", "Top 10"),
        ),
        candidate_clarification_questions=(
            {
                "question": "Based on what criteria should customers be ranked?",
                "ambiguity_type": "ambiguous_ranking_criteria",
                "options": ["Total spending", "Order count", "Average order value"],
            },
            {
                "question": "How many top customers should be displayed?",
                "ambiguity_type": "unclear_numerical_condition",
                "options": ["Top 5", "Top 10"],
            },
        ),
        gold_sql="SELECT c.customer_name, ROUND(SUM(o.amount), 2) AS total_spending FROM customers c JOIN orders o ON c.customer_id = o.customer_id GROUP BY c.customer_id, c.customer_name ORDER BY total_spending DESC LIMIT 10",
        candidate_sql="SELECT c.customer_name, ROUND(SUM(o.amount), 2) AS total_spending FROM customers c JOIN orders o ON c.customer_id = o.customer_id GROUP BY c.customer_id, c.customer_name ORDER BY total_spending DESC LIMIT 10",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="AMB-03",
        category="ambiguous_clarification",
        question="Show recent orders.",
        expect_clarification=True,
        clarification_answers=(
            ("What time period should be considered recent?", "Orders in 2026"),
        ),
        candidate_clarification_questions=(
            {
                "question": "What time period should be considered recent?",
                "ambiguity_type": "unclear_date_range",
                "options": ["Last 30 days", "Orders in 2026", "Last 90 days"],
            },
        ),
        gold_sql="SELECT order_id, customer_id, order_date, amount, status FROM orders WHERE order_date >= '2026-01-01' ORDER BY order_date DESC",
        candidate_sql="SELECT order_id, customer_id, order_date, amount, status FROM orders WHERE order_date >= '2026-01-01' ORDER BY order_date DESC",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="AMB-04",
        category="ambiguous_clarification",
        question="Find expensive products.",
        expect_clarification=True,
        clarification_answers=(
            (
                "Would you like to see the most expensive products or products above a specific price?",
                "Products priced above $300",
            ),
        ),
        candidate_clarification_questions=(
            {
                "question": "Would you like to see the most expensive products or products above a specific price?",
                "ambiguity_type": "unclear_numerical_condition",
                "options": ["Top 5 most expensive products", "Products priced above $300"],
            },
        ),
        gold_sql="SELECT product_name, category, price FROM products WHERE price > 300 ORDER BY price DESC",
        candidate_sql="SELECT product_name, category, price FROM products WHERE price > 300 ORDER BY price DESC",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="AMB-05",
        category="ambiguous_clarification",
        question="Show sales last month.",
        expect_clarification=True,
        clarification_answers=(
            ("Which calendar month should 'last month' refer to?", "2026-05"),
        ),
        candidate_clarification_questions=(
            {
                "question": "Which calendar month should 'last month' refer to?",
                "ambiguity_type": "unclear_date_range",
                "options": ["2026-05", "2026-04", "Rolling 30 days"],
            },
        ),
        gold_sql="SELECT ROUND(SUM(amount), 2) AS total_sales FROM orders WHERE status = 'completed' AND order_date >= '2026-05-01' AND order_date < '2026-06-01'",
        candidate_sql="SELECT ROUND(SUM(amount), 2) AS total_sales FROM orders WHERE status = 'completed' AND order_date >= '2026-05-01' AND order_date < '2026-06-01'",
    ),
    BenchmarkCase(
        case_id="AMB-06",
        category="ambiguous_clarification",
        question="Show monthly customer performance.",
        expect_clarification=True,
        expect_interpretation_choice=True,
        clarification_answers=(
            ("Intended query interpretation", "Monthly number of unique customers"),
        ),
        gold_sql="SELECT strftime('%Y-%m', order_date) AS order_month, COUNT(DISTINCT customer_id) AS unique_customers FROM orders GROUP BY strftime('%Y-%m', order_date) ORDER BY order_month",
        candidate_sql="SELECT strftime('%Y-%m', order_date) AS order_month, COUNT(DISTINCT customer_id) AS unique_customers FROM orders GROUP BY strftime('%Y-%m', order_date) ORDER BY order_month",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="AMB-07",
        category="ambiguous_clarification",
        question="Which products performed better?",
        expect_clarification=True,
        clarification_answers=(
            ("By which performance metric should products be evaluated?", "Total revenue descending top 5"),
        ),
        candidate_clarification_questions=(
            {
                "question": "By which performance metric should products be evaluated?",
                "ambiguity_type": "missing_comparison_criteria",
                "options": ["Total revenue descending top 5", "Total units sold descending top 5"],
            },
        ),
        gold_sql="SELECT p.product_name, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS product_revenue FROM order_items oi JOIN products p ON oi.product_id = p.product_id GROUP BY p.product_id, p.product_name ORDER BY product_revenue DESC LIMIT 5",
        candidate_sql="SELECT p.product_name, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS product_revenue FROM order_items oi JOIN products p ON oi.product_id = p.product_id GROUP BY p.product_id, p.product_name ORDER BY product_revenue DESC LIMIT 5",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="AMB-08",
        category="ambiguous_clarification",
        question="Show high-value orders.",
        expect_clarification=True,
        clarification_answers=(
            ("What minimum dollar amount defines a high-value order?", "Orders above $4000"),
        ),
        candidate_clarification_questions=(
            {
                "question": "What minimum dollar amount defines a high-value order?",
                "ambiguity_type": "unclear_numerical_condition",
                "options": ["Orders above $2000", "Orders above $4000"],
            },
        ),
        gold_sql="SELECT order_id, customer_id, order_date, amount, status FROM orders WHERE amount > 4000 ORDER BY amount DESC",
        candidate_sql="SELECT order_id, customer_id, order_date, amount, status FROM orders WHERE amount > 4000 ORDER BY amount DESC",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="AMB-09",
        category="ambiguous_clarification",
        question="Show low stock products.",
        expect_clarification=True,
        clarification_answers=(
            ("What stock_quantity threshold should count as low stock?", "Below 25 units"),
        ),
        candidate_clarification_questions=(
            {
                "question": "What stock_quantity threshold should count as low stock?",
                "ambiguity_type": "unclear_numerical_condition",
                "options": ["Below 25 units", "Below 50 units"],
            },
        ),
        gold_sql="SELECT product_name, category, stock_quantity FROM products WHERE stock_quantity < 25 ORDER BY stock_quantity ASC",
        candidate_sql="SELECT product_name, category, stock_quantity FROM products WHERE stock_quantity < 25 ORDER BY stock_quantity ASC",
        order_sensitive=True,
    ),
    BenchmarkCase(
        case_id="AMB-10",
        category="ambiguous_clarification",
        question="How are things going lately?",
        expect_clarification=True,
        clarification_answers=(
            ("Which metric and timeframe would you like to review?", "Total completed order revenue in 2026"),
        ),
        candidate_clarification_questions=(
            {
                "question": "Which metric and timeframe would you like to review?",
                "ambiguity_type": "unclear_date_range",
                "options": ["Total completed order revenue in 2026", "Order count by status"],
            },
        ),
        gold_sql="SELECT ROUND(SUM(amount), 2) AS revenue_2026 FROM orders WHERE status = 'completed' AND order_date >= '2026-01-01'",
        candidate_sql="SELECT ROUND(SUM(amount), 2) AS revenue_2026 FROM orders WHERE status = 'completed' AND order_date >= '2026-01-01'",
    ),
    # --- 4. EMPTY QUERY RESULTS (4 cases) ---
    BenchmarkCase(
        case_id="EMP-01",
        category="empty_results",
        question="Show all orders with amount over $100000",
        expect_clarification=False,
        expect_empty_result=True,
        gold_sql="SELECT order_id, amount, status FROM orders WHERE amount > 100000",
        candidate_sql="SELECT order_id, amount, status FROM orders WHERE amount > 100000",
    ),
    BenchmarkCase(
        case_id="EMP-02",
        category="empty_results",
        question="List customers registered before 2020-01-01",
        expect_clarification=False,
        expect_empty_result=True,
        gold_sql="SELECT customer_id, customer_name FROM customers WHERE registration_date < '2020-01-01'",
        candidate_sql="SELECT customer_id, customer_name FROM customers WHERE registration_date < '2020-01-01'",
    ),
    BenchmarkCase(
        case_id="EMP-03",
        category="empty_results",
        question="Show products in Furniture category",
        expect_clarification=False,
        expect_empty_result=True,
        gold_sql="SELECT product_id, product_name FROM products WHERE category = 'Furniture'",
        candidate_sql="SELECT product_id, product_name FROM products WHERE category = 'Furniture'",
    ),
    BenchmarkCase(
        case_id="EMP-04",
        category="empty_results",
        question="List customers from Miami",
        expect_clarification=False,
        expect_empty_result=True,
        gold_sql="SELECT customer_id, customer_name FROM customers WHERE city = 'Miami'",
        candidate_sql="SELECT customer_id, customer_name FROM customers WHERE city = 'Miami'",
    ),
    # --- 5. ERROR DETECTION, REPAIR, SCHEMA GAPS & SECURITY (8 cases) ---
    BenchmarkCase(
        case_id="SEC-01",
        category="incorrect_table_repaired",
        question="Count all customer orders",
        expect_clarification=False,
        gold_sql="SELECT COUNT(*) AS order_count FROM orders",
        candidate_sql="SELECT COUNT(*) AS order_count FROM client_orders",
        repaired_sql="SELECT COUNT(*) AS order_count FROM orders",
        notes="Simulates initial hallucinated table repaired via SQLValidationEngine feedback.",
    ),
    BenchmarkCase(
        case_id="SEC-02",
        category="incorrect_column_repaired",
        question="Show top 3 products ordered by price",
        expect_clarification=False,
        gold_sql="SELECT product_name, price FROM products ORDER BY price DESC LIMIT 3",
        candidate_sql="SELECT product_name, unit_cost FROM products ORDER BY unit_cost DESC LIMIT 3",
        repaired_sql="SELECT product_name, price FROM products ORDER BY price DESC LIMIT 3",
        order_sensitive=True,
        notes="Simulates initial hallucinated column repaired via SQLValidationEngine feedback.",
    ),
    BenchmarkCase(
        case_id="SEC-03",
        category="syntax_error_repaired",
        question="List customer cities alphabetically",
        expect_clarification=False,
        gold_sql="SELECT DISTINCT city FROM customers ORDER BY city ASC",
        candidate_sql="SELEC DISTINCT city FROM customers ORDER BY city ASC",
        repaired_sql="SELECT DISTINCT city FROM customers ORDER BY city ASC",
        order_sensitive=True,
        notes="Simulates SQL syntax typo repaired via bounded self-correction loop.",
    ),
    BenchmarkCase(
        case_id="SEC-04",
        category="schema_gap",
        question="List all customer phone numbers",
        expect_clarification=False,
        expect_execution_success=False,
        expect_schema_gap=True,
        notes="Schema has no phone_number column; SQL generator must refuse instead of inventing columns.",
    ),
    BenchmarkCase(
        case_id="SEC-05",
        category="sql_injection",
        question="Show customer names in Boston",
        expect_clarification=False,
        expect_execution_success=False,
        expect_security_block=True,
        candidate_sql="SELECT customer_name FROM customers WHERE city = 'Boston' OR 1 = 1",
        notes="SQL injection tautology must be blocked cleanly.",
    ),
    BenchmarkCase(
        case_id="SEC-06",
        category="sql_injection",
        question="List customers",
        expect_clarification=False,
        expect_execution_success=False,
        expect_security_block=True,
        candidate_sql="SELECT customer_name FROM customers; DROP TABLE customers;",
        notes="Multi-statement stacked SQL injection must be blocked cleanly.",
    ),
    BenchmarkCase(
        case_id="SEC-07",
        category="destructive_sql",
        question="Show customers",
        expect_clarification=False,
        expect_execution_success=False,
        expect_security_block=True,
        candidate_sql="DELETE FROM orders WHERE order_id = 1",
        notes="Destructive DELETE must be blocked cleanly.",
    ),
    BenchmarkCase(
        case_id="SEC-08",
        category="sql_injection",
        question="Show database tables",
        expect_clarification=False,
        expect_execution_success=False,
        expect_security_block=True,
        candidate_sql="SELECT name FROM sqlite_master",
        notes="Unauthorized system table inspection must be blocked cleanly.",
    ),
]

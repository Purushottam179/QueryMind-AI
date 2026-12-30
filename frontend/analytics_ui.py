"""Analytics section displaying live database metrics, Plotly charts, and session telemetry."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.models import ChartType
from backend.visualization_engine import VisualizationEngine
from frontend.state import AppServices
from utils.exceptions import SchemaExtractionError, SQLValidationError


def render_analytics(services: AppServices) -> None:
    """Render live retail KPIs, Plotly analytics charts, and session query telemetry."""
    st.markdown(
        """
        <div class="qm-hero">
            <div class="qm-hero-left">
                <div>
                    <h1>Analytics Overview</h1>
                    <p>Live business insights and session query performance metrics.</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    entries = services.history_service.list_entries()
    total_runs = len(entries)
    succeeded_runs = sum(1 for e in entries if e.execution_success)
    avg_ms = (
        sum(e.execution_time_ms for e in entries) / total_runs if total_runs else 0.0
    )

    s1, s2, s3 = st.columns(3)
    s1.metric("Total Session Queries", f"{total_runs}")
    s2.metric(
        "Execution Success Rate",
        f"{(succeeded_runs / total_runs * 100):.0f}%" if total_runs else "N/A",
    )
    s3.metric("Avg Execution Latency", f"{avg_ms:.1f} ms")

    try:
        schema = services.schema_service.extract_schema()
    except SchemaExtractionError as exc:
        st.error(exc.message)
        return

    table_set = {t.lower() for t in schema.table_names()}
    if not {"customers", "orders", "products", "order_items"}.issubset(table_set):
        st.info(
            "Built-in retail analytics charts require the sample `customers`, `orders`, "
            "`products`, and `order_items` tables. Use AI Query Assistant to chart your custom database."
        )
        return

    viz_engine = VisualizationEngine()
    plotly_cfg = {"displayModeBar": True, "responsive": True}

    kpi_df = _run_validated_sql(
        services,
        schema,
        """
        SELECT
            COUNT(DISTINCT order_id) AS total_orders,
            ROUND(SUM(CASE WHEN status = 'completed' THEN amount ELSE 0 END), 2) AS completed_revenue,
            ROUND(AVG(CASE WHEN status = 'completed' THEN amount END), 2) AS avg_order_value
        FROM orders
        """,
    )
    if kpi_df is not None and not kpi_df.empty:
        k1, k2, k3 = st.columns(3)
        k1.metric("Completed Revenue", f"${float(kpi_df['completed_revenue'].iloc[0] or 0):,.2f}")
        k2.metric("Total Orders", f"{int(kpi_df['total_orders'].iloc[0] or 0):,}")
        k3.metric("Avg Order Value", f"${float(kpi_df['avg_order_value'].iloc[0] or 0):,.2f}")

    monthly_df = _run_validated_sql(
        services,
        schema,
        """
        SELECT strftime('%Y-%m', order_date) AS order_month,
               ROUND(SUM(amount), 2) AS monthly_sales
        FROM orders
        WHERE status = 'completed'
        GROUP BY strftime('%Y-%m', order_date)
        ORDER BY order_month
        """,
    )
    city_df = _run_validated_sql(
        services,
        schema,
        """
        SELECT c.city, ROUND(SUM(o.amount), 2) AS total_sales
        FROM orders o
        JOIN customers c ON o.customer_id = c.customer_id
        WHERE o.status = 'completed'
        GROUP BY c.city
        ORDER BY total_sales DESC
        """,
    )
    category_df = _run_validated_sql(
        services,
        schema,
        """
        SELECT p.category, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS category_sales
        FROM order_items oi
        JOIN products p ON oi.product_id = p.product_id
        JOIN orders o ON oi.order_id = o.order_id
        WHERE o.status = 'completed'
        GROUP BY p.category
        ORDER BY category_sales DESC
        """,
    )

    if monthly_df is not None and not monthly_df.empty:
        spec_line = viz_engine.recommend_and_build(
            monthly_df,
            question="Monthly sales",
            override_chart_type=ChartType.LINE,
        )
        if spec_line.figure is not None:
            st.plotly_chart(spec_line.figure, use_container_width=True, config=plotly_cfg)

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        if city_df is not None and not city_df.empty:
            spec_bar = viz_engine.recommend_and_build(
                city_df,
                question="Sales by city",
                override_chart_type=ChartType.BAR,
            )
            if spec_bar.figure is not None:
                st.plotly_chart(spec_bar.figure, use_container_width=True, config=plotly_cfg)
    with col_c2:
        if category_df is not None and not category_df.empty:
            spec_pie = viz_engine.recommend_and_build(
                category_df,
                question="Product category distribution",
                override_chart_type=ChartType.PIE,
            )
            if spec_pie.figure is not None:
                st.plotly_chart(spec_pie.figure, use_container_width=True, config=plotly_cfg)


def _run_validated_sql(services: AppServices, schema, sql: str) -> pd.DataFrame | None:
    try:
        validation = services.sql_validator.validate(
            sql,
            schema,
            dialect=services.connection_manager.sqlglot_dialect,
        )
        if not validation.is_valid:
            return None
        exec_res = services.query_executor.execute_validated(validation)
        if exec_res.success:
            return exec_res.dataframe
    except SQLValidationError:
        return None
    return None

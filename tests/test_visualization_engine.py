"""Tests for the intelligent Plotly Result Visualization Engine."""

from __future__ import annotations

import pandas as pd

from backend.models import ChartType
from backend.visualization_engine import VisualizationEngine


def test_monthly_sales_selects_line_chart_with_labels() -> None:
    df = pd.DataFrame(
        {
            "order_month": ["2025-10", "2025-11", "2025-12"],
            "total_sales": [4100.0, 5200.0, 6300.0],
        }
    )
    engine = VisualizationEngine()
    spec = engine.recommend_and_build(df, question="Monthly sales")

    assert spec.chart_type == ChartType.LINE
    assert spec.x_column == "order_month"
    assert spec.y_column == "total_sales"
    assert spec.x_label == "Order Month"
    assert spec.y_label == "Total Sales"
    assert spec.is_chart_suitable is True
    assert spec.figure is not None
    assert spec.figure.layout.title.text
    assert spec.figure.layout.xaxis.title.text == "Order Month"
    assert spec.figure.layout.yaxis.title.text == "Total Sales"


def test_sales_by_city_selects_bar_chart() -> None:
    df = pd.DataFrame(
        {
            "city": ["New York", "Austin", "Boston", "Seattle"],
            "sales": [12000.0, 6000.0, 8000.0, 14000.0],
        }
    )
    engine = VisualizationEngine()
    spec = engine.recommend_and_build(df, question="Sales by city")

    assert spec.chart_type == ChartType.BAR
    assert spec.x_column == "city"
    assert spec.y_column == "sales"
    assert spec.x_label == "City"
    assert spec.y_label == "Sales"
    assert spec.figure is not None


def test_product_category_distribution_selects_pie_chart() -> None:
    df = pd.DataFrame(
        {
            "category": ["Electronics", "Software", "Office", "Accessories"],
            "total_sales": [18000.0, 22000.0, 9500.0, 4200.0],
        }
    )
    engine = VisualizationEngine()
    spec = engine.recommend_and_build(df, question="Product category distribution")

    assert spec.chart_type == ChartType.PIE
    assert spec.x_column == "category"
    assert spec.y_column == "total_sales"
    assert spec.figure is not None


def test_price_vs_quantity_selects_scatter_plot() -> None:
    engine = VisualizationEngine()

    df_pair = pd.DataFrame(
        {
            "price": [39.0, 59.0, 129.0, 199.0, 499.0],
            "quantity": [14, 12, 9, 7, 4],
        }
    )
    spec_pair = engine.recommend_and_build(df_pair, question="Price vs quantity")
    assert spec_pair.chart_type == ChartType.SCATTER
    assert spec_pair.x_column == "price"
    assert spec_pair.y_column == "quantity"
    assert spec_pair.figure is not None

    df_with_product = pd.DataFrame(
        {
            "product_name": ["Adapter", "Mouse", "Keyboard", "Hub", "Monitor"],
            "price": [39.0, 59.0, 129.0, 199.0, 499.0],
            "quantity": [14, 12, 9, 7, 4],
        }
    )
    spec_with_name = engine.recommend_and_build(
        df_with_product, question="Price vs quantity by product"
    )
    assert spec_with_name.chart_type == ChartType.SCATTER
    assert spec_with_name.x_column == "price"
    assert spec_with_name.y_column == "quantity"
    assert spec_with_name.color_column == "product_name"
    assert spec_with_name.figure is not None


def test_area_and_histogram_charts_supported() -> None:
    engine = VisualizationEngine()

    df_hist = pd.DataFrame({"price": [39.0, 59.0, 129.0, 179.0, 199.0, 240.0, 380.0, 450.0]})
    hist_spec = engine.recommend_and_build(df_hist, question="Product price distribution")
    assert hist_spec.chart_type == ChartType.HISTOGRAM
    assert hist_spec.y_label == "Count"
    assert hist_spec.figure is not None

    df_area = pd.DataFrame(
        {
            "order_month": ["2026-01", "2026-02", "2026-03"],
            "cumulative_sales": [3000.0, 7500.0, 12400.0],
        }
    )
    area_spec = engine.recommend_and_build(
        df_area, question="Monthly cumulative sales area chart"
    )
    assert area_spec.chart_type == ChartType.AREA
    assert area_spec.figure is not None


def test_single_metric_selects_kpi_chart() -> None:
    df = pd.DataFrame({"total_revenue": [42510.75]})
    engine = VisualizationEngine()
    spec = engine.recommend_and_build(df, question="What is total revenue?")

    assert spec.chart_type == ChartType.KPI
    assert spec.kpi_value == "42,510.75"
    assert spec.figure is not None


def test_skips_charts_for_unsuitable_datasets() -> None:
    engine = VisualizationEngine()

    # Empty dataset
    empty_spec = engine.recommend_and_build(
        pd.DataFrame(columns=["city", "revenue"]), question="Empty query"
    )
    assert empty_spec.chart_type == ChartType.TABLE_ONLY
    assert empty_spec.is_chart_suitable is False
    assert empty_spec.figure is None

    # Identifier + text directory dataset (no numeric metrics)
    directory_df = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4],
            "customer_name": ["Aarav", "Sophia", "Liam", "Maya"],
            "email": ["a@x.com", "b@x.com", "c@x.com", "d@x.com"],
            "city": ["NY", "SF", "Boston", "Austin"],
        }
    )
    dir_spec = engine.recommend_and_build(directory_df, question="List all customers")
    assert dir_spec.chart_type == ChartType.TABLE_ONLY
    assert dir_spec.is_chart_suitable is False
    assert dir_spec.figure is None

    # Single multi-column record lookup
    single_row_df = pd.DataFrame(
        {
            "customer_name": ["Aarav"],
            "city": ["New York"],
            "total_spent": [1250.0],
        }
    )
    lookup_spec = engine.recommend_and_build(single_row_df, question="Find Aarav details")
    assert lookup_spec.chart_type == ChartType.TABLE_ONLY
    assert lookup_spec.is_chart_suitable is False
    assert lookup_spec.figure is None


def test_manual_chart_type_override_works_for_all_types() -> None:
    df = pd.DataFrame(
        {
            "category": ["Electronics", "Software", "Office"],
            "revenue": [1200.0, 2400.0, 900.0],
            "orders": [5, 7, 3],
        }
    )
    engine = VisualizationEngine()

    for chart_type in (
        ChartType.BAR,
        ChartType.LINE,
        ChartType.AREA,
        ChartType.PIE,
        ChartType.SCATTER,
        ChartType.HISTOGRAM,
    ):
        spec = engine.recommend_and_build(
            df,
            question="Category comparison",
            override_chart_type=chart_type,
            x_column="orders" if chart_type == ChartType.SCATTER else "category",
            y_column="revenue",
        )
        assert spec.chart_type == chart_type
        assert spec.figure is not None

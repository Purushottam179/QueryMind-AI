"""Interactive Database Explorer displaying tables, DDL, keys, relationships, and previews."""

from __future__ import annotations

import math
from html import escape

import pandas as pd
import plotly.graph_objects as go
import sqlglot
from sqlglot import exp
import streamlit as st

from backend.models import DatabaseSchema, TableSchema
from frontend.state import AppServices, set_active_page, set_question_draft
from frontend.styles import render_pill
from utils.exceptions import SchemaExtractionError, SQLValidationError
from utils.helpers import format_duration_ms


def render_database_explorer(services: AppServices) -> None:
    """Render Database Explorer with table overview, schemas, record previews, and relationships."""
    db_ok, db_msg = services.connection_manager.test_connection()
    conn_pill = render_pill(
        f"Connected · {services.connection_manager.database_display_name}"
        if db_ok
        else f"Disconnected · {db_msg}",
        "success" if db_ok else "error",
    )

    try:
        schema = services.schema_service.extract_schema()
    except SchemaExtractionError as exc:
        st.error(f"Could not inspect database schema: {exc.message}")
        return

    summary_pill = render_pill(
        f"{len(schema.tables)} Tables · {len(schema.relationships)} Foreign Keys",
        "info",
    )

    col_hero, col_refresh = st.columns([5, 1])
    with col_hero:
        st.markdown(
            f"""
            <div class="qm-hero">
                <div class="qm-hero-left">
                    <div>
                        <h1>Database Explorer</h1>
                        <p>Inspect tables, column structures, primary/foreign keys, relationships, and live sample records.</p>
                    </div>
                </div>
                <div>{conn_pill}{summary_pill}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_refresh:
        st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)
        if st.button("↻ Refresh Schema", key="explorer_refresh_btn", use_container_width=True):
            services.schema_service.invalidate_cache()
            st.rerun()

    if not schema.tables:
        st.warning("No tables were found in the connected database.")
        return

    table_names = schema.table_names()
    if (
        "explorer_table_selector" not in st.session_state
        or st.session_state["explorer_table_selector"] not in table_names
    ):
        st.session_state["explorer_table_selector"] = table_names[0]

    _render_table_overview_grid(schema)

    tab_tables, tab_rels = st.tabs(
        ["📋 Table Structures & Record Preview", "🔗 Table Relationships & Schema Map"]
    )

    with tab_tables:
        _render_table_inspector(services, schema, table_names)

    with tab_rels:
        _render_relationships_tab(schema)


def _render_table_overview_grid(schema: DatabaseSchema) -> None:
    st.caption("Available Database Tables (click Inspect to view structure and records):")
    selected = st.session_state.get("explorer_table_selector")
    tables = schema.tables
    for start_idx in range(0, len(tables), 4):
        row_tables = tables[start_idx : start_idx + 4]
        cols = st.columns(len(row_tables))
        for col, table in zip(cols, row_tables):
            with col:
                with st.container(border=True):
                    col_preview = ", ".join(c.name for c in table.columns[:4])
                    if len(table.columns) > 4:
                        col_preview += f", +{len(table.columns) - 4}"
                    st.markdown(
                        f"**{escape(table.name)}**  \n"
                        f"<span style='color:#94A3B8;font-size:0.82rem;'>"
                        f"{table.row_count:,} rows · {len(table.columns)} cols · "
                        f"{len(table.primary_keys)} PK · {len(table.foreign_keys)} FK"
                        f"</span>",
                        unsafe_allow_html=True,
                    )
                    st.caption(col_preview)
                    is_selected = selected == table.name
                    if st.button(
                        "Inspecting" if is_selected else "Inspect Table",
                        key=f"explorer_quick_select_{table.name}",
                        type="primary" if is_selected else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["explorer_table_selector"] = table.name
                        st.rerun()


def _render_table_inspector(
    services: AppServices, schema: DatabaseSchema, table_names: list[str]
) -> None:
    col_sel, col_ask = st.columns([3, 1.5])
    with col_sel:
        selected_table = st.selectbox(
            "Select table to inspect",
            options=table_names,
            key="explorer_table_selector",
        )
    table = schema.get_table(selected_table)
    if table is None:
        return

    with col_ask:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        if st.button(
            f"✨ Ask AI About {table.name}",
            key=f"explorer_ask_ai_{table.name}",
            use_container_width=True,
        ):
            set_question_draft(f"Summarize key insights and top records in {table.name}")
            set_active_page("AI Query Assistant")
            st.rerun()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Table Rows", f"{table.row_count:,}")
    k2.metric("Columns", f"{len(table.columns)}")
    k3.metric("Primary Keys", f"{len(table.primary_keys)}")
    k4.metric("Foreign Keys", f"{len(table.foreign_keys)}")

    fk_columns = {
        col for fk in table.foreign_keys for col in fk.constrained_columns
    }
    col_rows = []
    for col in table.columns:
        key_badges: list[str] = []
        if col.primary_key:
            key_badges.append("PK")
        if col.name in fk_columns:
            key_badges.append("FK")
        col_rows.append(
            {
                "Column": col.name,
                "Data Type": col.data_type,
                "Key": " / ".join(key_badges),
                "Nullable": "YES" if col.nullable else "NO",
                "Default": col.default or "",
                "Description": col.description,
            }
        )

    st.subheader(f"Structure: `{table.name}`")
    st.dataframe(pd.DataFrame(col_rows), use_container_width=True, hide_index=True)

    col_keys, col_ddl = st.columns([1.15, 1])
    with col_keys:
        with st.container(border=True):
            st.markdown("**Keys & Table Relationships**")
            pk_label = ", ".join(table.primary_keys) if table.primary_keys else "None"
            st.markdown(f"**Primary Key(s):** `{pk_label}`")

            outgoing = [
                r for r in schema.relationships if r.source_table == table.name
            ]
            incoming = [
                r for r in schema.relationships if r.target_table == table.name
            ]

            if outgoing:
                st.markdown("**Outgoing Foreign Keys:**")
                for rel in outgoing:
                    st.markdown(
                        f"- `{', '.join(rel.source_columns)}` → "
                        f"`{rel.target_table}.{', '.join(rel.target_columns)}` ({rel.relationship_type})"
                    )
            else:
                st.caption("No outgoing foreign keys.")

            if incoming:
                st.markdown("**Referenced By:**")
                for rel in incoming:
                    st.markdown(
                        f"- `{rel.source_table}.{', '.join(rel.source_columns)}` → "
                        f"`{', '.join(rel.target_columns)}` ({rel.relationship_type})"
                    )
            else:
                st.caption("Not referenced by other tables.")

    with col_ddl:
        st.markdown("**Table Definition (SQL DDL)**")
        st.code(_synthesize_table_ddl(table), language="sql")

    st.divider()
    _render_record_preview(services, schema, table)


def _synthesize_table_ddl(table: TableSchema) -> str:
    """Build a readable SQL CREATE TABLE representation from TableSchema metadata."""
    lines: list[str] = []
    for col in table.columns:
        parts = [f"    {col.name} {col.data_type}"]
        if col.primary_key and len(table.primary_keys) == 1:
            parts.append("PRIMARY KEY")
        if not col.nullable and not col.primary_key:
            parts.append("NOT NULL")
        if col.default is not None:
            parts.append(f"DEFAULT {col.default}")
        lines.append(" ".join(parts))

    if len(table.primary_keys) > 1:
        lines.append(f"    PRIMARY KEY ({', '.join(table.primary_keys)})")

    for fk in table.foreign_keys:
        src = ", ".join(fk.constrained_columns)
        dst = ", ".join(fk.referred_columns)
        lines.append(
            f"    FOREIGN KEY ({src}) REFERENCES {fk.referred_table} ({dst})"
        )

    body = ",\n".join(lines)
    return f"CREATE TABLE {table.name} (\n{body}\n);"


def _render_record_preview(
    services: AppServices, schema: DatabaseSchema, table: TableSchema
) -> None:
    st.subheader(f"Record Preview: `{table.name}`")
    col_lim, col_filter = st.columns([1, 2.5])
    with col_lim:
        preview_limit = st.selectbox(
            "Rows to preview",
            options=[5, 10, 25, 50],
            index=1,
            key="explorer_preview_limit",
        )
    with col_filter:
        filter_text = (
            st.text_input(
                "Filter loaded records",
                placeholder="Search any value in the loaded rows...",
                key="explorer_preview_filter",
            )
            .strip()
            .lower()
        )

    table_sql = exp.Table(
        this=exp.to_identifier(table.name, quoted=True)
    ).sql(dialect=schema.dialect)
    preview_sql = f"SELECT * FROM {table_sql} LIMIT {int(preview_limit)}"

    try:
        validation = services.sql_validator.validate(
            preview_sql,
            schema,
            dialect=services.connection_manager.sqlglot_dialect,
        )
        if not validation.is_valid:
            st.warning(f"Preview query blocked by validation: {'; '.join(validation.errors)}")
            return
        exec_res = services.query_executor.execute_validated(validation)
    except SQLValidationError as exc:
        st.warning(f"Preview query blocked by security validation: {exc.message}")
        return

    if not exec_res.success:
        st.error(exec_res.error_message or "Could not preview table records.")
        return

    df = exec_res.dataframe
    if filter_text and not df.empty:
        mask = df.apply(
            lambda row: any(
                filter_text in str(val).lower() for val in row.values
            ),
            axis=1,
        )
        display_df = df[mask].reset_index(drop=True)
    else:
        display_df = df

    col_meta, col_dl = st.columns([3, 1])
    with col_meta:
        st.caption(
            f"Showing {len(display_df)} row(s) (total rows in `{table.name}`: {table.row_count:,}) · "
            f"Validated in {format_duration_ms(exec_res.execution_time_ms)}"
        )
    with col_dl:
        st.download_button(
            "Download Preview CSV",
            data=display_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{table.name}_preview.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"explorer_csv_{table.name}",
        )

    if display_df.empty:
        st.info("No records match the current preview filter.")
    else:
        st.dataframe(display_df, use_container_width=True, hide_index=True)


def _render_relationships_tab(schema: DatabaseSchema) -> None:
    st.subheader("Interactive Schema Relationship Diagram")
    if not schema.relationships:
        st.info("No foreign-key relationships were detected in this database.")
        return

    fig = _build_relationship_figure(schema)
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False, "responsive": True},
    )

    st.subheader("Foreign Key Relationships Directory")
    rel_rows = [
        {
            "Source Table": rel.source_table,
            "Source Column(s)": ", ".join(rel.source_columns),
            "Target Table": rel.target_table,
            "Target Column(s)": ", ".join(rel.target_columns),
            "Relationship": rel.relationship_type,
            "Join Condition": rel.join_condition,
        }
        for rel in schema.relationships
    ]
    st.dataframe(pd.DataFrame(rel_rows), use_container_width=True, hide_index=True)


def _build_relationship_figure(schema: DatabaseSchema) -> go.Figure:
    """Create a dark-navy interactive Plotly entity-relationship graph from schema metadata."""
    tables = schema.tables
    n = max(1, len(tables))
    radius = 1.6
    positions: dict[str, tuple[float, float]] = {}
    for idx, table in enumerate(tables):
        angle = (2 * math.pi * idx / n) - (math.pi / 2)
        positions[table.name] = (
            round(radius * math.cos(angle), 4),
            round(radius * math.sin(angle), 4),
        )

    fig = go.Figure()

    edge_mid_x: list[float] = []
    edge_mid_y: list[float] = []
    edge_hover: list[str] = []

    for rel in schema.relationships:
        src_pos = positions.get(rel.source_table)
        dst_pos = positions.get(rel.target_table)
        if not src_pos or not dst_pos:
            continue
        x0, y0 = src_pos
        x1, y1 = dst_pos
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line={"width": 2.4, "color": "rgba(56, 189, 248, 0.65)"},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        edge_mid_x.append((x0 + x1) / 2.0)
        edge_mid_y.append((y0 + y1) / 2.0)
        edge_hover.append(
            f"<b>{rel.join_condition}</b><br>"
            f"Cardinality: {rel.relationship_type}"
        )

    if edge_mid_x:
        fig.add_trace(
            go.Scatter(
                x=edge_mid_x,
                y=edge_mid_y,
                mode="markers",
                marker={
                    "size": 10,
                    "color": "#38BDF8",
                    "symbol": "diamond",
                    "line": {"width": 1, "color": "#0F172A"},
                },
                hovertext=edge_hover,
                hoverinfo="text",
                showlegend=False,
            )
        )

    node_x = [positions[t.name][0] for t in tables]
    node_y = [positions[t.name][1] for t in tables]
    node_labels = [f"{t.name}<br>({t.row_count:,} rows)" for t in tables]
    node_hovers = []
    for t in tables:
        pks = ", ".join(t.primary_keys) if t.primary_keys else "None"
        cols = ", ".join(c.name for c in t.columns)
        node_hovers.append(
            f"<b>{t.name}</b><br>"
            f"Rows: {t.row_count:,} | Columns: {len(t.columns)}<br>"
            f"Primary Key: {pks}<br>"
            f"Columns: {cols}"
        )

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_labels,
            textposition="top center",
            textfont={"size": 12, "color": "#F8FAFC"},
            marker={
                "size": 34,
                "color": "#1D4ED8",
                "line": {"width": 2.5, "color": "#38BDF8"},
            },
            hovertext=node_hovers,
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig.update_layout(
        template="plotly_dark",
        height=440,
        margin={"l": 30, "r": 30, "t": 40, "b": 30},
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        xaxis={"visible": False, "range": [-2.6, 2.6]},
        yaxis={"visible": False, "range": [-2.4, 2.6]},
    )
    return fig

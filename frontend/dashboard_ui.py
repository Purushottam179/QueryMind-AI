"""Dashboard overview section for QUERYMIND AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.state import AppServices, set_active_page
from frontend.styles import get_logo_data_uri, render_pill
from utils.exceptions import SchemaExtractionError


def render_dashboard(services: AppServices) -> None:
    """Render the main SaaS overview dashboard with connection status and live KPIs."""
    logo_uri = get_logo_data_uri()
    img_html = (
        f'<img src="{logo_uri}" width="46" height="46" alt="QUERYMIND AI"/>'
        if logo_uri
        else ""
    )
    db_ok, db_msg = services.connection_manager.test_connection()
    llm_ok = services.llm_service.is_configured()

    status_html = (
        render_pill(
            f"Database Connected · {services.connection_manager.database_display_name}"
            if db_ok
            else f"Database Error · {db_msg}",
            "success" if db_ok else "error",
        )
        + render_pill(
            f"LLM Ready · {services.llm_service.model}" if llm_ok else "LLM Key Required",
            "info" if llm_ok else "warn",
        )
    )

    st.markdown(
        f"""
        <div class="qm-hero">
            <div class="qm-hero-left">
                {img_html}
                <div>
                    <h1>QUERYMIND AI</h1>
                    <p>Intelligent Text-to-SQL with Clarification Engine — Executive Overview</p>
                </div>
            </div>
            <div>{status_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        schema = services.schema_service.extract_schema()
        tables = schema.tables
        relationships = schema.relationships
    except SchemaExtractionError as exc:
        st.error(exc.message)
        tables = []
        relationships = []

    total_rows = sum(t.row_count for t in tables)
    history_entries = services.history_service.list_entries()
    approved = services.sql_validator.approved_tables
    approved_count = len(approved) if approved is not None else len(tables)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Database Tables", f"{len(tables)}")
    c2.metric("Total Records", f"{total_rows:,}")
    c3.metric("Table Relationships", f"{len(relationships)}")
    c4.metric("Queries This Session", f"{len(history_entries)}", delta=f"{approved_count} tables approved")

    st.subheader("Quick Actions")
    q1, q2, q3, q4 = st.columns(4)
    with q1:
        if st.button("✨ Ask AI Query Assistant", type="primary", use_container_width=True, key="dash_go_assistant"):
            set_active_page("AI Query Assistant")
            st.rerun()
    with q2:
        if st.button("🗄️ Browse Database Schema", use_container_width=True, key="dash_go_explorer"):
            set_active_page("Database Explorer")
            st.rerun()
    with q3:
        if st.button("📈 View Live Analytics", use_container_width=True, key="dash_go_analytics"):
            set_active_page("Analytics")
            st.rerun()
    with q4:
        if st.button("⚙️ Configure LLM & DB", use_container_width=True, key="dash_go_settings"):
            set_active_page("Settings")
            st.rerun()

    col_left, col_right = st.columns([3, 2])
    with col_left:
        with st.container(border=True):
            st.markdown("#### Active Schema Summary")
            if tables:
                summary_df = pd.DataFrame(
                    [
                        {
                            "Table": t.name,
                            "Columns": len(t.columns),
                            "Primary Key": ", ".join(t.primary_keys) or "-",
                            "Foreign Keys": len(t.foreign_keys),
                            "Records": t.row_count,
                        }
                        for t in tables
                    ]
                )
                st.dataframe(summary_df, use_container_width=True, hide_index=True)
            else:
                st.info("No tables available in the active database.")

    with col_right:
        with st.container(border=True):
            st.markdown("#### How QUERYMIND AI Works")
            st.markdown(
                "1. **Ask in Plain English** — No SQL knowledge needed.\n"
                "2. **Clarification Engine** — Resolves missing criteria one question at a time.\n"
                "3. **SQL Preview & Security** — Reviews read-only SQLGlot-validated SQL before running.\n"
                "4. **AI Explanation & Charts** — Explains numbers clearly with interactive Plotly charts."
            )
            if history_entries:
                latest = history_entries[0]
                st.caption(
                    f"Latest query: \"{latest.question}\" ({latest.row_count} rows)"
                )

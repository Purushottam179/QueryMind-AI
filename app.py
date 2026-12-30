"""Streamlit application entrypoint for QUERYMIND AI."""

from __future__ import annotations

import streamlit as st

from database.initializer import ensure_database_initialized
from frontend import (
    ensure_initialized,
    get_active_page,
    inject_custom_styles,
    render_analytics,
    render_dashboard,
    render_database_explorer,
    render_query_history,
    render_settings,
    render_sidebar,
    render_workspace,
)
from utils.config import get_settings
from utils.logger import configure_logging


def main() -> None:
    """Configure QUERYMIND AI page, bootstrap services, and route active section."""
    settings = get_settings()
    configure_logging(settings.log_level)
    ensure_database_initialized(settings)

    st.set_page_config(
        page_title="QUERYMIND AI — Intelligent Text-to-SQL",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_styles()
    services = ensure_initialized(settings)
    render_sidebar(services)

    page = get_active_page()
    if page == "Dashboard":
        render_dashboard(services)
    elif page == "Database Explorer":
        render_database_explorer(services)
    elif page == "Query History":
        render_query_history(services)
    elif page == "Analytics":
        render_analytics(services)
    elif page == "Settings":
        render_settings(services)
    else:
        render_workspace(services)


if __name__ == "__main__":
    main()

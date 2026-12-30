"""Streamlit SaaS presentation package for QUERYMIND AI."""

from frontend.analytics_ui import render_analytics
from frontend.dashboard_ui import render_dashboard
from frontend.explorer_ui import render_database_explorer
from frontend.history_ui import render_query_history
from frontend.settings_ui import render_settings
from frontend.sidebar import render_sidebar
from frontend.state import AppServices, ensure_initialized, get_active_page
from frontend.styles import inject_custom_styles
from frontend.workspace import render_workspace

__all__ = [
    "AppServices",
    "ensure_initialized",
    "get_active_page",
    "inject_custom_styles",
    "render_analytics",
    "render_dashboard",
    "render_database_explorer",
    "render_query_history",
    "render_settings",
    "render_sidebar",
    "render_workspace",
]

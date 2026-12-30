"""Clean dark-navy SaaS navigation sidebar for QUERYMIND AI."""

from __future__ import annotations

import streamlit as st

from frontend.state import (
    NAV_PAGES,
    AppServices,
    get_active_page,
    reset_conversation,
    set_active_page,
)
from frontend.styles import get_logo_data_uri, render_pill

_NAV_ICONS: dict[str, str] = {
    "Dashboard": "📊",
    "AI Query Assistant": "✨",
    "Database Explorer": "🗄️",
    "Query History": "🕘",
    "Analytics": "📈",
    "Settings": "⚙️",
}


def render_sidebar(services: AppServices) -> None:
    """Render QUERYMIND AI brand header, 6-section navigation, and live status badges."""
    with st.sidebar:
        logo_uri = get_logo_data_uri()
        img_tag = (
            f'<img src="{logo_uri}" width="38" height="38" alt="QUERYMIND AI logo"/>'
            if logo_uri
            else ""
        )
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:0.75rem;margin-bottom:1rem;padding:0.25rem 0;">
                {img_tag}
                <div>
                    <div style="font-weight:800;font-size:1.12rem;letter-spacing:-0.01em;color:#F8FAFC;">
                        QUERYMIND AI
                    </div>
                    <div style="font-size:0.74rem;color:#94A3B8;line-height:1.25;">
                        Intelligent Text-to-SQL with Clarification Engine
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption("NAVIGATION")
        active_page = get_active_page()
        for page in NAV_PAGES:
            icon = _NAV_ICONS.get(page, "")
            if st.button(
                f"{icon}  {page}",
                key=f"nav_btn_{page}",
                type="primary" if page == active_page else "secondary",
                use_container_width=True,
            ):
                set_active_page(page)
                st.rerun()

        st.divider()
        st.caption("SYSTEM STATUS")
        db_ok, db_msg = services.connection_manager.test_connection()
        st.markdown(
            render_pill(
                f"DB: {services.connection_manager.database_display_name}" if db_ok else "DB Disconnected",
                "success" if db_ok else "error",
            ),
            unsafe_allow_html=True,
        )
        if not db_ok:
            st.caption(db_msg)

        llm_ready = services.llm_service.is_configured()
        st.markdown(
            render_pill(
                f"LLM: {services.llm_service.model}" if llm_ready else "LLM: API Key Needed",
                "info" if llm_ready else "warn",
            ),
            unsafe_allow_html=True,
        )
        if not llm_ready:
            if st.button("Configure API Key →", key="sidebar_goto_settings", use_container_width=True):
                set_active_page("Settings")
                st.rerun()

        st.divider()
        if st.button("🔄 New Conversation", key="sidebar_new_conv", use_container_width=True):
            reset_conversation(services)
            set_active_page("AI Query Assistant")
            st.rerun()

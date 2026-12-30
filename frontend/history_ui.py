"""Query History page storing questions, SQL, timestamps, statuses, copy, and reopen controls."""

from __future__ import annotations

from html import escape

import streamlit as st

from backend.models import PipelineResponse
from frontend.state import (
    AppServices,
    get_conversation_session,
    set_active_page,
    set_active_response,
    set_question_draft,
)
from frontend.styles import render_pill
from services.query_history_service import QueryHistoryEntry
from utils.helpers import format_duration_ms

_STATUS_FILTERS = ["All", "SUCCESS", "EMPTY", "FAILED", "VALIDATION_FAILED"]


def render_query_history(services: AppServices) -> None:
    """Render session query audit log with status KPIs, SQL copy, and query reopen."""
    entries = services.history_service.list_entries()
    counts = services.history_service.counts_by_status()

    st.markdown(
        f"""
        <div class="qm-hero">
            <div class="qm-hero-left">
                <div>
                    <h1>Query History</h1>
                    <p>Audit previous questions, inspect timestamps and execution status, copy SQL, or reopen runs.</p>
                </div>
            </div>
            <div>{render_pill(f"{len(entries)} Recorded Runs", "info")}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Queries", f"{len(entries)}")
    k2.metric("Succeeded", f"{counts.get('SUCCESS', 0)}")
    k3.metric("Empty Results", f"{counts.get('EMPTY', 0)}")
    failed_count = counts.get("FAILED", 0) + counts.get("VALIDATION_FAILED", 0)
    k4.metric("Failed / Blocked", f"{failed_count}")

    if not entries:
        st.info(
            "No queries have been executed in this session yet. "
            "Ask a question in **AI Query Assistant** to start building your audit history."
        )
        if st.button(
            "Go to AI Query Assistant",
            type="primary",
            key="history_empty_assistant_btn",
        ):
            set_active_page("AI Query Assistant")
            st.rerun()
        return

    col_search, col_status, col_clear = st.columns([3, 1.5, 1])
    with col_search:
        search_text = (
            st.text_input(
                "Filter history",
                placeholder="Search natural-language question, SQL, or error message...",
                key="history_search_filter",
            )
            .strip()
            .lower()
        )
    with col_status:
        selected_status = st.selectbox(
            "Execution Status",
            options=_STATUS_FILTERS,
            key="history_status_filter",
        )
    with col_clear:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        if st.button(
            "Clear History",
            key="clear_history_btn",
            use_container_width=True,
        ):
            services.history_service.clear()
            st.session_state.pop("history_copied_entry_id", None)
            st.rerun()

    filtered = _filter_entries(entries, search_text=search_text, status=selected_status)
    if not filtered:
        st.info("No query history entries match the active search or status filter.")
        return

    st.caption(f"Showing {len(filtered)} of {len(entries)} recorded queries (newest first).")
    for idx, entry in enumerate(filtered, start=1):
        _render_history_card(services, entry, idx)


def _filter_entries(
    entries: list[QueryHistoryEntry], *, search_text: str, status: str
) -> list[QueryHistoryEntry]:
    result: list[QueryHistoryEntry] = []
    for entry in entries:
        if status != "All" and entry.execution_status != status:
            continue
        if search_text:
            haystack = " ".join(
                [
                    entry.question,
                    entry.generated_sql,
                    entry.execution_status,
                    entry.error_message or "",
                ]
            ).lower()
            if search_text not in haystack:
                continue
        result.append(entry)
    return result


def _status_pill(entry: QueryHistoryEntry) -> str:
    if entry.execution_status == "SUCCESS":
        return render_pill(f"SUCCESS · {entry.row_count:,} rows", "success")
    if entry.execution_status == "EMPTY":
        return render_pill("EMPTY · 0 rows", "warn")
    if entry.execution_status == "VALIDATION_FAILED":
        return render_pill("VALIDATION FAILED", "error")
    return render_pill("FAILED", "error")


def _render_history_card(
    services: AppServices, entry: QueryHistoryEntry, index: int
) -> None:
    pills = [
        _status_pill(entry),
        render_pill(f"Time: {entry.executed_at_iso}", "info"),
        render_pill(f"Latency: {format_duration_ms(entry.execution_time_ms)}", "info"),
    ]
    if entry.chart_type:
        pills.append(render_pill(f"Chart: {entry.chart_type}", "info"))

    with st.container(border=True):
        st.markdown(
            f"**#{index} — {escape(entry.question)}**  \n" + "".join(pills),
            unsafe_allow_html=True,
        )

        if entry.clarifications:
            clar_pairs = [
                f"{c.question_text} → **{c.answer}**"
                for c in entry.clarifications
            ]
            st.caption("Clarifications applied: " + " | ".join(clar_pairs))

        if entry.generated_sql:
            st.code(entry.generated_sql, language="sql")
        else:
            st.caption("No SQL was generated for this attempt.")

        if st.session_state.get("history_copied_entry_id") == entry.id and entry.generated_sql:
            if st.session_state.pop("history_copy_toast_pending", False):
                st.toast("Click the copy icon in the top-right corner of the SQL block.")
            st.success(
                "SQL ready to copy — click the copy icon in the top-right corner of the SQL block above."
            )

        if entry.error_message:
            st.error(entry.error_message)

        col_reopen, col_rerun, col_copy, col_reuse = st.columns(4)
        with col_reopen:
            if st.button(
                "🔄 Reopen Query",
                key=f"history_reopen_{entry.id}",
                type="primary",
                use_container_width=True,
            ):
                _reopen_history_entry(services, entry, rerun_live=False)
        with col_rerun:
            if st.button(
                "▶ Re-run SQL",
                key=f"history_rerun_{entry.id}",
                disabled=not bool(entry.generated_sql),
                use_container_width=True,
            ):
                _reopen_history_entry(services, entry, rerun_live=True)
        with col_copy:
            if st.button(
                "📋 Copy SQL",
                key=f"history_copy_{entry.id}",
                disabled=not bool(entry.generated_sql),
                use_container_width=True,
            ):
                st.session_state["history_copied_entry_id"] = entry.id
                st.session_state["history_copy_toast_pending"] = True
                st.rerun()
        with col_reuse:
            if st.button(
                "📝 Edit Question",
                key=f"history_reuse_{entry.id}",
                use_container_width=True,
            ):
                set_question_draft(entry.question)
                set_active_page("AI Query Assistant")
                st.rerun()


def _reopen_history_entry(
    services: AppServices, entry: QueryHistoryEntry, *, rerun_live: bool
) -> None:
    st.session_state.pop("history_copied_entry_id", None)
    set_question_draft(entry.question)
    if not rerun_live and isinstance(entry.pipeline_response, PipelineResponse):
        set_active_response(entry.pipeline_response)
    elif entry.generated_sql:
        fresh_response = services.pipeline.rerun_sql(
            entry.generated_sql,
            question=entry.question,
            session=get_conversation_session(),
        )
        set_active_response(fresh_response)
    else:
        set_active_response(None)
    set_active_page("AI Query Assistant")
    st.rerun()

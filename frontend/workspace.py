"""AI Query Assistant workspace featuring conversational chat, clarification, SQL preview, and results."""

from __future__ import annotations

import streamlit as st

from backend.models import PipelineStage
from frontend.clarification_ui import (
    render_ambiguity_assessment_card,
    render_clarification_panel,
)
from frontend.conversation_ui import render_session_context_bar
from frontend.interpretation_ui import (
    render_interpretation_selector,
    render_selected_interpretation_bar,
)
from frontend.results_ui import render_results_panel, render_sql_preview_panel
from frontend.state import (
    AppServices,
    get_active_response,
    get_conversation_session,
    get_question_draft,
    is_clarification_bypassed,
    is_sql_preview_enabled,
    reset_conversation,
    set_active_page,
    set_active_response,
    set_question_draft,
)
from frontend.styles import get_logo_data_uri, render_pill
from utils.helpers import format_duration_ms

_STARTER_QUESTIONS: list[tuple[str, str]] = [
    ("Show monthly customer performance", "Triggers multiple interpretation selector"),
    ("Show top 5 customers", "Triggers ranking clarification"),
    ("Show recent orders", "Triggers date range clarification"),
    ("Show expensive products", "Triggers price threshold clarification"),
    ("Count customers by city", "Direct SQL preview & execution"),
    ("Monthly sales", "Direct trend line visualization"),
]


def render_workspace(services: AppServices) -> None:
    """Render AI Query Assistant workspace with chat thread, input, clarification, SQL preview, and results."""
    _render_header(services)
    render_session_context_bar(services)
    _render_starter_prompts(services)
    _render_question_composer(services)

    if not services.llm_service.is_configured() and st.session_state.get(
        "_show_llm_key_warning"
    ):
        st.warning(
            "No LLM API key is configured yet. Enter a Groq or OpenAI key in Settings (or `.env`) before submitting a query."
        )
        if st.button("Open Settings", key="workspace_open_settings", type="primary"):
            st.session_state.pop("_show_llm_key_warning", None)
            set_active_page("Settings")
            st.rerun()

    active_response = get_active_response()
    if active_response is not None:
        _render_conversation_thread(active_response)
        st.divider()

        assessment = (
            active_response.ambiguity_assessment
            or active_response.context.ambiguity_assessment
            or (
                active_response.ambiguity_analysis.ambiguity_assessment
                if active_response.ambiguity_analysis
                else None
            )
        )
        render_ambiguity_assessment_card(
            assessment,
            show_factors=(
                active_response.stage == PipelineStage.AWAITING_CLARIFICATION
                or (assessment is not None and assessment.score > 25)
            ),
        )

        if active_response.stage == PipelineStage.AWAITING_INTERPRETATION:
            render_interpretation_selector(services, active_response)
        elif active_response.stage == PipelineStage.AWAITING_CLARIFICATION:
            render_selected_interpretation_bar(services, active_response)
            render_clarification_panel(services, active_response)
        elif active_response.stage == PipelineStage.AWAITING_SQL_APPROVAL:
            render_selected_interpretation_bar(services, active_response)
            render_sql_preview_panel(services, active_response)
        elif active_response.stage == PipelineStage.COMPLETED:
            render_selected_interpretation_bar(services, active_response)
            render_results_panel(services, active_response)
        elif active_response.stage == PipelineStage.FAILED:
            _render_failed_state(active_response)


def _render_header(services: AppServices) -> None:
    logo_uri = get_logo_data_uri()
    img_html = (
        f'<img src="{logo_uri}" width="44" height="44" alt="QUERYMIND AI"/>'
        if logo_uri
        else ""
    )
    db_ok, _ = services.connection_manager.test_connection()
    db_pill = render_pill(
        f"Connected · {services.connection_manager.database_display_name}"
        if db_ok
        else "Database Disconnected",
        "success" if db_ok else "error",
    )
    mode_pill = render_pill(
        "SQL Preview: ON" if is_sql_preview_enabled() else "Auto-Execute: ON",
        "info",
    )
    st.markdown(
        f"""
        <div class="qm-hero">
            <div class="qm-hero-left">
                {img_html}
                <div>
                    <h1>QUERYMIND AI — AI Query Assistant</h1>
                    <p>Ask any question in plain English. No SQL knowledge required.</p>
                </div>
            </div>
            <div>{db_pill}{mode_pill}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_starter_prompts(services: AppServices) -> None:
    st.caption("Quick examples (click any question to test):")
    for row_start in range(0, len(_STARTER_QUESTIONS), 3):
        chunk = _STARTER_QUESTIONS[row_start : row_start + 3]
        cols = st.columns(len(chunk))
        for col, (prompt_text, help_txt) in zip(cols, chunk):
            idx = _STARTER_QUESTIONS.index((prompt_text, help_txt))
            with col:
                if st.button(
                    prompt_text,
                    key=f"starter_q_{idx}",
                    use_container_width=True,
                    help=help_txt,
                ):
                    run_assistant_query(services, prompt_text)


def _render_question_composer(services: AppServices) -> None:
    with st.form(key="nl_question_form", clear_on_submit=False):
        question_input = st.text_area(
            "Ask a question about your data",
            value=get_question_draft(),
            height=110,
            placeholder="e.g., Who are the top 5 customers by spending? or Show monthly sales...",
        )
        col_run, col_clear = st.columns([4, 1])
        with col_run:
            submitted = st.form_submit_button(
                "Submit Query",
                type="primary",
                use_container_width=True,
            )
        with col_clear:
            cleared = st.form_submit_button("Reset", use_container_width=True)

    if cleared:
        reset_conversation(services)
        st.rerun()

    if submitted:
        run_assistant_query(services, question_input)


def run_assistant_query(services: AppServices, question: str) -> None:
    """Execute a natural-language question through the QUERYMIND AI pipeline."""
    set_question_draft(question)
    if not services.llm_service.is_configured():
        st.session_state["_show_llm_key_warning"] = True
        st.rerun()
        return
    st.session_state.pop("_show_llm_key_warning", None)

    with st.spinner("Analyzing question and preparing response..."):
        response = services.pipeline.start_query(
            question,
            bypass_clarification=is_clarification_bypassed(),
            preview_before_execute=is_sql_preview_enabled(),
            session=get_conversation_session(),
        )
    set_active_response(response)
    st.rerun()


def _render_conversation_thread(response) -> None:
    turns = response.context.turns
    if not turns:
        return

    with st.expander(f"Conversational Thread ({len(turns)} message(s))", expanded=True):
        for turn in turns:
            avatar = "🧑" if turn.role == "user" else "🤖"
            with st.chat_message(turn.role, avatar=avatar):
                if turn.turn_type == "sql_result":
                    st.caption("Query Executed")
                    st.markdown(turn.content.split(":", 1)[0])
                elif turn.turn_type == "interpretation_selection":
                    st.markdown(f"**{turn.content}**")
                elif turn.turn_type == "clarification_question":
                    st.markdown(f"**Clarification Question:** {turn.content}")
                elif turn.turn_type == "correction":
                    st.markdown(f"**Refinement:** {turn.content}")
                else:
                    st.markdown(turn.content)


def _render_failed_state(active_response) -> None:
    sql_gen = active_response.sql_generation
    if sql_gen is not None and not sql_gen.can_answer:
        st.warning(
            sql_gen.schema_gap_message
            or active_response.error_message
            or "The database schema does not contain the requested information."
        )
        if sql_gen.missing_schema_elements:
            st.markdown(
                "**Missing Schema Information:** "
                + ", ".join(f"`{m}`" for m in sql_gen.missing_schema_elements)
            )
        return

    exec_res = active_response.execution
    if exec_res is not None:
        e1, e2, e3 = st.columns(3)
        e1.metric("Execution Status", exec_res.status.value)
        e2.metric("Execution Time", format_duration_ms(exec_res.execution_time_ms))
        e3.metric("Returned Records", f"{exec_res.row_count:,}")

    st.error(active_response.error_message or "Pipeline execution failed.")
    if active_response.validation and active_response.validation.errors:
        with st.expander("Validation Details", expanded=True):
            for err in active_response.validation.errors:
                st.markdown(f"- {err}")
            if active_response.validation.original_sql:
                st.code(active_response.validation.original_sql, language="sql")
    elif active_response.validation:
        with st.expander("Validated SQL & Execution Details", expanded=False):
            st.code(active_response.validation.validated_sql, language="sql")
            if exec_res is not None:
                st.caption(
                    f"Status: {exec_res.status.value} · Latency: {format_duration_ms(exec_res.execution_time_ms)}"
                )

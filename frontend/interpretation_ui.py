"""Interactive Multiple Interpretation Selector cards for ambiguous multi-meaning questions."""

from __future__ import annotations

from html import escape

import streamlit as st

from backend.models import PipelineResponse, QueryInterpretation
from frontend.state import (
    AppServices,
    get_conversation_session,
    is_sql_preview_enabled,
    reset_conversation,
    set_active_response,
)
from frontend.styles import render_pill


def _choose_interpretation(
    services: AppServices,
    response: PipelineResponse,
    interpretation: QueryInterpretation | str,
) -> None:
    with st.spinner("Applying selected interpretation..."):
        next_resp = services.pipeline.submit_interpretation(
            response.context,
            interpretation,
            preview_before_execute=is_sql_preview_enabled(),
            session=get_conversation_session(),
        )
    set_active_response(next_resp)
    st.rerun()


def render_interpretation_selector(
    services: AppServices, response: PipelineResponse
) -> None:
    """Display candidate interpretations when alternatives yield significantly different SQL."""
    detection = response.interpretation_detection or response.context.detected_interpretations
    if detection is None or not detection.interpretations:
        return

    options = detection.interpretations
    pills = " ".join(
        [
            render_pill("Multiple Valid Interpretations", "warn"),
            render_pill(f"{len(options)} Distinct Meanings", "info"),
            render_pill("Selection Required Before SQL", "warn"),
        ]
    )

    st.markdown(
        f"""
        <div class="clarification-banner">
            <div style="font-weight:700;font-size:1.05rem;margin-bottom:0.35rem;">
                Multiple Possible Interpretations Detected — Choose Your Intended Meaning
            </div>
            <div style="font-size:0.93rem;color:#E2E8F0;margin-bottom:0.5rem;">
                {escape(detection.summary or "Different interpretations produce significantly different results. Please select which metric or meaning you intend.")}
            </div>
            <div>{pills}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for row_start in range(0, len(options), 2):
        row_items = options[row_start : row_start + 2]
        cols = st.columns(len(row_items))
        for offset, interp in enumerate(row_items):
            num = row_start + offset + 1
            match_pct = int(round(interp.relevance_score * 100))
            with cols[offset]:
                with st.container(border=True):
                    badge_html = render_pill(f"{match_pct}% Relevance", "info")
                    table_pills = " ".join(
                        render_pill(f"Table: {tbl}", "success")
                        for tbl in interp.tables_involved
                    )
                    st.markdown(
                        f"**{num}. {escape(interp.title)}**  \n"
                        + badge_html
                        + (" " + table_pills if table_pills else ""),
                        unsafe_allow_html=True,
                    )
                    if interp.description:
                        st.markdown(interp.description)
                    if interp.metric_formula:
                        st.caption(f"Calculation: `{interp.metric_formula}`")
                    if interp.result_impact:
                        st.caption(f"Impact: {interp.result_impact}")

                    if st.button(
                        f"Use Interpretation {num}",
                        key=f"interp_select_btn_{interp.id}",
                        type="primary" if num == 1 else "secondary",
                        use_container_width=True,
                    ):
                        _choose_interpretation(services, response, interp)

    with st.container(border=True):
        st.caption("Or specify a different interpretation in your own words:")
        with st.form(key="interp_custom_form", clear_on_submit=True):
            col_in, col_btn = st.columns([4, 1])
            with col_in:
                custom_text = st.text_input(
                    "Custom interpretation",
                    placeholder="e.g., Monthly revenue per customer segment for completed orders",
                    key="interp_custom_input",
                    label_visibility="collapsed",
                ).strip()
            with col_btn:
                submitted = st.form_submit_button(
                    "Apply Custom",
                    use_container_width=True,
                )
        if submitted:
            if not custom_text:
                st.warning("Please select one of the options above or describe an interpretation.")
            else:
                _choose_interpretation(services, response, custom_text)

    col_reset, _ = st.columns([1, 3])
    with col_reset:
        if st.button("Reset Conversation", key="interp_reset_btn", use_container_width=True):
            reset_conversation(services)
            st.rerun()


def render_selected_interpretation_bar(
    services: AppServices, response: PipelineResponse
) -> None:
    """Show the active selected interpretation and allow switching among alternatives."""
    selected = response.context.selected_interpretation
    if selected is None:
        return

    detection = response.interpretation_detection or response.context.detected_interpretations
    alternatives = (
        [item for item in detection.interpretations if item.id != selected.id]
        if detection is not None
        else []
    )

    with st.container(border=True):
        st.markdown(
            render_pill("Selected Interpretation", "success")
            + f" **{escape(selected.title)}**"
            + (f" — {escape(selected.description)}" if selected.description else ""),
            unsafe_allow_html=True,
        )
        if alternatives and st.toggle(
            "Switch to another detected interpretation",
            value=False,
            key=f"interp_switch_toggle_{response.context.conversation_id}",
        ):
            opt_map = {item.title: item for item in alternatives}
            picked_title = st.selectbox(
                "Choose alternative interpretation",
                options=list(opt_map.keys()),
                key=f"interp_switch_select_{response.context.conversation_id}",
            )
            if st.button(
                "Regenerate SQL with Alternative",
                key=f"interp_switch_apply_{response.context.conversation_id}",
                type="primary",
            ):
                _choose_interpretation(services, response, opt_map[picked_title])

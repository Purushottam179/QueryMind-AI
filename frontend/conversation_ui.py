"""Reusable Streamlit UI controls for conversational history, answer editing, and corrections."""

from __future__ import annotations

import streamlit as st

from backend.models import PipelineResponse
from frontend.state import (
    AppServices,
    get_conversation_session,
    is_sql_preview_enabled,
    reset_conversation,
    set_active_response,
)


def render_session_context_bar(services: AppServices) -> None:
    """Render compact session memory bar with combined intent preview and reset button."""
    session = get_conversation_session()
    if not session.past_questions and session.active_context is None:
        return

    with st.container(border=True):
        col_info, col_reset = st.columns([4, 1])
        with col_info:
            turns_count = len(session.turn_log)
            questions_count = len(session.past_questions)
            st.caption(
                f"Session Memory: {questions_count} question(s) · {turns_count} conversation turn(s)"
            )
            if session.active_context is not None:
                st.markdown(
                    f"**Combined Request:** {session.active_context.enriched_question}"
                )
        with col_reset:
            if st.button(
                "Reset Conversation",
                key="workspace_reset_conversation",
                use_container_width=True,
            ):
                reset_conversation(services)
                st.rerun()


def render_editable_clarifications(
    services: AppServices,
    response: PipelineResponse,
    *,
    key_prefix: str,
) -> None:
    """Display remembered clarification answers and allow modifying any previous answer."""
    history = response.context.clarification_history
    if not history:
        return

    with st.container(border=True):
        st.caption("Remembered Clarifications (Conversation Context):")
        for idx, item in enumerate(history, start=1):
            edited_badge = " *(modified)*" if item.was_modified else ""
            st.markdown(
                f"{idx}. *{item.question_text}* → **{item.answer}**{edited_badge}"
            )

        if st.toggle(
            "Modify a previous answer",
            value=False,
            key=f"{key_prefix}_edit_toggle",
        ):
            options_map = {
                f"{idx}. {item.question_text}": item
                for idx, item in enumerate(history, start=1)
            }
            selected_label = st.selectbox(
                "Select clarification to update",
                options=list(options_map.keys()),
                key=f"{key_prefix}_edit_select",
            )
            selected_item = options_map[selected_label]

            chosen_option = ""
            if selected_item.available_options:
                preset_choices = list(selected_item.available_options) + [
                    "Custom value..."
                ]
                default_idx = (
                    preset_choices.index(selected_item.answer)
                    if selected_item.answer in selected_item.available_options
                    else len(preset_choices) - 1
                )
                picked = st.selectbox(
                    "Choose updated option",
                    options=preset_choices,
                    index=default_idx,
                    key=f"{key_prefix}_edit_option_{selected_item.question_id}",
                )
                chosen_option = "" if picked == "Custom value..." else picked

            custom_val = st.text_input(
                "Updated answer (leave blank to use selected option above)",
                value="" if chosen_option else selected_item.answer,
                key=f"{key_prefix}_edit_input_{selected_item.question_id}",
            ).strip()

            if st.button(
                "Update Answer & Re-evaluate",
                key=f"{key_prefix}_edit_apply",
                type="primary",
            ):
                new_answer = custom_val or chosen_option
                if not new_answer:
                    st.warning("Please provide an updated answer.")
                    return
                with st.spinner("Updating previous answer and re-evaluating..."):
                    updated_resp = services.pipeline.modify_clarification_answer(
                        response.context,
                        selected_item.question_id,
                        new_answer,
                        preview_before_execute=is_sql_preview_enabled(),
                        session=get_conversation_session(),
                    )
                set_active_response(updated_resp)
                st.rerun()


def render_correction_box(
    services: AppServices,
    response: PipelineResponse,
    *,
    key_prefix: str,
) -> None:
    """Allow user to apply a natural-language correction or refinement to the active context."""
    with st.form(key=f"{key_prefix}_correction_form", clear_on_submit=True):
        correction_text = st.text_input(
            "Refine or correct the request (optional)",
            placeholder="e.g., Actually make it top 5 instead, or exclude cancelled orders...",
            key=f"{key_prefix}_correction_input",
        ).strip()
        submitted = st.form_submit_button(
            "Apply Correction",
            use_container_width=False,
        )

    if submitted:
        if not correction_text:
            st.warning("Enter a correction or refinement before applying.")
            return
        with st.spinner("Applying correction and updating query..."):
            next_resp = services.pipeline.submit_correction(
                response.context,
                correction_text,
                preview_before_execute=is_sql_preview_enabled(),
                session=get_conversation_session(),
            )
        set_active_response(next_resp)
        st.rerun()

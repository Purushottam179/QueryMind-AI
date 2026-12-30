"""Clarification question cards with one-click suggested answer buttons."""

from __future__ import annotations

from html import escape

import streamlit as st

from backend.models import (
    AmbiguityAssessment,
    AmbiguityLevel,
    ClarificationAnswer,
    ClarificationQuestion,
    PipelineResponse,
)
from frontend.conversation_ui import (
    render_correction_box,
    render_editable_clarifications,
)
from frontend.nlu_ui import render_nlu_summary
from frontend.state import (
    AppServices,
    get_conversation_session,
    is_sql_preview_enabled,
    reset_conversation,
    set_active_response,
)
from frontend.styles import render_pill


_LEVEL_VARIANTS: dict[AmbiguityLevel, str] = {
    AmbiguityLevel.LOW: "success",
    AmbiguityLevel.MODERATE: "info",
    AmbiguityLevel.HIGH: "warn",
    AmbiguityLevel.VERY_HIGH: "error",
}

_ACTION_LABELS: dict[str, str] = {
    "proceed_to_sql": "Proceed to SQL Generation",
    "consider_clarification": "Moderate Caution",
    "ask_clarification": "Ask Relevant Questions",
}


def render_ambiguity_assessment_card(
    assessment: AmbiguityAssessment | None,
    *,
    show_factors: bool = True,
) -> None:
    """Display the 0-100 ambiguity score, band classification, explanation, and factor breakdown."""
    if assessment is None:
        return

    variant = _LEVEL_VARIANTS.get(assessment.level, "info")
    action_label = _ACTION_LABELS.get(assessment.recommended_action, assessment.recommended_action)
    pills = " ".join(
        [
            render_pill(f"Ambiguity Score: {assessment.score}/100", variant),
            render_pill(assessment.level.value, variant),
            render_pill(action_label, "info"),
        ]
    )

    with st.container(border=True):
        col_main, col_score = st.columns([3.5, 1])
        with col_main:
            st.markdown(
                f"**Intelligent Ambiguity Detection**  \n{pills}",
                unsafe_allow_html=True,
            )
            st.progress(max(0.0, min(1.0, assessment.score / 100.0)))
            if assessment.explanation:
                st.markdown(assessment.explanation)
        with col_score:
            st.metric(
                "Ambiguity Score",
                f"{assessment.score} / 100",
                delta=assessment.level.value,
                delta_color="inverse" if assessment.score >= 51 else "normal",
            )

        if show_factors and assessment.factors:
            factor_pills = " ".join(
                render_pill(f"{factor.label} (+{factor.points})", "warn")
                for factor in assessment.factors
            )
            st.markdown(factor_pills, unsafe_allow_html=True)
            for factor in assessment.factors:
                st.caption(f"• {factor.label} (+{factor.points}): {factor.reason}")

        if assessment.resolved_dimensions:
            resolved_str = ", ".join(
                dim.replace("_", " ").title() for dim in assessment.resolved_dimensions
            )
            st.caption(f"Resolved via clarification: {resolved_str}")


def _submit_single_answer(
    services: AppServices,
    response: PipelineResponse,
    question: ClarificationQuestion,
    answer_text: str,
) -> None:
    answer_obj = ClarificationAnswer(
        question_id=question.id,
        question_text=question.question,
        answer=answer_text,
        ambiguity_type=question.ambiguity_type,
        available_options=list(question.options),
    )
    with st.spinner("Updating conversation context and evaluating next step..."):
        next_resp = services.pipeline.submit_clarifications(
            response.context,
            [answer_obj],
            preview_before_execute=is_sql_preview_enabled(),
            session=get_conversation_session(),
        )
    set_active_response(next_resp)
    st.rerun()


def render_clarification_panel(
    services: AppServices, response: PipelineResponse
) -> None:
    """Render clarification question card with clickable suggested answer buttons."""
    analysis = response.ambiguity_analysis
    if analysis is None:
        return

    question = analysis.current_question or (
        analysis.questions[0] if analysis.questions else None
    )
    if question is None:
        return

    round_num = response.context.clarification_round + 1
    assessment = analysis.ambiguity_assessment or response.ambiguity_assessment
    pill_list = [render_pill(analysis.status.value, "warn")]
    if assessment is not None:
        pill_list.append(
            render_pill(
                f"Ambiguity {assessment.score}/100 · {assessment.level.value}",
                _LEVEL_VARIANTS.get(assessment.level, "warn"),
            )
        )
    pill_list.extend(
        render_pill(t.value.replace("_", " ").title(), "info")
        for t in analysis.ambiguity_types
    )
    pills = " ".join(pill_list)
    confidence_pct = int(round(analysis.confidence * 100))

    st.markdown(
        f"""
        <div class="clarification-banner">
            <div style="font-weight:700;font-size:1.05rem;margin-bottom:0.35rem;">
                Clarification Needed · Round {round_num} · Clarity {confidence_pct}%
            </div>
            <div style="font-size:0.93rem;color:#E2E8F0;margin-bottom:0.5rem;">{escape(analysis.summary)}</div>
            <div>{pills}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if analysis.unresolvable_reason:
        st.warning(f"Schema Notice: {analysis.unresolvable_reason}")

    render_editable_clarifications(
        services,
        response,
        key_prefix=f"clarify_panel_r{round_num}",
    )

    with st.container(border=True):
        st.markdown(
            f"#### {question.question}\n"
            + render_pill(
                question.ambiguity_type.value.replace("_", " ").title(), "info"
            ),
            unsafe_allow_html=True,
        )
        if question.rationale:
            st.caption(question.rationale)

        # Suggested Answer Buttons (one-click selection for non-SQL users)
        if question.options:
            st.caption("Suggested answers (click one to continue):")
            num_cols = min(len(question.options), 3)
            cols = st.columns(num_cols)
            for idx, option_text in enumerate(question.options):
                with cols[idx % num_cols]:
                    if st.button(
                        option_text,
                        key=f"clarify_opt_btn_r{round_num}_{question.id}_{idx}",
                        type="secondary",
                        use_container_width=True,
                    ):
                        _submit_single_answer(services, response, question, option_text)

        # Custom answer fallback
        if question.allow_custom_input or not question.options:
            with st.form(
                key=f"clarify_custom_form_r{round_num}_{question.id}",
                clear_on_submit=True,
            ):
                col_in, col_send = st.columns([4, 1])
                with col_in:
                    custom_val = st.text_input(
                        "Or type your own answer",
                        placeholder="e.g., Last 14 days, or products above $250...",
                        key=f"clarify_custom_input_r{round_num}_{question.id}",
                        label_visibility="collapsed",
                    ).strip()
                with col_send:
                    custom_sent = st.form_submit_button(
                        "Send Answer",
                        type="primary",
                        use_container_width=True,
                    )
            if custom_sent:
                if not custom_val:
                    st.warning("Please enter an answer or click a suggested answer above.")
                else:
                    _submit_single_answer(services, response, question, custom_val)

    col_reset, _ = st.columns([1, 3])
    with col_reset:
        if st.button("Reset Conversation", key=f"clarify_reset_r{round_num}", use_container_width=True):
            reset_conversation(services)
            st.rerun()

    render_correction_box(
        services,
        response,
        key_prefix=f"clarify_corr_r{round_num}",
    )
    render_nlu_summary(response.nlu_analysis or response.context.nlu_analysis, expanded=False)

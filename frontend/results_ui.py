"""SQL preview panel, results table, Plotly visualizations, explanation, and trace UI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.models import (
    ChartType,
    ExecutionStatus,
    PipelineResponse,
    QueryExecutionResult,
    ResultExplanation,
)
from frontend.conversation_ui import (
    render_correction_box,
    render_editable_clarifications,
)
from frontend.nlu_ui import render_nlu_summary
from frontend.optimization_ui import render_sql_optimization_panel
from frontend.state import (
    AppServices,
    get_conversation_session,
    reset_conversation,
    set_active_response,
)
from frontend.styles import render_pill
from utils.helpers import format_duration_ms


def render_sql_preview_panel(services: AppServices, response: PipelineResponse) -> None:
    """Display generated SQL, plain-English explanation, SQL preview editor, and Execute button."""
    validation = response.validation
    sql_gen = response.sql_generation
    if validation is None:
        return

    st.markdown(
        """
        <div class="sql-preview-banner">
            <div style="font-weight:700;font-size:1.05rem;color:#F8FAFC;margin-bottom:0.25rem;">
                SQL Generated & Validated — Ready for Review
            </div>
            <div style="font-size:0.9rem;color:#CBD5E1;">
                Review the plain-English explanation and SQL below before executing against the database.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pills = [
        render_pill("SQLGlot AST Valid", "success"),
        render_pill("Read-Only SELECT", "success"),
        render_pill(f"Dialect: {validation.dialect}", "info"),
    ]
    if validation.limit_applied is not None:
        pills.append(render_pill(f"LIMIT {validation.limit_applied}", "info"))
    if sql_gen:
        conf_pct = int(round(sql_gen.confidence * 100))
        pills.append(render_pill(f"Confidence: {conf_pct}%", "info"))
    st.markdown("".join(pills), unsafe_allow_html=True)

    if sql_gen and sql_gen.explanation:
        with st.container(border=True):
            st.markdown(f"**What this query does:** {sql_gen.explanation}")
            if sql_gen.tables_involved:
                st.caption(
                    "Tables used: " + ", ".join(sql_gen.tables_involved)
                    + (
                        " · Columns: " + ", ".join(sql_gen.columns_involved)
                        if sql_gen.columns_involved
                        else ""
                    )
                )

    edited_sql = st.text_area(
        "SQL Preview Editor (editable; validated by SQLGlot before execution)",
        value=validation.validated_sql,
        height=180,
        key=f"sql_preview_editor_{hash(validation.validated_sql)}",
    )

    col_exec, col_reset, _ = st.columns([2, 1, 2])
    with col_exec:
        execute_clicked = st.button(
            "▶ Execute Query",
            type="primary",
            use_container_width=True,
            key="sql_preview_execute_btn",
        )
    with col_reset:
        reset_clicked = st.button(
            "Reset",
            use_container_width=True,
            key="sql_preview_reset_btn",
        )

    if reset_clicked:
        reset_conversation(services)
        st.rerun()

    if execute_clicked:
        with st.spinner("Validating and executing SQL query..."):
            final_resp = services.pipeline.execute_previewed_sql(
                response,
                edited_sql=edited_sql,
                session=get_conversation_session(),
            )
        set_active_response(final_resp)
        st.rerun()

    has_opt_findings = bool(
        response.sql_optimization and response.sql_optimization.has_improvements
    )
    with st.expander(
        "SQL Optimization & Performance Review",
        expanded=has_opt_findings,
    ):
        render_sql_optimization_panel(services, response, key_prefix="preview_opt")


def render_results_panel(services: AppServices, response: PipelineResponse) -> None:
    """Render execution metrics, AI explanation, result table, Plotly charts, and SQL trace."""
    execution = response.execution
    validation = response.validation
    sql_gen = response.sql_generation

    if execution is None or validation is None:
        return

    df: pd.DataFrame = (
        execution.dataframe if execution.dataframe is not None else pd.DataFrame()
    )

    status_variant = (
        "success"
        if execution.status == ExecutionStatus.SUCCESS
        else ("warn" if execution.status == ExecutionStatus.EMPTY else "error")
    )
    st.markdown(
        render_pill(f"Execution Status: {execution.status.value}", status_variant)
        + render_pill(
            f"Execution Time: {format_duration_ms(execution.execution_time_ms)}",
            "info",
        )
        + render_pill(f"Returned Records: {execution.row_count:,}", "info"),
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Execution Status", execution.status.value)
    m2.metric("Execution Time", format_duration_ms(execution.execution_time_ms))
    m3.metric(
        "Returned Records",
        f"{execution.row_count:,}",
        delta="Truncated at limit" if execution.truncated else None,
    )
    m4.metric(
        "SQL Validation",
        "Validated" if validation.is_valid else "Blocked",
        delta=(
            f"Repaired x{sql_gen.repair_attempts}"
            if sql_gen and sql_gen.was_repaired
            else validation.dialect.upper()
        ),
    )

    if execution.truncated:
        st.warning(
            f"Result set reached the configured row cap ({services.sql_validator.max_rows} rows) and was truncated."
        )

    if response.result_explanation is not None:
        _render_explanation_card(response.result_explanation)

    tab_data, tab_viz, tab_sql, tab_opt, tab_trace = st.tabs(
        [
            "Result Table",
            "Interactive Visualizations",
            "SQL Preview & Editor",
            "⚡ SQL Optimization",
            "Pipeline Trace",
        ]
    )

    with tab_data:
        _render_data_tab(df, execution, response.context.original_question)

    with tab_viz:
        _render_visualization_tab(services, response, df)

    with tab_sql:
        _render_sql_tab(services, response)

    with tab_opt:
        render_sql_optimization_panel(services, response, key_prefix="results_opt")

    with tab_trace:
        _render_trace_tab(services, response)

    render_correction_box(
        services,
        response,
        key_prefix="results_correction",
    )


def _render_explanation_card(explanation: ResultExplanation) -> None:
    with st.container(border=True):
        source_pill = render_pill(
            "AI Result Explanation"
            if explanation.is_llm_generated
            else "Grounded Result Summary",
            "info",
        )
        st.markdown(f"{source_pill}", unsafe_allow_html=True)
        st.markdown(f"#### {explanation.summary}")
        if explanation.record_summary:
            st.caption(explanation.record_summary)

        if explanation.highest_value or explanation.lowest_value:
            c1, c2 = st.columns(2)
            with c1:
                if explanation.highest_value is not None:
                    hv = explanation.highest_value
                    st.metric(
                        label=f"Highest {hv.column.replace('_', ' ')}",
                        value=hv.value,
                        delta=hv.label,
                    )
            with c2:
                if explanation.lowest_value is not None:
                    lv = explanation.lowest_value
                    st.metric(
                        label=f"Lowest {lv.column.replace('_', ' ')}",
                        value=lv.value,
                        delta=lv.label,
                    )

        if explanation.key_observations:
            st.markdown("**Key Observations:**")
            for obs in explanation.key_observations:
                st.markdown(f"- {obs}")

        if explanation.important_trends:
            st.markdown("**Important Trends:**")
            for trend in explanation.important_trends:
                st.markdown(f"- {trend}")


def _render_visualization_tab(
    services: AppServices,
    response: PipelineResponse,
    df: pd.DataFrame,
) -> None:
    viz = response.visualization
    if df.empty:
        st.info("The query executed cleanly and returned 0 rows.")
        return

    cols = [str(c) for c in df.columns]
    chart_options = [ct for ct in ChartType]
    default_ct = viz.chart_type if viz else ChartType.AUTO

    with st.expander("Change Chart Type & Axes", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            selected_chart = st.selectbox(
                "Chart Type",
                options=chart_options,
                index=chart_options.index(default_ct)
                if default_ct in chart_options
                else 0,
                format_func=lambda ct: ct.value.replace("_", " ").title(),
                key="viz_override_type",
            )
        with c2:
            x_options = ["(Auto)"] + cols
            default_x = viz.x_column if viz and viz.x_column in cols else "(Auto)"
            x_choice = st.selectbox(
                "X Axis / Category",
                options=x_options,
                index=x_options.index(default_x),
                key="viz_override_x",
            )
        with c3:
            y_options = ["(Auto)"] + cols
            default_y = viz.y_column if viz and viz.y_column in cols else "(Auto)"
            y_choice = st.selectbox(
                "Y Axis / Metric",
                options=y_options,
                index=y_options.index(default_y),
                key="viz_override_y",
            )
        with c4:
            color_options = ["(None)"] + cols
            default_color = (
                viz.color_column if viz and viz.color_column in cols else "(None)"
            )
            color_choice = st.selectbox(
                "Group / Color By",
                options=color_options,
                index=color_options.index(default_color),
                key="viz_override_color",
            )

        if selected_chart != default_ct or (
            (x_choice != "(Auto)" and x_choice != (viz.x_column if viz else None))
            or (y_choice != "(Auto)" and y_choice != (viz.y_column if viz else None))
            or (
                color_choice != "(None)"
                and color_choice != (viz.color_column if viz else None)
            )
        ):
            viz = services.pipeline.revisualize(
                response,
                chart_type=selected_chart,
                x_column=None if x_choice == "(Auto)" else x_choice,
                y_column=None if y_choice == "(Auto)" else y_choice,
                color_column=None if color_choice == "(None)" else color_choice,
            )

    if viz is None:
        st.dataframe(df, use_container_width=True)
        return

    if viz.summary_insight:
        st.info(viz.summary_insight)
    if viz.rationale:
        st.caption(f"Chart selection: {viz.rationale}")

    plotly_config = {"displayModeBar": True, "responsive": True}
    if viz.chart_type == ChartType.KPI and viz.kpi_value is not None:
        st.metric(label=viz.kpi_label or viz.title, value=viz.kpi_value)
        if viz.figure is not None:
            st.plotly_chart(viz.figure, use_container_width=True, config=plotly_config)
    elif viz.figure is not None:
        st.plotly_chart(viz.figure, use_container_width=True, config=plotly_config)
    else:
        st.info("No chart generated for this dataset. Showing tabular results.")
        st.dataframe(df, use_container_width=True, hide_index=True)

    st.download_button(
        label="Download Results as CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="query_results.csv",
        mime="text/csv",
        key="download_csv_viz",
    )


def _render_data_tab(
    df: pd.DataFrame, execution: QueryExecutionResult, question: str
) -> None:
    if execution.summary_message:
        if execution.is_empty:
            st.info(execution.summary_message)
        else:
            st.caption(execution.summary_message)

    st.dataframe(df, use_container_width=True, hide_index=True)

    if not df.empty:
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Results as CSV",
            data=csv_bytes,
            file_name="query_results.csv",
            mime="text/csv",
            key="download_csv_table",
        )

    numeric_df = df.select_dtypes(include="number")
    if not numeric_df.empty and len(df) > 1:
        with st.expander("Numeric Summary Statistics", expanded=False):
            st.dataframe(numeric_df.describe().T, use_container_width=True)

    with st.expander("Execution Metadata", expanded=False):
        st.json(execution.metadata_dict())


def _render_sql_tab(services: AppServices, response: PipelineResponse) -> None:
    validation = response.validation
    sql_gen = response.sql_generation
    if validation is None:
        return

    pills: list[str] = [
        render_pill(
            "SQLGlot AST Valid" if validation.is_valid else "Validation Failed",
            "success" if validation.is_valid else "error",
        ),
        render_pill(f"Dialect: {validation.dialect}", "info"),
        render_pill("Read-Only SELECT", "success"),
    ]
    if validation.limit_applied is not None:
        pills.append(render_pill(f"LIMIT {validation.limit_applied}", "info"))
    if validation.bind_params:
        pills.append(
            render_pill(f"Parameterized ({len(validation.bind_params)} bind)", "success")
        )
    if sql_gen:
        confidence_pct = int(round(sql_gen.confidence * 100))
        pills.append(
            render_pill(
                f"Confidence: {confidence_pct}% ({sql_gen.uncertainty_level} uncertainty)",
                "success" if sql_gen.uncertainty_level == "low" else "warn",
            )
        )
        if sql_gen.was_repaired:
            pills.append(
                render_pill(f"Auto-Repaired ({sql_gen.repair_attempts}x)", "warn")
            )

    st.markdown("".join(pills), unsafe_allow_html=True)

    if sql_gen and sql_gen.explanation:
        st.markdown(f"**Query Explanation:** {sql_gen.explanation}")
    if sql_gen and sql_gen.tables_involved:
        st.markdown(
            "**Tables Involved:** "
            + ", ".join(f"`{t}`" for t in sql_gen.tables_involved)
        )
    if sql_gen and sql_gen.columns_involved:
        st.markdown(
            "**Columns Involved:** "
            + ", ".join(f"`{c}`" for c in sql_gen.columns_involved)
        )
    if sql_gen and sql_gen.uncertainty_indicators:
        st.warning(
            "Uncertainty Notes: " + " | ".join(sql_gen.uncertainty_indicators)
        )
    if sql_gen and sql_gen.assumptions:
        st.caption("Assumptions: " + " | ".join(sql_gen.assumptions))

    for warning in validation.warnings:
        st.caption(f"Note: {warning}")

    edited_sql = st.text_area(
        "SQL Preview Editor (validated by SQLGlot before execution)",
        value=validation.validated_sql,
        height=175,
        key="sql_manual_editor",
    )
    if st.button("▶ Execute Query", type="primary", key="sql_tab_rerun_btn"):
        with st.spinner("Validating AST and running SQL..."):
            rerun_resp = services.pipeline.rerun_sql(
                edited_sql,
                question=response.context.original_question,
                context=response.context,
                session=get_conversation_session(),
            )
        set_active_response(rerun_resp)
        st.rerun()


def _render_trace_tab(services: AppServices, response: PipelineResponse) -> None:
    st.markdown(
        render_pill(f"Clarification Status: {response.clarification_status.value}", "success"),
        unsafe_allow_html=True,
    )
    st.markdown(f"**Original Question:** {response.context.original_question}")
    if response.context.selected_interpretation is not None:
        st.markdown(
            f"**Selected Interpretation:** {response.context.selected_interpretation.title}"
            + (
                f" — {response.context.selected_interpretation.description}"
                if response.context.selected_interpretation.description
                else ""
            )
        )
    st.markdown(f"**Combined Request:** {response.context.enriched_question}")
    if response.context.clarification_history:
        render_editable_clarifications(
            services,
            response,
            key_prefix="results_trace",
        )
    else:
        st.caption("No clarification rounds were needed; query was immediately READY_FOR_SQL.")

    if response.context.corrections:
        st.markdown(
            "**User Corrections:** " + "; ".join(response.context.corrections)
        )

    if response.validation and response.validation.referenced_tables:
        st.markdown(
            "**Tables Queried:** "
            + ", ".join(f"`{t}`" for t in response.validation.referenced_tables)
        )
    assessment = (
        response.ambiguity_assessment
        or response.context.ambiguity_assessment
        or (
            response.context.last_ambiguity_analysis.ambiguity_assessment
            if response.context.last_ambiguity_analysis
            else None
        )
    )
    if assessment is not None:
        st.markdown(
            f"**Ambiguity Score:** `{assessment.score}/100` (**{assessment.level.value}**) — {assessment.explanation}"
        )
        if assessment.factors:
            for factor in assessment.factors:
                st.caption(f"• {factor.label} (+{factor.points}): {factor.reason}")
    if response.context.last_ambiguity_analysis:
        st.caption(
            f"Clarification Engine summary: {response.context.last_ambiguity_analysis.summary}"
        )
    render_nlu_summary(response.nlu_analysis or response.context.nlu_analysis, expanded=False)

    if response.context.turns:
        with st.expander(f"Conversation Turn Log ({len(response.context.turns)})", expanded=False):
            for turn in response.context.turns:
                st.markdown(
                    f"- **#{turn.turn_id} [{turn.role} / {turn.turn_type}]**: {turn.content}"
                )

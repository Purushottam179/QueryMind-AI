"""Side-by-side SQL Optimization comparison, explanation, index advice, and gated execution UI."""

from __future__ import annotations

from html import escape

import streamlit as st

from backend.models import OptimizationCategory, OptimizationSeverity, PipelineResponse
from frontend.state import AppServices, get_conversation_session, set_active_response
from frontend.styles import render_pill

_CATEGORY_LABELS: dict[OptimizationCategory, str] = {
    OptimizationCategory.UNNECESSARY_JOIN: "Unnecessary Join",
    OptimizationCategory.REDUNDANT_CONDITION: "Redundant Condition",
    OptimizationCategory.INEFFICIENT_STRUCTURE: "Inefficient Structure",
    OptimizationCategory.EXPENSIVE_OPERATION: "Expensive Operation",
    OptimizationCategory.ALTERNATIVE_STRUCTURE: "Alternative Structure",
}

_SEVERITY_VARIANTS: dict[OptimizationSeverity, str] = {
    OptimizationSeverity.HIGH: "error",
    OptimizationSeverity.MEDIUM: "warn",
    OptimizationSeverity.LOW: "info",
    OptimizationSeverity.INFO: "info",
}


def render_sql_optimization_panel(
    services: AppServices,
    response: PipelineResponse,
    *,
    key_prefix: str = "opt",
) -> None:
    """Display Original vs Optimized SQL side-by-side with findings, indexes, and safe execution."""
    opt = response.sql_optimization

    if opt is None:
        st.caption(
            "Analyze the generated SQL for unnecessary joins, redundant filters, expensive scans, "
            "index recommendations, and safer structural alternatives."
        )
        if st.button(
            "⚡ Analyze & Optimize SQL",
            key=f"{key_prefix}_run_btn",
            type="secondary",
        ):
            with st.spinner("Analyzing SQL query structure and security validation..."):
                updated = services.pipeline.optimize_sql(response)
            set_active_response(updated)
            st.rerun()
        return

    pills = [
        render_pill(
            "Optimized SQL Validated" if opt.is_optimized_valid else "Optimized SQL Blocked",
            "success" if opt.is_optimized_valid else "error",
        ),
        render_pill("Not Auto-Executed", "info"),
        render_pill("AI + AST Analysis" if opt.is_llm_assisted else "AST Static Review", "info"),
        render_pill(
            f"{len(opt.findings)} Suggestion(s) · {len(opt.index_recommendations)} Index(es)",
            "warn" if opt.has_improvements else "success",
        ),
    ]
    st.markdown(" ".join(pills), unsafe_allow_html=True)

    if not opt.is_optimized_valid:
        st.error(opt.summary or "Optimized SQL failed security validation.")
    elif opt.has_improvements:
        st.info(opt.summary)
    else:
        st.success(opt.summary)

    # Side-by-side Original vs Optimized SQL comparison
    col_orig, col_opt = st.columns(2)
    with col_orig:
        st.markdown("**Original Generated SQL**")
        st.code(opt.original_sql, language="sql")
    with col_opt:
        st.markdown("**Optimized SQL (Validated Before Execution)**")
        st.code(opt.optimized_sql, language="sql")

    edited_optimized = st.text_area(
        "Review or refine optimized SQL before explicit execution (re-validated via SQLGlot):",
        value=opt.optimized_sql,
        height=135,
        key=f"{key_prefix}_editor_{abs(hash(opt.optimized_sql))}",
    )

    if opt.validation_errors:
        for err in opt.validation_errors:
            st.error(f"Validation check: {err}")

    col_exec, col_reopt, _ = st.columns([2, 1.5, 2])
    with col_exec:
        if st.button(
            "▶ Validate & Execute Optimized SQL",
            key=f"{key_prefix}_exec_btn",
            type="primary",
            disabled=not bool(edited_optimized.strip()),
            use_container_width=True,
        ):
            with st.spinner("Running security validation and executing optimized SQL..."):
                exec_resp = services.pipeline.execute_optimized_sql(
                    response,
                    edited_optimized_sql=edited_optimized,
                    session=get_conversation_session(),
                )
            set_active_response(exec_resp)
            st.rerun()

    with col_reopt:
        if st.button(
            "↻ Re-run Optimization",
            key=f"{key_prefix}_rerun_opt_btn",
            use_container_width=True,
        ):
            with st.spinner("Refreshing SQL optimization analysis..."):
                updated = services.pipeline.optimize_sql(
                    response,
                    sql_override=edited_optimized,
                )
            set_active_response(updated)
            st.rerun()

    if opt.findings:
        st.markdown("**Optimization Suggestions & Explanations**")
        for finding in opt.findings:
            cat_label = _CATEGORY_LABELS.get(finding.category, finding.category.value)
            sev_variant = _SEVERITY_VARIANTS.get(finding.severity, "info")
            with st.container(border=True):
                badges = " ".join(
                    [
                        render_pill(cat_label, sev_variant),
                        render_pill(finding.severity.value.upper(), sev_variant),
                        render_pill(finding.source.upper(), "info"),
                    ]
                )
                st.markdown(
                    f"{badges}  \n**{escape(finding.title)}**",
                    unsafe_allow_html=True,
                )
                st.markdown(finding.explanation)
                if finding.expected_impact:
                    st.caption(f"Expected Impact: {finding.expected_impact}")

    if opt.index_recommendations:
        st.markdown("**Recommended Indexes (Advisory Only — Not Executed Automatically)**")
        for idx_rec in opt.index_recommendations:
            with st.container(border=True):
                st.markdown(
                    f"**`{escape(idx_rec.table_name)}`** ({', '.join(idx_rec.columns)}) — {idx_rec.rationale}"
                )
                st.code(idx_rec.create_statement, language="sql")

    if opt.alternative_structures:
        st.markdown("**Alternative SQL Structures**")
        for alt in opt.alternative_structures:
            st.markdown(f"- {alt}")

"""Reusable Streamlit component for displaying Natural Language Understanding (NLU) output."""

from __future__ import annotations

import streamlit as st

from backend.models import NLUAnalysis
from frontend.styles import render_pill


def render_nlu_summary(nlu: NLUAnalysis | None, *, expanded: bool = False) -> None:
    """Render structured pre-SQL NLU breakdown and raw JSON view."""
    if nlu is None:
        return

    with st.expander(
        f"Natural Language Understanding (Intent: {nlu.user_intent})",
        expanded=expanded,
    ):
        tab_summary, tab_json = st.tabs(["Semantic Breakdown", "Structured JSON"])

        with tab_summary:
            pills: list[str] = [render_pill(f"Intent: {nlu.user_intent}", "info")]
            for tbl in nlu.required_tables:
                pills.append(render_pill(f"Table: {tbl}", "success"))
            if nlu.missing_information:
                pills.append(
                    render_pill(f"Missing Info: {len(nlu.missing_information)}", "warn")
                )
            if nlu.ambiguous_expressions:
                pills.append(
                    render_pill(
                        f"Ambiguous Terms: {len(nlu.ambiguous_expressions)}", "warn"
                    )
                )
            st.markdown("".join(pills), unsafe_allow_html=True)

            if nlu.intent_summary:
                st.markdown(f"**Summary:** {nlu.intent_summary}")
            if nlu.relevant_columns:
                st.markdown(
                    "**Relevant Columns:** "
                    + ", ".join(f"`{col}`" for col in nlu.relevant_columns)
                )
            if nlu.aggregations:
                agg_desc = "; ".join(
                    f"{a.function}({a.target_column or a.metric_concept or '*'})"
                    for a in nlu.aggregations
                )
                st.markdown(f"**Aggregations:** {agg_desc}")
            if nlu.filters:
                filter_desc = "; ".join(
                    f.description
                    or f"{f.column or f.concept} {f.operator} {f.value or '?'}"
                    for f in nlu.filters
                )
                st.markdown(f"**Filters:** {filter_desc}")
            if nlu.sorting:
                sort_label = nlu.sorting.sort_by or "unspecified metric"
                st.markdown(
                    f"**Sorting:** {sort_label} ({nlu.sorting.direction}, "
                    f"limit={nlu.sorting.limit if nlu.sorting.limit is not None else 'unspecified'})"
                )
            if nlu.date_time_constraints:
                dt_desc = "; ".join(
                    f"`{d.expression}` → {d.target_column or 'date'} ({d.granularity or 'unspecified'})"
                    for d in nlu.date_time_constraints
                )
                st.markdown(f"**Date/Time Constraints:** {dt_desc}")
            if nlu.missing_information:
                st.markdown(
                    "**Missing Information:** " + "; ".join(nlu.missing_information)
                )
            if nlu.ambiguous_expressions:
                amb_desc = "; ".join(
                    f"`{a.expression}` ({a.ambiguity_reason})"
                    for a in nlu.ambiguous_expressions
                )
                st.markdown(f"**Ambiguous Expressions:** {amb_desc}")

        with tab_json:
            st.json(nlu.to_json_dict())

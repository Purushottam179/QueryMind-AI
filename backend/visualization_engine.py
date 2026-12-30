"""Result Visualization Engine producing intelligent interactive Plotly charts from Pandas."""

from __future__ import annotations

import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from backend.models import ChartType, VisualizationSpec
from prompts.visualization_prompts import infer_chart_title, summarize_dataframe_insight

_COLOR_SEQUENCE = [
    "#3B82F6",
    "#38BDF8",
    "#10B981",
    "#F59E0B",
    "#A855F7",
    "#EC4899",
    "#14B8A6",
]

_YEAR_MONTH_PATTERN = re.compile(r"^\d{4}-\d{2}$")
_DATE_COL_NAME_HINTS = ("date", "month", "week", "year", "day", "time", "quarter")
_ID_COL_HINTS = ("_id", "id")
_PIE_KEYWORDS = (
    "share",
    "proportion",
    "percentage",
    "breakdown",
    "mix",
    "split",
    "distribution",
    "composition",
)
_SCATTER_KEYWORDS = (
    " vs ",
    "versus",
    "against",
    "correlation",
    "relationship",
    "scatter",
)
_AREA_KEYWORDS = ("area chart", "cumulative")


def _humanize_label(col_name: str | None) -> str | None:
    if not col_name:
        return None
    return col_name.replace("_", " ").strip().title()


def _is_id_column(col_name: str) -> bool:
    lower = col_name.lower()
    return lower == "id" or lower.endswith(_ID_COL_HINTS)


def _is_temporal_series(df: pd.DataFrame, col_name: str) -> bool:
    series = df[col_name]
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    non_null = series.dropna().astype(str)
    if non_null.empty:
        return False
    if all(_YEAR_MONTH_PATTERN.match(val.strip()) for val in non_null.head(20)):
        return True
    lower = col_name.lower()
    return (
        any(hint in lower for hint in _DATE_COL_NAME_HINTS)
        and not pd.api.types.is_numeric_dtype(series)
    )


class VisualizationEngine:
    """Profiles Pandas DataFrames and builds interactive Plotly visualizations."""

    def recommend_and_build(
        self,
        df: pd.DataFrame | None,
        *,
        question: str = "",
        override_chart_type: ChartType | None = None,
        x_column: str | None = None,
        y_column: str | None = None,
        color_column: str | None = None,
    ) -> VisualizationSpec:
        """Select optimal chart type (or honor override) and render interactive Plotly Figure."""
        if df is None or df.empty:
            return VisualizationSpec(
                chart_type=ChartType.TABLE_ONLY,
                title="No Results to Visualize",
                is_chart_suitable=False,
                rationale="Query returned zero rows; no chart generated.",
                summary_insight="Query returned 0 rows.",
            )

        temporal_cols, numeric_cols, categorical_cols, id_cols = self._profile_columns(df)
        requested_type = override_chart_type or ChartType.AUTO

        if requested_type == ChartType.AUTO:
            chart_type, x_col, y_col, color_col, rationale = self._auto_select(
                df,
                question=question,
                temporal_cols=temporal_cols,
                numeric_cols=numeric_cols,
                categorical_cols=categorical_cols,
                id_cols=id_cols,
            )
        else:
            chart_type = requested_type
            x_col, y_col, color_col = self._resolve_override_axes(
                df,
                chart_type=chart_type,
                x_column=x_column,
                y_column=y_column,
                color_column=color_column,
                temporal_cols=temporal_cols,
                numeric_cols=numeric_cols,
                categorical_cols=categorical_cols,
            )
            rationale = f"User selected {chart_type.value.replace('_', ' ')} chart."

        title = infer_chart_title(question, chart_type, x_col, y_col)
        insight = summarize_dataframe_insight(df, x_col, y_col)

        if chart_type == ChartType.TABLE_ONLY:
            return VisualizationSpec(
                chart_type=ChartType.TABLE_ONLY,
                title=title,
                x_column=x_col,
                y_column=y_col,
                color_column=color_col,
                is_chart_suitable=False,
                figure=None,
                rationale=rationale,
                summary_insight=insight,
            )

        if chart_type == ChartType.KPI and y_col and y_col in df.columns:
            raw_val = df[y_col].iloc[0]
            formatted_val = (
                f"{raw_val:,.2f}"
                if isinstance(raw_val, float) and not raw_val.is_integer()
                else f"{int(raw_val):,}" if isinstance(raw_val, (int, float)) else str(raw_val)
            )
            fig = self._build_kpi_figure(formatted_val, title)
            return VisualizationSpec(
                chart_type=ChartType.KPI,
                title=title,
                y_column=y_col,
                y_label=_humanize_label(y_col),
                is_chart_suitable=True,
                figure=fig,
                rationale=rationale,
                kpi_value=formatted_val,
                kpi_label=title,
                summary_insight=insight,
            )

        x_label = _humanize_label(x_col)
        y_label = (
            "Count"
            if chart_type == ChartType.HISTOGRAM
            else _humanize_label(y_col)
        )

        fig = self._build_plotly_figure(
            df,
            chart_type=chart_type,
            title=title,
            x_col=x_col,
            y_col=y_col,
            color_col=color_col,
            x_label=x_label,
            y_label=y_label,
        )
        return VisualizationSpec(
            chart_type=chart_type,
            title=title,
            x_column=x_col,
            y_column=y_col,
            color_column=color_col,
            x_label=x_label,
            y_label=y_label,
            is_chart_suitable=fig is not None,
            figure=fig,
            rationale=rationale,
            summary_insight=insight,
        )

    def _profile_columns(
        self, df: pd.DataFrame
    ) -> tuple[list[str], list[str], list[str], list[str]]:
        temporal_cols: list[str] = []
        numeric_cols: list[str] = []
        categorical_cols: list[str] = []
        id_cols: list[str] = []

        for col in df.columns:
            col_str = str(col)
            if _is_temporal_series(df, col_str):
                temporal_cols.append(col_str)
            elif pd.api.types.is_numeric_dtype(df[col_str]) and not pd.api.types.is_bool_dtype(
                df[col_str]
            ):
                if _is_id_column(col_str):
                    id_cols.append(col_str)
                elif not df[col_str].dropna().empty:
                    numeric_cols.append(col_str)
            else:
                categorical_cols.append(col_str)

        return temporal_cols, numeric_cols, categorical_cols, id_cols

    def _auto_select(
        self,
        df: pd.DataFrame,
        *,
        question: str,
        temporal_cols: list[str],
        numeric_cols: list[str],
        categorical_cols: list[str],
        id_cols: list[str],
    ) -> tuple[ChartType, str | None, str | None, str | None, str]:
        row_count = len(df)
        q_lower = f" {question.lower()} "

        if not numeric_cols:
            return (
                ChartType.TABLE_ONLY,
                None,
                None,
                None,
                "Dataset contains text/identifier columns without numeric metrics; chart skipped.",
            )

        if row_count == 1:
            if len(numeric_cols) == 1 and not categorical_cols and not temporal_cols and not id_cols:
                return (
                    ChartType.KPI,
                    None,
                    numeric_cols[0],
                    None,
                    "Single aggregate metric returned; rendered as a KPI summary card.",
                )
            return (
                ChartType.TABLE_ONLY,
                None,
                None,
                None,
                "Single multi-column record returned; table view is clearest and no chart generated.",
            )

        # Scatter intent ("price vs quantity", "correlation", etc.) takes precedence when >=2 numeric cols exist
        if len(numeric_cols) >= 2 and row_count >= 4 and (
            any(kw in q_lower for kw in _SCATTER_KEYWORDS)
            or (not categorical_cols and not temporal_cols)
        ):
            color_col = (
                categorical_cols[0]
                if categorical_cols and df[categorical_cols[0]].nunique() <= 10
                else None
            )
            return (
                ChartType.SCATTER,
                numeric_cols[0],
                numeric_cols[1],
                color_col,
                f"Comparing numeric variables '{numeric_cols[0]}' vs '{numeric_cols[1]}'; selected scatter plot.",
            )

        # Temporal trend -> Line (or Area if explicitly requested)
        if temporal_cols and numeric_cols and row_count > 1:
            x_col = temporal_cols[0]
            y_col = numeric_cols[0]
            color_col = (
                categorical_cols[0]
                if categorical_cols and df[categorical_cols[0]].nunique() <= 8
                else None
            )
            chosen_type = (
                ChartType.AREA
                if any(kw in q_lower for kw in _AREA_KEYWORDS)
                else ChartType.LINE
            )
            return (
                chosen_type,
                x_col,
                y_col,
                color_col,
                f"Detected temporal column '{x_col}' with numeric metric '{y_col}'; selected {chosen_type.value} chart.",
            )

        # Categorical + numeric -> Pie (for distribution/share) or Grouped Bar / Bar
        if categorical_cols and numeric_cols:
            x_col = categorical_cols[0]
            y_col = numeric_cols[0]
            unique_x = df[x_col].nunique()

            if len(categorical_cols) >= 2 and df[categorical_cols[1]].nunique() <= 8 and unique_x <= 25:
                return (
                    ChartType.GROUPED_BAR,
                    x_col,
                    y_col,
                    categorical_cols[1],
                    f"Detected category '{x_col}', breakdown '{categorical_cols[1]}', and metric '{y_col}'; selected grouped bar chart.",
                )

            if (
                any(kw in q_lower for kw in _PIE_KEYWORDS)
                and 2 <= unique_x <= 10
                and unique_x == row_count
                and (df[y_col].dropna() >= 0).all()
            ):
                return (
                    ChartType.PIE,
                    x_col,
                    y_col,
                    None,
                    f"Question asks for distribution/share across {row_count} categories; selected pie chart.",
                )

            if 2 <= unique_x <= 30 and row_count <= 30:
                return (
                    ChartType.BAR,
                    x_col,
                    y_col,
                    None,
                    f"Categorical breakdown '{x_col}' vs numeric metric '{y_col}'; selected bar chart.",
                )

        # Single numeric distribution -> Histogram
        if len(numeric_cols) == 1 and row_count >= 5 and df[numeric_cols[0]].nunique() >= 3:
            return (
                ChartType.HISTOGRAM,
                numeric_cols[0],
                None,
                None,
                f"Numeric distribution '{numeric_cols[0]}' across {row_count} rows; selected histogram.",
            )

        return (
            ChartType.TABLE_ONLY,
            None,
            None,
            None,
            "Dataset shape is unsuitable for automatic charting; displaying table view instead.",
        )

    def _resolve_override_axes(
        self,
        df: pd.DataFrame,
        *,
        chart_type: ChartType,
        x_column: str | None,
        y_column: str | None,
        color_column: str | None,
        temporal_cols: list[str],
        numeric_cols: list[str],
        categorical_cols: list[str],
    ) -> tuple[str | None, str | None, str | None]:
        cols = [str(c) for c in df.columns]
        non_numeric = temporal_cols + categorical_cols

        if chart_type == ChartType.SCATTER and len(numeric_cols) >= 2:
            default_x = numeric_cols[0]
            default_y = numeric_cols[1]
        else:
            default_x = non_numeric[0] if non_numeric else cols[0]
            default_y = numeric_cols[0] if numeric_cols else cols[-1]

        x_col = x_column if x_column in cols else default_x
        y_col = y_column if y_column in cols else default_y
        color_col = color_column if color_column in cols and color_column != x_col else None

        if chart_type == ChartType.KPI:
            return None, y_col, None
        if chart_type == ChartType.HISTOGRAM:
            hist_col = x_column if x_column in cols else (numeric_cols[0] if numeric_cols else cols[0])
            return hist_col, None, color_col
        return x_col, y_col, color_col

    def _build_kpi_figure(self, formatted_value: str, label: str) -> go.Figure:
        fig = go.Figure()
        fig.add_annotation(
            text=f"<b>{formatted_value}</b>",
            x=0.5,
            y=0.48,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"size": 44, "color": "#38BDF8"},
        )
        fig.add_annotation(
            text=label,
            x=0.5,
            y=0.76,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"size": 15, "color": "#94A3B8"},
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(17, 24, 39, 0.85)",
            plot_bgcolor="rgba(17, 24, 39, 0.85)",
            height=220,
            margin={"l": 20, "r": 20, "t": 20, "b": 20},
            xaxis={"visible": False},
            yaxis={"visible": False},
        )
        return fig

    def _build_plotly_figure(
        self,
        df: pd.DataFrame,
        *,
        chart_type: ChartType,
        title: str,
        x_col: str | None,
        y_col: str | None,
        color_col: str | None,
        x_label: str | None,
        y_label: str | None,
    ) -> go.Figure | None:
        plot_df = df.copy()
        if chart_type in (ChartType.LINE, ChartType.AREA) and x_col:
            plot_df = plot_df.sort_values(by=x_col)

        labels: dict[str, str] = {}
        if x_col and x_label:
            labels[x_col] = x_label
        if y_col and y_label:
            labels[y_col] = y_label
        if color_col:
            labels[color_col] = _humanize_label(color_col) or color_col

        fig: go.Figure | None = None
        if chart_type == ChartType.LINE and x_col and y_col:
            fig = px.line(
                plot_df,
                x=x_col,
                y=y_col,
                color=color_col,
                markers=True,
                title=title,
                labels=labels,
                color_discrete_sequence=_COLOR_SEQUENCE,
            )
        elif chart_type == ChartType.AREA and x_col and y_col:
            fig = px.area(
                plot_df,
                x=x_col,
                y=y_col,
                color=color_col,
                title=title,
                labels=labels,
                color_discrete_sequence=_COLOR_SEQUENCE,
            )
        elif chart_type in (ChartType.BAR, ChartType.GROUPED_BAR) and x_col and y_col:
            use_horizontal = len(plot_df) > 10 and color_col is None
            if use_horizontal:
                fig = px.bar(
                    plot_df,
                    x=y_col,
                    y=x_col,
                    orientation="h",
                    title=title,
                    labels=labels,
                    color_discrete_sequence=_COLOR_SEQUENCE,
                )
            else:
                fig = px.bar(
                    plot_df,
                    x=x_col,
                    y=y_col,
                    color=color_col,
                    barmode="group" if chart_type == ChartType.GROUPED_BAR else "relative",
                    title=title,
                    labels=labels,
                    color_discrete_sequence=_COLOR_SEQUENCE,
                )
        elif chart_type == ChartType.PIE and x_col and y_col:
            fig = px.pie(
                plot_df,
                names=x_col,
                values=y_col,
                hole=0.38,
                title=title,
                labels=labels,
                color_discrete_sequence=_COLOR_SEQUENCE,
            )
            fig.update_traces(textposition="inside", textinfo="percent+label")
        elif chart_type == ChartType.SCATTER and x_col and y_col:
            fig = px.scatter(
                plot_df,
                x=x_col,
                y=y_col,
                color=color_col,
                title=title,
                labels=labels,
                color_discrete_sequence=_COLOR_SEQUENCE,
            )
        elif chart_type == ChartType.HISTOGRAM and x_col:
            fig = px.histogram(
                plot_df,
                x=x_col,
                color=color_col,
                title=title,
                labels=labels,
                color_discrete_sequence=_COLOR_SEQUENCE,
            )

        if fig is not None:
            layout_kwargs: dict[str, object] = {
                "template": "plotly_dark",
                "paper_bgcolor": "rgba(17, 24, 39, 0.88)",
                "plot_bgcolor": "rgba(15, 23, 42, 0.72)",
                "font": {"color": "#F8FAFC", "family": "Inter, sans-serif"},
                "height": 450,
                "margin": {"l": 45, "r": 24, "t": 60, "b": 48},
                "legend": {"orientation": "h", "yanchor": "bottom", "y": -0.28},
                "hovermode": "x unified" if chart_type in (ChartType.LINE, ChartType.AREA) else "closest",
            }
            if chart_type != ChartType.PIE:
                if chart_type in (ChartType.BAR, ChartType.GROUPED_BAR) and len(plot_df) > 10 and color_col is None:
                    layout_kwargs["xaxis_title"] = y_label
                    layout_kwargs["yaxis_title"] = x_label
                else:
                    if x_label:
                        layout_kwargs["xaxis_title"] = x_label
                    if y_label:
                        layout_kwargs["yaxis_title"] = y_label
            fig.update_layout(**layout_kwargs)
        return fig

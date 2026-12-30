"""Intelligent Ambiguity Detection Mechanism calculating a 0-100 risk score and classification."""

from __future__ import annotations

import re

from backend.models import (
    AmbiguityAssessment,
    AmbiguityDimensionBreakdown,
    AmbiguityLevel,
    AmbiguityType,
    ClarificationAnswer,
    ClarificationQuestion,
    DatabaseSchema,
    NLUAnalysis,
    classify_ambiguity_score,
)

# Stopwords ignored during schema entity alignment checks.
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "can", "could",
    "data", "describe", "display", "each", "find", "for", "from", "get", "give",
    "have", "how", "i", "in", "info", "information", "is", "it", "list", "many",
    "me", "more", "my", "need", "of", "on", "or", "out", "please", "provide",
    "query", "records", "report", "return", "rows", "see", "select", "show",
    "some", "table", "tell", "that", "the", "their", "them", "these", "they",
    "this", "those", "to", "want", "what", "when", "where", "which", "who",
    "with", "would",
}

_RANKING_TERMS_RE = re.compile(
    r"\b(?:top|best|worst|leading|highest|lowest|biggest|largest|smallest|rank|ranked|ranking|bottom|performed better)\b"
    r"|(?<!\bat\s)\b(?:most|least)\b",
    re.IGNORECASE,
)
_EXPLICIT_LIMIT_RE = re.compile(
    r"\b(?:top|bottom|first|last|limit)\s+(\d+)\b"
    r"|\b(\d+)\s+(?:[a-z_]+\s+){0,2}(?:customers|orders|products|items|rows|records|cities)\b",
    re.IGNORECASE,
)
_EXPLICIT_RANK_METRIC_RE = re.compile(
    r"\b(?:by|based on|ordered by|sorted by|ranked by)\s+(?:total\s+|avg\s+|average\s+|sum\s+of\s+|count\s+of\s+)?([a-z_]+(?:\s+[a-z_]+)?)\b"
    r"|\bmost\s+(expensive|cheap|recent|popular)\b"
    r"|\b(?:highest|lowest)[ -](?:priced|price|cost|amount|stock|value|revenue|spending)\b",
    re.IGNORECASE,
)
_COMPARISON_TERMS_RE = re.compile(
    r"\b(better|worse|faster|slower|higher|lower|compared|versus|vs\.?|outperform|underperform|growth|change|difference)\b",
    re.IGNORECASE,
)

_VAGUE_DATE_RE = re.compile(
    r"\b(recent|recently|lately|nowadays|current|currently|past few days|last few days|soon|earlier)\b",
    re.IGNORECASE,
)
_RELATIVE_CALENDAR_RE = re.compile(
    r"\b(last month|last week|last quarter|last year|previous month|previous week|this month|this quarter|this year|ytd|mtd)\b",
    re.IGNORECASE,
)
_EXPLICIT_DATE_WINDOW_RE = re.compile(
    r"\blast\s+\d+\s+(?:day|days|week|weeks|month|months|year|years)\b"
    r"|\b(?:19|20)\d{2}(?:-\d{2}-\d{2}|-\d{2})?\b"
    r"|\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b",
    re.IGNORECASE,
)

_SUBJECTIVE_FILTER_RE = re.compile(
    r"\b(expensive|cheap|affordable|high[- ]value|low[- ]value|large|small|low stock|out of stock|high stock|good|poor|underperforming|overpriced|popular|active|inactive)\b",
    re.IGNORECASE,
)
_EXPLICIT_NUMERIC_CONDITION_RE = re.compile(
    r"(?:>=|<=|!=|=|>|<|\$|above|over|under|below|at least|at most|more than|less than|between\s+\d+)\s*\$?\d+(?:\.\d+)?",
    re.IGNORECASE,
)
_STATUS_KEYWORD_RE = re.compile(
    r"\b(completed|pending|cancelled|canceled|refunded|paid|unpaid|all statuses|all orders|regardless of status)\b",
    re.IGNORECASE,
)

_AGGREGATION_METRIC_NOUNS_RE = re.compile(
    r"\b(sales|revenue|performance|spending|spend|value|growth|trend|trends|popularity|engagement|output)\b",
    re.IGNORECASE,
)
_EXPLICIT_AGG_FUNC_RE = re.compile(
    r"\b(count|how many|sum|total|average|avg|mean|minimum|min|maximum|max|median)\b",
    re.IGNORECASE,
)
_GROUPING_EXPLICIT_RE = re.compile(
    r"\b(by\s+[a-z_]+|per\s+[a-z_]+|daily|weekly|monthly|quarterly|yearly|grouped by)\b",
    re.IGNORECASE,
)

_VAGUE_PRONOUN_OR_ENTITY_RE = re.compile(
    r"\b(things|stuff|everything|something|anything|they|those|them|overall|general|status quo)\b",
    re.IGNORECASE,
)

_DOMAIN_CONCEPT_HINTS: dict[str, tuple[str, ...]] = {
    "sales": ("orders", "order_items"),
    "revenue": ("orders", "order_items"),
    "spending": ("orders", "customers"),
    "spend": ("orders", "customers"),
    "spent": ("orders", "customers"),
    "purchase": ("orders", "order_items"),
    "purchases": ("orders", "order_items"),
    "bought": ("orders", "order_items", "products"),
    "price": ("products", "order_items"),
    "cost": ("products", "order_items"),
    "stock": ("products",),
    "inventory": ("products",),
    "city": ("customers",),
    "cities": ("customers",),
    "category": ("products",),
    "categories": ("products",),
    "customer": ("customers",),
    "customers": ("customers",),
    "order": ("orders",),
    "orders": ("orders",),
    "product": ("products",),
    "products": ("products",),
}


class AmbiguityDetector:
    """Calculates a 0-100 ambiguity score across 6 semantic/structural dimensions."""

    def evaluate(
        self,
        question: str,
        schema: DatabaseSchema,
        *,
        nlu_analysis: NLUAnalysis | None = None,
        clarification_history: list[ClarificationAnswer] | None = None,
        corrections: list[str] | None = None,
    ) -> AmbiguityAssessment:
        """Analyze question, NLU signals, schema alignment, and resolved context."""
        cleaned_question = (question or "").strip()
        history = list(clarification_history or [])
        correction_list = list(corrections or [])

        combined_context = " ".join(
            [cleaned_question]
            + [item.answer for item in history]
            + correction_list
        ).strip()
        resolved_dimensions = self._detect_resolved_dimensions(history, correction_list)

        factors: list[AmbiguityDimensionBreakdown] = []

        # 1. Missing filters
        f_pts, f_reason = self._score_missing_filters(
            cleaned_question, combined_context, schema, nlu_analysis, resolved_dimensions
        )
        if f_pts > 0:
            factors.append(
                AmbiguityDimensionBreakdown(
                    dimension="missing_filters",
                    label="Missing Filters",
                    points=f_pts,
                    reason=f_reason,
                )
            )

        # 2. Unclear ranking criteria
        r_pts, r_reason = self._score_unclear_ranking(
            cleaned_question, combined_context, schema, nlu_analysis, resolved_dimensions
        )
        if r_pts > 0:
            factors.append(
                AmbiguityDimensionBreakdown(
                    dimension="unclear_ranking_criteria",
                    label="Unclear Ranking Criteria",
                    points=r_pts,
                    reason=r_reason,
                )
            )

        # 3. Ambiguous date ranges
        d_pts, d_reason = self._score_ambiguous_dates(
            cleaned_question, combined_context, nlu_analysis, resolved_dimensions
        )
        if d_pts > 0:
            factors.append(
                AmbiguityDimensionBreakdown(
                    dimension="ambiguous_date_ranges",
                    label="Ambiguous Date Ranges",
                    points=d_pts,
                    reason=d_reason,
                )
            )

        # 4. Missing aggregation requirements
        a_pts, a_reason = self._score_missing_aggregation(
            cleaned_question, combined_context, schema, nlu_analysis, resolved_dimensions
        )
        if a_pts > 0:
            factors.append(
                AmbiguityDimensionBreakdown(
                    dimension="missing_aggregation_requirements",
                    label="Missing Aggregation Requirements",
                    points=a_pts,
                    reason=a_reason,
                )
            )

        # 5. Unclear entity references
        e_pts, e_reason = self._score_unclear_entities(
            cleaned_question, combined_context, schema, nlu_analysis, resolved_dimensions
        )
        if e_pts > 0:
            factors.append(
                AmbiguityDimensionBreakdown(
                    dimension="unclear_entity_references",
                    label="Unclear Entity References",
                    points=e_pts,
                    reason=e_reason,
                )
            )

        # 6. Multiple possible interpretations
        m_pts, m_reason = self._score_multiple_interpretations(
            cleaned_question,
            combined_context,
            nlu_analysis,
            factors,
            resolved_dimensions,
        )
        if m_pts > 0:
            factors.append(
                AmbiguityDimensionBreakdown(
                    dimension="multiple_interpretations",
                    label="Multiple Possible Interpretations",
                    points=m_pts,
                    reason=m_reason,
                )
            )

        raw_total = sum(item.points for item in factors)
        final_score = max(0, min(100, raw_total))
        level = classify_ambiguity_score(final_score)

        if level == AmbiguityLevel.LOW:
            action = "proceed_to_sql"
        elif level == AmbiguityLevel.MODERATE:
            action = "consider_clarification"
        else:
            action = "ask_clarification"

        explanation = self._build_explanation(
            score=final_score,
            level=level,
            factors=factors,
            resolved_dimensions=resolved_dimensions,
        )

        return AmbiguityAssessment(
            score=final_score,
            level=level,
            explanation=explanation,
            factors=factors,
            resolved_dimensions=sorted(resolved_dimensions),
            recommended_action=action,
        )

    def suggest_fallback_question(
        self,
        assessment: AmbiguityAssessment,
        schema: DatabaseSchema,
        *,
        clarification_round: int = 0,
    ) -> ClarificationQuestion | None:
        """Synthesize one targeted question from the highest-scoring ambiguity dimension."""
        if not assessment.factors:
            return None

        top_factor = max(assessment.factors, key=lambda item: item.points)
        q_id = f"r{clarification_round + 1}_q1"

        if top_factor.dimension == "unclear_ranking_criteria":
            return ClarificationQuestion(
                id=q_id,
                question="What ranking metric or criteria should be used to order the results?",
                ambiguity_type=AmbiguityType.AMBIGUOUS_RANKING,
                rationale=top_factor.reason,
                options=[
                    "Total spending / revenue (SUM)",
                    "Number of orders (COUNT)",
                    "Average value (AVG)",
                ],
                allow_custom_input=True,
            )

        if top_factor.dimension == "ambiguous_date_ranges":
            return ClarificationQuestion(
                id=q_id,
                question="What specific date range or time period should be used?",
                ambiguity_type=AmbiguityType.UNCLEAR_DATE_RANGE,
                rationale=top_factor.reason,
                options=["Last 7 days", "Last 30 days", "Last 90 days", "All available dates"],
                allow_custom_input=True,
            )

        if top_factor.dimension == "missing_filters":
            has_orders_status = bool(
                (t := schema.get_table("orders")) and t.has_column("status")
            )
            options = (
                ["Completed orders only", "All order statuses"]
                if has_orders_status and "status" in top_factor.reason.lower()
                else [
                    "Top 10 by highest value",
                    "Above average threshold",
                    "Specify custom cutoff",
                ]
            )
            amb_type = (
                AmbiguityType.AMBIGUOUS_REFERENCE
                if "status" in top_factor.reason.lower()
                else AmbiguityType.UNCLEAR_NUMERICAL_CONDITION
            )
            return ClarificationQuestion(
                id=q_id,
                question="Which filtering condition or threshold should be applied?",
                ambiguity_type=amb_type,
                rationale=top_factor.reason,
                options=options,
                allow_custom_input=True,
            )

        if top_factor.dimension == "missing_aggregation_requirements":
            return ClarificationQuestion(
                id=q_id,
                question="Which metric aggregation or grouping granularity would you like to see?",
                ambiguity_type=AmbiguityType.MISSING_AGGREGATION,
                rationale=top_factor.reason,
                options=["Total sum (SUM)", "Record count (COUNT)", "Average (AVG)"],
                allow_custom_input=True,
            )

        if top_factor.dimension == "unclear_entity_references":
            table_opts = [f"Focus on {tbl}" for tbl in schema.table_names()[:3]]
            return ClarificationQuestion(
                id=q_id,
                question="Which database table or metric does this question refer to?",
                ambiguity_type=AmbiguityType.AMBIGUOUS_REFERENCE,
                rationale=top_factor.reason,
                options=table_opts or ["Clarify target metric"],
                allow_custom_input=True,
            )

        return ClarificationQuestion(
            id=q_id,
            question="How should this request be interpreted for SQL generation?",
            ambiguity_type=AmbiguityType.MISSING_COMPARISON,
            rationale=top_factor.reason,
            options=[
                "Rank top records descending",
                "Show aggregated summary metrics",
            ],
            allow_custom_input=True,
        )

    def _detect_resolved_dimensions(
        self,
        history: list[ClarificationAnswer],
        corrections: list[str],
    ) -> set[str]:
        resolved: set[str] = set()
        for item in history:
            ans_lower = item.answer.lower()
            q_lower = item.question_text.lower()
            amb_type = item.ambiguity_type

            if item.question_id.startswith("interp"):
                resolved.add("missing_aggregation_requirements")
                resolved.add("unclear_entity_references")
                resolved.add("multiple_interpretations")
                if any(kw in ans_lower for kw in ("rank", "top", "spending", "orders", "average", "price", "limit")):
                    resolved.add("unclear_ranking_criteria")
                if any(kw in ans_lower for kw in ("above", "threshold", "price", "completed", "avg", "limit")):
                    resolved.add("missing_filters")

            if amb_type == AmbiguityType.AMBIGUOUS_RANKING or any(
                kw in q_lower for kw in ("rank", "criteria", "metric")
            ):
                resolved.add("unclear_ranking_criteria")
                resolved.add("missing_aggregation_requirements")
                if any(kw in ans_lower for kw in ("top ", "limit", "first ", "5", "10", "20")):
                    resolved.add("multiple_interpretations")

            if amb_type == AmbiguityType.UNCLEAR_DATE_RANGE or any(
                kw in q_lower for kw in ("time period", "date", "recent", "month", "when")
            ):
                resolved.add("ambiguous_date_ranges")

            if amb_type == AmbiguityType.UNCLEAR_NUMERICAL_CONDITION or any(
                kw in q_lower
                for kw in ("price", "threshold", "above", "how many", "expensive", "status")
            ):
                resolved.add("missing_filters")
                if any(kw in q_lower for kw in ("how many", "limit", "top")):
                    resolved.add("unclear_ranking_criteria")

            if amb_type == AmbiguityType.MISSING_AGGREGATION or any(
                kw in q_lower for kw in ("sum", "average", "count", "aggregation")
            ):
                resolved.add("missing_aggregation_requirements")

            if amb_type == AmbiguityType.MISSING_GROUPING or any(
                kw in q_lower for kw in ("group", "breakdown", "granularity")
            ):
                resolved.add("missing_aggregation_requirements")

            if amb_type == AmbiguityType.AMBIGUOUS_REFERENCE:
                if "status" in q_lower or _STATUS_KEYWORD_RE.search(ans_lower):
                    resolved.add("missing_filters")
                else:
                    resolved.add("unclear_entity_references")

            if amb_type == AmbiguityType.MISSING_COMPARISON:
                resolved.add("multiple_interpretations")

            if len(history) >= 2:
                resolved.add("multiple_interpretations")

        for corr in corrections:
            corr_lower = corr.lower()
            if _STATUS_KEYWORD_RE.search(corr_lower) or _EXPLICIT_NUMERIC_CONDITION_RE.search(
                corr_lower
            ):
                resolved.add("missing_filters")
            if _EXPLICIT_DATE_WINDOW_RE.search(corr_lower):
                resolved.add("ambiguous_date_ranges")
            if _EXPLICIT_LIMIT_RE.search(corr_lower) or _EXPLICIT_RANK_METRIC_RE.search(
                corr_lower
            ):
                resolved.add("unclear_ranking_criteria")
            if _EXPLICIT_AGG_FUNC_RE.search(corr_lower):
                resolved.add("missing_aggregation_requirements")

        return resolved

    def _score_missing_filters(
        self,
        question: str,
        combined_context: str,
        schema: DatabaseSchema,
        nlu: NLUAnalysis | None,
        resolved: set[str],
    ) -> tuple[int, str]:
        if "missing_filters" in resolved:
            return 0, ""

        points = 0
        reasons: list[str] = []

        # Check subjective threshold words without numeric comparison
        subjective_matches = _SUBJECTIVE_FILTER_RE.findall(question)
        has_numeric = bool(_EXPLICIT_NUMERIC_CONDITION_RE.search(combined_context))
        if subjective_matches and not has_numeric:
            points += 24
            terms = ", ".join(sorted({m.lower() for m in subjective_matches}))
            reasons.append(f"subjective condition '{terms}' lacks a numeric cutoff")

        # Check NLU implicit / incomplete filters
        if nlu is not None:
            implicit_filters = [
                f for f in nlu.filters if not f.is_explicit or f.value is None
            ]
            if implicit_filters and not has_numeric and points < 20:
                points += 18
                reasons.append("filter condition is implied without an explicit threshold/value")

            missing_filter_hints = [
                m
                for m in nlu.missing_information
                if any(
                    kw in m.lower()
                    for kw in ("status", "threshold", "filter", "cutoff", "exclude")
                )
            ]
            if missing_filter_hints and points < 18:
                points += 14
                reasons.append(missing_filter_hints[0])

        # Check unstated order status on sales/revenue/orders aggregation queries
        orders_table = schema.get_table("orders")
        has_status_col = bool(orders_table and orders_table.has_column("status"))
        mentions_sales_or_revenue = bool(
            re.search(r"\b(sales|revenue|spending|spent|recent orders|orders)\b", question, re.I)
        )
        ranking_customer_or_product = bool(
            _RANKING_TERMS_RE.search(question)
            and not _EXPLICIT_RANK_METRIC_RE.search(combined_context)
            and re.search(r"\b(customer|customers|product|products)\b", question, re.I)
        )
        is_plain_table_lookup = bool(
            re.match(r"^(?:show|list|get|display|return)\s+(?:all\s+)?orders\b", question.strip(), re.I)
        )
        has_status_filter = bool(_STATUS_KEYWORD_RE.search(combined_context))
        if (
            has_status_col
            and (mentions_sales_or_revenue or ranking_customer_or_product)
            and not is_plain_table_lookup
            and not has_status_filter
        ):
            add = 12 if points == 0 else 6
            points += add
            reasons.append("order status scope (completed vs. cancelled/refunded) is unstated")

        return min(28, points), "; ".join(reasons)

    def _score_unclear_ranking(
        self,
        question: str,
        combined_context: str,
        schema: DatabaseSchema,
        nlu: NLUAnalysis | None,
        resolved: set[str],
    ) -> tuple[int, str]:
        if "unclear_ranking_criteria" in resolved:
            return 0, ""

        points = 0
        reasons: list[str] = []

        has_ranking_word = bool(_RANKING_TERMS_RE.search(question))
        has_limit = bool(_EXPLICIT_LIMIT_RE.search(combined_context))
        has_explicit_metric = bool(_EXPLICIT_RANK_METRIC_RE.search(combined_context))

        if not has_explicit_metric:
            # Phrases like "top 5 customers by total spending" or "top customers in order count"
            if re.search(
                r"\b(?:by|ranked by|ordered by)\b.*\b(?:spending|revenue|sales|amount|price|orders|count|quantity|stock)\b",
                combined_context,
                re.IGNORECASE,
            ):
                has_explicit_metric = True

        if nlu is not None and nlu.sorting is not None:
            if not nlu.sorting.is_criteria_specified or nlu.sorting.sort_by is None:
                points += 24
                reasons.append("ranking criterion/metric is unspecified")
            if nlu.sorting.limit is None and not has_limit:
                points += 10
                reasons.append("result limit (top N) is not specified")
        elif has_ranking_word:
            # Special case: "expensive products" without "top N" is handled primarily by filters + interpretations,
            # whereas "top/best/leading" clearly requests ranking.
            if not has_explicit_metric:
                points += 28
                reasons.append("ranking metric (e.g., spend, count, average) is missing")
            if not has_limit:
                points += 10
                reasons.append("result limit (top N) is omitted")

        # Subjective filter or comparison phrase ("expensive products", "performed better")
        # often implies deciding between a threshold filter vs ranking (top-N ordering)
        if _SUBJECTIVE_FILTER_RE.search(question) and not _EXPLICIT_NUMERIC_CONDITION_RE.search(
            combined_context
        ):
            if not has_limit and points < 14:
                points += 14
                reasons.append("unclear whether to sort highest-first or filter by numeric cutoff")
        if _COMPARISON_TERMS_RE.search(question) and not has_explicit_metric and points < 20:
            if not any(col.name.lower() in question.lower() for tbl in schema.tables for col in tbl.columns):
                points += 18
                reasons.append("comparison metric/baseline is missing")

        return min(38, points), "; ".join(reasons)

    def _score_ambiguous_dates(
        self,
        question: str,
        combined_context: str,
        nlu: NLUAnalysis | None,
        resolved: set[str],
    ) -> tuple[int, str]:
        if "ambiguous_date_ranges" in resolved:
            return 0, ""

        has_explicit_window = bool(_EXPLICIT_DATE_WINDOW_RE.search(combined_context))
        if has_explicit_window:
            return 0, ""

        points = 0
        reasons: list[str] = []

        vague_match = _VAGUE_DATE_RE.search(question)
        relative_cal_match = _RELATIVE_CALENDAR_RE.search(question)

        if vague_match:
            points += 30
            reasons.append(f"relative phrase '{vague_match.group(1)}' has no exact window")
        elif relative_cal_match:
            points += 24
            reasons.append(
                f"relative range '{relative_cal_match.group(1)}' could mean calendar period or rolling days"
            )

        if nlu is not None and nlu.date_time_constraints:
            unclear_dt = [
                d
                for d in nlu.date_time_constraints
                if d.requires_clarification or (d.is_relative and not has_explicit_window)
            ]
            if unclear_dt and points < 24:
                points += 24
                reasons.append(f"date expression '{unclear_dt[0].expression}' needs exact boundaries")

        return min(32, points), "; ".join(reasons)

    def _score_missing_aggregation(
        self,
        question: str,
        combined_context: str,
        schema: DatabaseSchema,
        nlu: NLUAnalysis | None,
        resolved: set[str],
    ) -> tuple[int, str]:
        if "missing_aggregation_requirements" in resolved:
            return 0, ""

        points = 0
        reasons: list[str] = []

        has_agg_func = bool(_EXPLICIT_AGG_FUNC_RE.search(combined_context))
        has_grouping = bool(_GROUPING_EXPLICIT_RE.search(combined_context))
        mentions_kpi_noun = bool(_AGGREGATION_METRIC_NOUNS_RE.search(question))
        table_pattern = "|".join(re.escape(t.name) for t in schema.tables)
        explicit_table_lookup = bool(
            table_pattern
            and re.match(
                rf"^(?:show|list|get|display|return)\s+(?:all\s+)?(?:{table_pattern})\b",
                question.strip(),
                re.I,
            )
        )
        is_explicit_row_lookup = explicit_table_lookup or bool(
            re.search(r"\b(list|all rows|details|emails|phone numbers|addresses)\b", question, re.I)
        )

        has_ranking_without_metric = bool(
            _RANKING_TERMS_RE.search(question)
            and not _EXPLICIT_RANK_METRIC_RE.search(combined_context)
        )
        open_ended_vague = (
            not has_agg_func
            and not is_explicit_row_lookup
            and bool(_VAGUE_PRONOUN_OR_ENTITY_RE.search(question))
        )

        if nlu is not None and nlu.aggregations:
            unspecified = [
                a
                for a in nlu.aggregations
                if a.function.lower() == "unspecified" or not a.target_column
            ]
            if unspecified and not has_agg_func:
                points += 18
                reasons.append("aggregation function or target metric column is unspecified")
        elif has_ranking_without_metric and not has_agg_func:
            points += 14
            reasons.append("aggregation metric (total sum vs. count vs. average) is unspecified")
        elif open_ended_vague:
            points += 14
            reasons.append("target metric and aggregation requirement are unspecified")
        elif mentions_kpi_noun and not has_agg_func and not has_grouping and not is_explicit_row_lookup:
            points += 12
            reasons.append("metric rollup (sum vs. count vs. average) and grouping are unstated")

        if nlu is not None:
            agg_missing = [
                m
                for m in nlu.missing_information
                if any(
                    kw in m.lower()
                    for kw in ("aggregation", "metric", "grouping", "granularity", "summary")
                )
            ]
            if agg_missing and points < 18:
                points += 10
                reasons.append(agg_missing[0])

        return min(28, points), "; ".join(reasons)

    def _score_unclear_entities(
        self,
        question: str,
        combined_context: str,
        schema: DatabaseSchema,
        nlu: NLUAnalysis | None,
        resolved: set[str],
    ) -> tuple[int, str]:
        if "unclear_entity_references" in resolved:
            return 0, ""

        points = 0
        reasons: list[str] = []

        lower_q = combined_context.lower()
        tokens = set(re.findall(r"[a-z_]+", lower_q))
        content_tokens = tokens - _STOPWORDS

        matched_tables: set[str] = set()
        matched_cols: set[str] = set()
        for table in schema.tables:
            t_lower = table.name.lower()
            if t_lower in tokens or t_lower.rstrip("s") in tokens:
                matched_tables.add(table.name)
            for col in table.columns:
                c_lower = col.name.lower()
                c_parts = set(c_lower.split("_"))
                if c_lower in tokens or c_lower.replace("_", " ") in lower_q:
                    matched_cols.add(f"{table.name}.{col.name}")
                elif len(c_parts) > 1 and c_parts.intersection(content_tokens - {"id", "date", "name"}):
                    matched_cols.add(f"{table.name}.{col.name}")

        for token in content_tokens:
            if token in _DOMAIN_CONCEPT_HINTS:
                for t in _DOMAIN_CONCEPT_HINTS[token]:
                    if schema.get_table(t):
                        matched_tables.add(t)

        if nlu is not None and nlu.required_tables:
            matched_tables.update(nlu.required_tables)

        vague_entity = _VAGUE_PRONOUN_OR_ENTITY_RE.search(question)
        if vague_entity:
            points += 20
            reasons.append(f"vague reference '{vague_entity.group(1)}' does not name specific tables")

        if not matched_tables and not matched_cols and content_tokens:
            points += 22
            reasons.append("no schema table or column names were clearly identified")
        elif "sales" in tokens or "revenue" in tokens:
            # Minor ambiguity between orders.amount and order_items.quantity * unit_price unless qualified
            if "orders" not in tokens and "order_items" not in tokens and "products" not in tokens:
                points += 6
                reasons.append("'sales'/'revenue' could reference orders.amount or order_items line totals")

        # Keep explicit non-schema concept lookup ("phone numbers") in Low-to-Moderate range
        # so SQL generation handles schema gaps directly unless other dimensions are also missing.
        if re.search(r"\b(phone numbers|addresses|employees|suppliers|warehouses)\b", lower_q) and matched_tables:
            points = max(points, 16)
            reasons.append("requested attribute may not match an existing schema column directly")

        return min(25, points), "; ".join(reasons)

    def _score_multiple_interpretations(
        self,
        question: str,
        combined_context: str,
        nlu: NLUAnalysis | None,
        prior_factors: list[AmbiguityDimensionBreakdown],
        resolved: set[str],
    ) -> tuple[int, str]:
        if "multiple_interpretations" in resolved and len(prior_factors) <= 1:
            return 0, ""

        points = 0
        reasons: list[str] = []

        if nlu is not None and nlu.ambiguous_expressions:
            multi = [
                expr
                for expr in nlu.ambiguous_expressions
                if expr.requires_clarification or len(expr.possible_interpretations) >= 2
            ]
            if multi:
                points += min(18, 9 * len(multi))
                reasons.append(
                    f"ambiguous phrasing ('{multi[0].expression}') admits multiple interpretations"
                )

        if _COMPARISON_TERMS_RE.search(question) and not re.search(
            r"\b(vs\.?|versus|compared to|than\s+\$?\d+)\b", combined_context, re.I
        ):
            if points < 14:
                points += 14
                reasons.append("comparison lacks an explicit benchmark or baseline")

        if _SUBJECTIVE_FILTER_RE.search(question) and not _EXPLICIT_NUMERIC_CONDITION_RE.search(
            combined_context
        ):
            # e.g., expensive = top N highest-priced vs price > fixed cutoff vs > category avg
            if points < 18:
                points += 18
                reasons.append("could mean a top-N ranking, fixed cutoff, or category-relative filter")

        if (
            _RANKING_TERMS_RE.search(question)
            and not _EXPLICIT_RANK_METRIC_RE.search(combined_context)
            and "unclear_ranking_criteria" not in resolved
        ):
            if points < 16:
                points += 16
                reasons.append("ranking request permits multiple distinct metrics or orderings")

        active_count = len(prior_factors)
        if active_count >= 2:
            interaction_pts = min(18, 6 * active_count)
            if interaction_pts > points:
                points = interaction_pts
                labels = ", ".join(f.label.lower() for f in prior_factors[:3])
                reasons.append(f"interaction across multiple gaps ({labels}) creates multiple valid SQL interpretations")

        return min(28, points), "; ".join(reasons)

    def _build_explanation(
        self,
        *,
        score: int,
        level: AmbiguityLevel,
        factors: list[AmbiguityDimensionBreakdown],
        resolved_dimensions: set[str],
    ) -> str:
        if not factors:
            if resolved_dimensions:
                return (
                    f"Score {score}/100 ({level.value}): Earlier ambiguities have been clarified; "
                    "the request is clear enough to proceed to SQL generation."
                )
            return (
                f"Score {score}/100 ({level.value}): Target entities, metrics, and constraints are clearly "
                "specified; proceeding directly to SQL generation."
            )

        sorted_factors = sorted(factors, key=lambda f: f.points, reverse=True)
        top_labels = ", ".join(f"{f.label.lower()} (+{f.points})" for f in sorted_factors[:3])
        lead_reason = sorted_factors[0].reason

        if level == AmbiguityLevel.LOW:
            return (
                f"Score {score}/100 ({level.value}): Minor nuance ({lead_reason}), "
                "but core intent is clear enough to proceed to SQL generation."
            )
        if level == AmbiguityLevel.MODERATE:
            return (
                f"Score {score}/100 ({level.value}) driven by {top_labels}. "
                "Clarification can help if strict criteria matter, otherwise SQL generation can proceed."
            )
        return (
            f"Score {score}/100 ({level.value}) driven by {top_labels}: {lead_reason}. "
            "Targeted clarification questions should be asked before generating SQL."
        )

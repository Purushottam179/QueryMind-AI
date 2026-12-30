"""Multiple Interpretation Detection identifying competing valid query meanings."""

from __future__ import annotations

import re
from typing import Any

from backend.models import (
    ClarificationAnswer,
    DatabaseSchema,
    InterpretationDetectionResult,
    NLUAnalysis,
    QueryInterpretation,
)
from prompts.interpretation_prompts import build_interpretation_messages
from services.llm_service import LLMService
from utils.exceptions import LLMServiceError
from utils.logger import get_logger

logger = get_logger(__name__)

_EXPLICIT_METRIC_SPECIFIED_RE = re.compile(
    r"\b(?:by|ranked by|ordered by|sorted by|show|get|calculate)\s+(?:total\s+|average\s+|avg\s+)?(?:spending|spend|order count|number of orders|unique customers|average order value|aov|price|stock_quantity|quantity)\b"
    r"|\b(?:count\s+customers|sum\s+of|avg\s+of|average\s+of)\b",
    re.IGNORECASE,
)


def _normalize_title_key(text: str) -> str:
    return " ".join(text.lower().split()).rstrip("?.!:,")


class InterpretationDetector:
    """Identifies distinct, valid SQL interpretations when alternatives change results significantly."""

    def __init__(self, llm_service: LLMService | None = None) -> None:
        self._llm_service = llm_service

    def detect(
        self,
        question: str,
        schema: DatabaseSchema,
        *,
        nlu_analysis: NLUAnalysis | None = None,
        selected_interpretation: QueryInterpretation | None = None,
        clarification_history: list[ClarificationAnswer] | None = None,
        use_llm: bool = True,
    ) -> InterpretationDetectionResult:
        """Detect competing valid interpretations and require user choice before SQL generation."""
        cleaned = (question or "").strip()
        if not cleaned:
            return InterpretationDetectionResult()

        if selected_interpretation is not None:
            return InterpretationDetectionResult(
                has_multiple_interpretations=True,
                interpretations=[selected_interpretation],
                selection_required=False,
                selected_interpretation=selected_interpretation,
                summary=f"Selected interpretation: {selected_interpretation.title}.",
            )

        schema_candidates, pattern_summary = self._extract_schema_interpretations(
            cleaned, schema, nlu_analysis
        )
        llm_candidates: list[QueryInterpretation] = []
        llm_summary = ""
        llm_explicit_single = False

        if (
            use_llm
            and self._llm_service is not None
            and self._llm_service.is_configured()
            and not self._is_clearly_single_meaning(cleaned, nlu_analysis)
        ):
            try:
                messages = build_interpretation_messages(
                    cleaned, schema, nlu_analysis=nlu_analysis
                )
                payload, _ = self._llm_service.complete_json(messages)
                llm_candidates, llm_summary, llm_flag = self._parse_llm_payload(
                    payload, schema
                )
                if llm_flag is False and not schema_candidates:
                    llm_explicit_single = True
            except LLMServiceError as exc:
                logger.warning(
                    "LLM interpretation detection unavailable (%s); falling back to schema/NLU analysis.",
                    exc.message,
                )

        if llm_explicit_single and not schema_candidates:
            return InterpretationDetectionResult(
                has_multiple_interpretations=False,
                interpretations=[],
                selection_required=False,
                summary=llm_summary or "Question maps clearly to a single interpretation.",
            )

        merged = self._merge_interpretations(llm_candidates, schema_candidates, limit=4)
        # Check if prior clarifications already pinned down an interpretation
        if clarification_history and any(
            ans.question_id.startswith("interp") for ans in clarification_history
        ):
            return InterpretationDetectionResult(
                has_multiple_interpretations=bool(merged),
                interpretations=merged,
                selection_required=False,
                summary="Interpretation already selected during conversation.",
            )

        if len(merged) >= 2:
            return InterpretationDetectionResult(
                has_multiple_interpretations=True,
                interpretations=merged,
                selection_required=True,
                summary=(
                    llm_summary
                    or pattern_summary
                    or (
                        f"Detected {len(merged)} valid interpretations that yield materially "
                        "different query results. Select the intended meaning before generating SQL."
                    )
                ),
            )

        return InterpretationDetectionResult(
            has_multiple_interpretations=False,
            interpretations=[],
            selection_required=False,
            summary="Single clear interpretation detected.",
        )

    def _is_clearly_single_meaning(
        self, question: str, nlu_analysis: NLUAnalysis | None
    ) -> bool:
        """Fast guard so unambiguous direct SQL queries do not trigger redundant checks."""
        if _EXPLICIT_METRIC_SPECIFIED_RE.search(question):
            return True
        if nlu_analysis is not None and nlu_analysis.has_ambiguities_or_gaps():
            return False
        lower = question.lower().strip()
        if re.match(
            r"^(?:count|list|show|get|display)\s+(?:all\s+)?(?:the\s+)?(?:\d+\s+)?[a-z_]+\s+(?:by|ordered by|where|with|from)\b",
            lower,
        ) and not any(
            kw in lower
            for kw in ("performance", "popular", "best", "recent", "expensive", "top customers", "top products")
        ):
            return True
        return False

    def _extract_schema_interpretations(
        self,
        question: str,
        schema: DatabaseSchema,
        nlu_analysis: NLUAnalysis | None,
    ) -> tuple[list[QueryInterpretation], str]:
        lower = question.lower()
        candidates: list[QueryInterpretation] = []
        summary = ""

        # 1. NLU ambiguous expressions that explicitly carry competing interpretations
        if nlu_analysis is not None:
            for expr in nlu_analysis.ambiguous_expressions:
                if len(expr.possible_interpretations) >= 2:
                    for idx, interp_text in enumerate(expr.possible_interpretations[:4], start=1):
                        candidates.append(
                            QueryInterpretation(
                                id=f"interp_{idx}",
                                title=interp_text,
                                description=f"Interpret '{expr.expression}' as: {interp_text}.",
                                metric_formula="",
                                tables_involved=list(nlu_analysis.required_tables),
                                result_impact=expr.ambiguity_reason,
                                relevance_score=max(0.6, round(0.95 - 0.08 * (idx - 1), 2)),
                            )
                        )
                    summary = (
                        f"Phrase '{expr.expression}' has multiple valid SQL interpretations "
                        "that produce significantly different results."
                    )
                    return candidates, summary

        # 2. Domain/schema-grounded ambiguous business concepts
        has_customers = schema.get_table("customers") is not None
        has_orders = schema.get_table("orders") is not None
        has_products = schema.get_table("products") is not None
        has_order_items = schema.get_table("order_items") is not None

        if (
            has_customers
            and has_orders
            and (
                ("customer" in lower and any(kw in lower for kw in ("performance", "activity", "metrics", "engagement", "summary")))
                or ("monthly" in lower and "customer" in lower and "performance" in lower)
            )
        ):
            prefix = "Monthly " if "month" in lower else ""
            candidates = [
                QueryInterpretation(
                    id="interp_1",
                    title=f"{prefix}customer spending",
                    description=f"Total monetary purchase amount ({prefix.lower() or 'overall '}SUM of orders.amount).",
                    metric_formula="ROUND(SUM(orders.amount), 2)",
                    tables_involved=["customers", "orders"],
                    result_impact="Measures total dollar revenue generated by customers.",
                    relevance_score=0.95,
                ),
                QueryInterpretation(
                    id="interp_2",
                    title=f"{prefix}number of orders",
                    description=f"Total count of orders placed ({prefix.lower() or 'overall '}COUNT of orders.order_id).",
                    metric_formula="COUNT(orders.order_id)",
                    tables_involved=["customers", "orders"],
                    result_impact="Measures transaction frequency regardless of order dollar size.",
                    relevance_score=0.90,
                ),
                QueryInterpretation(
                    id="interp_3",
                    title=f"{prefix}number of unique customers",
                    description="Distinct active customers who placed at least one order (COUNT DISTINCT orders.customer_id).",
                    metric_formula="COUNT(DISTINCT orders.customer_id)",
                    tables_involved=["customers", "orders"],
                    result_impact="Measures active customer reach rather than total order volume.",
                    relevance_score=0.86,
                ),
                QueryInterpretation(
                    id="interp_4",
                    title=f"{prefix}average order value",
                    description="Mean order value across transactions (AVG of orders.amount).",
                    metric_formula="ROUND(AVG(orders.amount), 2)",
                    tables_involved=["customers", "orders"],
                    result_impact="Measures average basket size rather than cumulative spend.",
                    relevance_score=0.82,
                ),
            ]
            summary = (
                "'Customer performance' can measure total spending, order count, unique active "
                "customers, or average order value—each producing very different metrics."
            )
            return candidates, summary

        if (
            has_products
            and has_order_items
            and any(kw in lower for kw in ("product performance", "popular products", "best products", "top products"))
            and not _EXPLICIT_METRIC_SPECIFIED_RE.search(question)
        ):
            candidates = [
                QueryInterpretation(
                    id="interp_1",
                    title="Total product sales revenue",
                    description="Total revenue generated per product (SUM of quantity * unit_price).",
                    metric_formula="ROUND(SUM(order_items.quantity * order_items.unit_price), 2)",
                    tables_involved=["products", "order_items"],
                    result_impact="Favors higher-priced products generating the most revenue.",
                    relevance_score=0.95,
                ),
                QueryInterpretation(
                    id="interp_2",
                    title="Total units sold",
                    description="Total unit quantity sold per product (SUM of order_items.quantity).",
                    metric_formula="SUM(order_items.quantity)",
                    tables_involved=["products", "order_items"],
                    result_impact="Favors high-volume, lower-priced products sold in large quantities.",
                    relevance_score=0.90,
                ),
                QueryInterpretation(
                    id="interp_3",
                    title="Number of orders containing the product",
                    description="Count of distinct orders including each product.",
                    metric_formula="COUNT(DISTINCT order_items.order_id)",
                    tables_involved=["products", "order_items"],
                    result_impact="Measures purchase breadth across orders.",
                    relevance_score=0.84,
                ),
            ]
            summary = (
                "Product performance/popularity can be measured by revenue, unit volume, "
                "or order frequency, which rank different products at the top."
            )
            return candidates, summary

        if (
            "top" in lower
            and "customer" in lower
            and not _EXPLICIT_METRIC_SPECIFIED_RE.search(question)
            and has_customers
            and has_orders
        ):
            candidates = [
                QueryInterpretation(
                    id="interp_1",
                    title="Customers ranked by total spending",
                    description="Rank customers by cumulative completed order spend (SUM of orders.amount).",
                    metric_formula="SUM(orders.amount) DESC",
                    tables_involved=["customers", "orders"],
                    result_impact="Prioritizes highest total dollar buyers.",
                    relevance_score=0.94,
                ),
                QueryInterpretation(
                    id="interp_2",
                    title="Customers ranked by number of orders",
                    description="Rank customers by repeat purchase frequency (COUNT of orders.order_id).",
                    metric_formula="COUNT(orders.order_id) DESC",
                    tables_involved=["customers", "orders"],
                    result_impact="Prioritizes most frequent buyers rather than biggest spenders.",
                    relevance_score=0.88,
                ),
                QueryInterpretation(
                    id="interp_3",
                    title="Customers ranked by average order value",
                    description="Rank customers by average spend per order (AVG of orders.amount).",
                    metric_formula="AVG(orders.amount) DESC",
                    tables_involved=["customers", "orders"],
                    result_impact="Prioritizes customers with the largest single purchases.",
                    relevance_score=0.82,
                ),
            ]
            summary = "Customer ranking differs materially between total spend, order frequency, and average order value."
            return candidates, summary

        if "expensive" in lower and "product" in lower and has_products and not re.search(r"\$?\d+", lower):
            candidates = [
                QueryInterpretation(
                    id="interp_1",
                    title="Top 10 highest-priced products",
                    description="Return products sorted from highest catalog price descending (ORDER BY price DESC LIMIT 10).",
                    metric_formula="ORDER BY products.price DESC LIMIT 10",
                    tables_involved=["products"],
                    result_impact="Always returns a fixed top-10 ranked list without cutting off rows by price.",
                    relevance_score=0.92,
                ),
                QueryInterpretation(
                    id="interp_2",
                    title="Products priced above catalog average",
                    description="Return products whose price exceeds the overall average product price.",
                    metric_formula="WHERE products.price > (SELECT AVG(price) FROM products)",
                    tables_involved=["products"],
                    result_impact="Adapts dynamically to catalog pricing distribution.",
                    relevance_score=0.86,
                ),
                QueryInterpretation(
                    id="interp_3",
                    title="Luxury products priced above $300",
                    description="Filter strictly to products with catalog price > $300.",
                    metric_formula="WHERE products.price > 300",
                    tables_involved=["products"],
                    result_impact="Applies an explicit dollar threshold filter.",
                    relevance_score=0.80,
                ),
            ]
            summary = "'Expensive products' can mean top-N highest prices, above average price, or above a fixed dollar cutoff."
            return candidates, summary

        return [], ""

    def _parse_llm_payload(
        self, payload: dict[str, Any], schema: DatabaseSchema
    ) -> tuple[list[QueryInterpretation], str, bool | None]:
        raw_has = payload.get("has_multiple_interpretations")
        flag: bool | None = raw_has if isinstance(raw_has, bool) else None
        summary = str(payload.get("summary") or "").strip()

        raw_list = payload.get("interpretations") or []
        parsed: list[QueryInterpretation] = []
        valid_tables = {t.lower(): t for t in schema.table_names()}

        if isinstance(raw_list, list):
            for idx, item in enumerate(raw_list, start=1):
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title") or "").strip()
                if not title:
                    continue
                raw_tables = item.get("tables_involved") or []
                norm_tables = [
                    valid_tables.get(str(t).strip().lower(), str(t).strip())
                    for t in raw_tables
                    if str(t).strip()
                ]
                try:
                    score = max(0.0, min(1.0, float(item.get("relevance_score", 0.85))))
                except (TypeError, ValueError):
                    score = 0.85

                parsed.append(
                    QueryInterpretation(
                        id=str(item.get("id") or f"interp_{idx}"),
                        title=title,
                        description=str(item.get("description") or title).strip(),
                        metric_formula=str(item.get("metric_formula") or "").strip(),
                        tables_involved=norm_tables,
                        result_impact=str(item.get("result_impact") or "").strip(),
                        relevance_score=score,
                    )
                )

        if flag is False:
            return [], summary, False
        return parsed, summary, flag

    def _merge_interpretations(
        self,
        primary: list[QueryInterpretation],
        secondary: list[QueryInterpretation],
        *,
        limit: int = 4,
    ) -> list[QueryInterpretation]:
        merged: list[QueryInterpretation] = []
        seen: set[str] = set()
        for item in primary + secondary:
            key = _normalize_title_key(item.title)
            if key and key not in seen:
                seen.add(key)
                merged.append(item)
        merged.sort(key=lambda i: i.relevance_score, reverse=True)
        normalized: list[QueryInterpretation] = []
        for idx, item in enumerate(merged[:limit], start=1):
            normalized.append(item.model_copy(update={"id": f"interp_{idx}"}))
        return normalized

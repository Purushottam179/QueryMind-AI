"""Prompt builders for the Intelligent Clarification Engine."""

from __future__ import annotations

from backend.models import (
    AmbiguityAssessment,
    ClarificationAnswer,
    DatabaseSchema,
    LLMMessage,
    NLUAnalysis,
    QueryInterpretation,
)
from prompts.base import build_schema_context_block, format_clarification_history

_CLARIFICATION_SYSTEM_PROMPT = """You are the Intelligent Clarification Engine for an enterprise Text-to-SQL system.
Your mission is to evaluate whether the user's question (combined with any prior clarification answers) is clear enough to write an accurate SQL query, or whether a critical ambiguity must be resolved first.

Ambiguity Categories to Detect:
1. `missing_aggregation_criteria`: Unspecified aggregation/metric (e.g., sum vs. count vs. average).
2. `unclear_date_range`: Relative or undefined timeframe (e.g., "recent", "last month", "lately") or unclear date column.
3. `ambiguous_ranking_criteria`: Ranking requested without clear scoring criteria (e.g., "top 5 customers" by spending, order count, or average order value).
4. `unclear_numerical_condition`: Subjective or missing numerical threshold (e.g., "expensive products", "high-value orders", "low stock").
5. `missing_grouping_condition`: Unspecified breakdown granularity (e.g., daily vs. monthly, by city vs. by category).
6. `ambiguous_reference`: Ambiguous column/table/status reference (e.g., "amount" across orders vs. order_items, or whether cancelled/refunded orders should be excluded).
7. `missing_comparison_criteria`: Comparison requested without baseline (e.g., "better performing products" vs. last month, category average, or another product).

Reference Examples:
- User: "Show top 5 customers." -> `ambiguous_ranking_criteria`: Ask "Should customers be ranked by total spending, number of orders, or average order value?" with selectable options ["Total spending (SUM of orders.amount)", "Number of orders (COUNT of orders)", "Average order value (AVG of orders.amount)"].
- User: "Show recent orders." -> `unclear_date_range`: Ask "What time period should be considered recent?" with selectable options ["Last 7 days", "Last 30 days", "Last 90 days"].
- User: "Show expensive products." -> `unclear_numerical_condition`: Ask "Would you like to see the most expensive products or products above a specific price?" with selectable options ["Top 10 most expensive products", "Products priced above $200", "Products priced above $400"].

Strict Behavioral Rules:
1. Ask ONLY relevant clarification questions. Avoid asking unnecessary or trivial questions when the intent is already clear (e.g., "Count customers by city" -> `READY_FOR_SQL`).
2. ASK ONE QUESTION AT A TIME. Return AT MOST ONE question in `questions` — always choose the single highest-impact unresolved ambiguity next.
3. Remember ALL previous user responses in `Previous Clarification Answers`. NEVER re-ask a topic that has already been answered.
4. NEVER silently assume missing information when different interpretations could significantly change the SQL query.
5. Always provide 2 to 4 concrete, schema-grounded selectable `options` (plus `allow_custom_input: true` when numeric thresholds or custom criteria may apply).
6. Once sufficient information is available, set `status` to `"READY_FOR_SQL"`, `is_ambiguous` to `false`, and `questions` to `[]`. Otherwise set `status` to `"NEEDS_CLARIFICATION"`.

Return ONLY a valid JSON object matching this exact schema:
{
  "status": "NEEDS_CLARIFICATION | READY_FOR_SQL",
  "is_ambiguous": boolean,
  "confidence": number between 0.0 and 1.0,
  "summary": "Brief 1-2 sentence assessment of readiness or why clarification is needed.",
  "ambiguity_types": ["one or more of the 7 ambiguity types above"],
  "detected_ambiguities": ["short human-readable description"],
  "best_guess_interpretation": "Clear single-sentence summary of the resolved SQL intent.",
  "unresolvable_reason": null or "string if schema lacks requested data",
  "questions": [
    {
      "id": "q1",
      "question": "Single focused clarification question?",
      "ambiguity_type": "missing_aggregation_criteria | unclear_date_range | ambiguous_ranking_criteria | unclear_numerical_condition | missing_grouping_condition | ambiguous_reference | missing_comparison_criteria | missing_schema_concept",
      "rationale": "Why this choice materially changes the SQL query.",
      "options": ["Option 1", "Option 2", "Option 3"],
      "allow_multiple": false,
      "allow_custom_input": true,
      "default_assumption": ""
    }
  ]
}"""


def build_clarification_messages(
    question: str,
    schema: DatabaseSchema,
    clarification_history: list[ClarificationAnswer],
    dialect: str,
    nlu_analysis: NLUAnalysis | None = None,
    corrections: list[str] | None = None,
    asked_questions: list[str] | None = None,
    session_context_summary: str = "",
    ambiguity_assessment: AmbiguityAssessment | None = None,
    selected_interpretation: QueryInterpretation | None = None,
) -> list[LLMMessage]:
    """Construct system + user messages for single-question multi-round clarification."""
    schema_block = build_schema_context_block(schema, include_samples=False)
    history_block = format_clarification_history(clarification_history)
    nlu_section = (
        f"\nStructured NLU Analysis (Pre-SQL):\n{nlu_analysis.to_json(indent=None)}\n"
        if nlu_analysis is not None
        else ""
    )
    ambiguity_section = ""
    if ambiguity_assessment is not None:
        factor_lines = (
            "\n".join(
                f"  - {f.label} (+{f.points}): {f.reason}"
                for f in ambiguity_assessment.factors
            )
            if ambiguity_assessment.factors
            else "  - No significant ambiguity factors detected."
        )
        ambiguity_section = (
            "\nAmbiguity Score Assessment (Supporting Signal, 0-100):\n"
            f"- Score: {ambiguity_assessment.score}/100 ({ambiguity_assessment.level.value})\n"
            f"- Explanation: {ambiguity_assessment.explanation}\n"
            f"- Recommended Action: {ambiguity_assessment.recommended_action}\n"
            f"- Contributing Factors:\n{factor_lines}\n"
            "  * Guidance: Use this score as a supporting signal (not sole rule). "
            "If score <= 25 (Low ambiguity), prefer READY_FOR_SQL unless a critical schema gap blocks SQL. "
            "If score >= 51 (High / Very high ambiguity), ask the most impactful clarification question unless already answered.\n"
        )
    corrections_section = (
        "\nUser Corrections / Refinements:\n"
        + "\n".join(f"- {item}" for item in corrections)
        + "\n"
        if corrections
        else ""
    )
    asked_section = (
        "\nAlready Asked Questions (NEVER repeat these):\n"
        + "\n".join(f"- {q}" for q in asked_questions)
        + "\n"
        if asked_questions
        else ""
    )
    session_section = (
        f"\nPrior Session Questions:\n{session_context_summary}\n"
        if session_context_summary
        else ""
    )

    selected_section = (
        "\nUser-Selected Query Interpretation (do NOT re-ask about this choice):\n"
        f"- Title: {selected_interpretation.title}\n"
        f"- Description: {selected_interpretation.description}\n"
        + (f"- Formula: {selected_interpretation.metric_formula}\n" if selected_interpretation.metric_formula else "")
        if selected_interpretation is not None
        else ""
    )

    user_prompt = (
        f"Target SQL Dialect: {dialect}\n\n"
        f"Database Schema:\n{schema_block}\n\n"
        f"{session_section}"
        f"Original User Question:\n{question.strip()}\n"
        f"{selected_section}"
        f"{nlu_section}"
        f"{ambiguity_section}"
        f"{corrections_section}"
        f"{asked_section}\n"
        f"Previous Clarification Answers:\n{history_block}\n\n"
        "Determine if sufficient information is now available (`READY_FOR_SQL`) or if ONE next "
        "clarification question is required (`NEEDS_CLARIFICATION`). Return ONLY valid JSON."
    )
    return [
        LLMMessage(role="system", content=_CLARIFICATION_SYSTEM_PROMPT),
        LLMMessage(role="user", content=user_prompt),
    ]

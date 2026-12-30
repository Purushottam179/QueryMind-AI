"""Intelligent Clarification Engine for single-question, multi-round ambiguity resolution."""

from __future__ import annotations

from typing import Any

from backend.ambiguity_detector import AmbiguityDetector
from backend.models import (
    AmbiguityAnalysis,
    AmbiguityAssessment,
    AmbiguityLevel,
    AmbiguityType,
    ClarificationAnswer,
    ClarificationQuestion,
    ClarificationStatus,
    ConversationContext,
    DatabaseSchema,
    NLUAnalysis,
    QueryInterpretation,
)
from prompts.clarification_prompts import build_clarification_messages
from services.llm_service import LLMService
from utils.exceptions import ClarificationError, LLMServiceError
from utils.logger import get_logger

logger = get_logger(__name__)

# Enforce asking strictly one clarification question per turn.
_MAX_QUESTIONS_PER_ROUND = 1

_AMBIGUITY_ALIASES: dict[str, AmbiguityType] = {
    "missing_aggregation_criteria": AmbiguityType.MISSING_AGGREGATION,
    "missing_aggregation": AmbiguityType.MISSING_AGGREGATION,
    "metric": AmbiguityType.MISSING_AGGREGATION,
    "unclear_date_range": AmbiguityType.UNCLEAR_DATE_RANGE,
    "unclear_date_ranges": AmbiguityType.UNCLEAR_DATE_RANGE,
    "temporal": AmbiguityType.UNCLEAR_DATE_RANGE,
    "ambiguous_ranking_criteria": AmbiguityType.AMBIGUOUS_RANKING,
    "ambiguous_ranking": AmbiguityType.AMBIGUOUS_RANKING,
    "ranking_sort": AmbiguityType.AMBIGUOUS_RANKING,
    "unclear_numerical_condition": AmbiguityType.UNCLEAR_NUMERICAL_CONDITION,
    "unclear_numerical_conditions": AmbiguityType.UNCLEAR_NUMERICAL_CONDITION,
    "missing_grouping_condition": AmbiguityType.MISSING_GROUPING,
    "missing_grouping_conditions": AmbiguityType.MISSING_GROUPING,
    "entity_scope": AmbiguityType.MISSING_GROUPING,
    "ambiguous_reference": AmbiguityType.AMBIGUOUS_REFERENCE,
    "ambiguous_references": AmbiguityType.AMBIGUOUS_REFERENCE,
    "filter_status": AmbiguityType.AMBIGUOUS_REFERENCE,
    "missing_comparison_criteria": AmbiguityType.MISSING_COMPARISON,
    "missing_comparison": AmbiguityType.MISSING_COMPARISON,
    "missing_schema_concept": AmbiguityType.MISSING_SCHEMA_CONCEPT,
    "missing_concept": AmbiguityType.MISSING_SCHEMA_CONCEPT,
}


def _parse_ambiguity_type(raw_value: Any) -> AmbiguityType:
    if not isinstance(raw_value, str):
        return AmbiguityType.OTHER
    normalized = raw_value.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in _AMBIGUITY_ALIASES:
        return _AMBIGUITY_ALIASES[normalized]
    for member in AmbiguityType:
        if member.value == normalized:
            return member
    return AmbiguityType.OTHER


def _clamp_confidence(value: Any, default: float = 0.85) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, numeric))


def _normalize_question_key(text: str) -> str:
    return " ".join(text.lower().split()).rstrip("?.!")


class ClarificationEngine:
    """Detects ambiguity across 7 dimensions and asks one question at a time until READY_FOR_SQL."""

    def __init__(
        self,
        llm_service: LLMService,
        *,
        max_clarification_rounds: int = 5,
        ambiguity_detector: AmbiguityDetector | None = None,
    ) -> None:
        self._llm_service = llm_service
        self._max_clarification_rounds = max_clarification_rounds
        self._ambiguity_detector = ambiguity_detector or AmbiguityDetector()

    def score_ambiguity(
        self,
        question: str,
        schema: DatabaseSchema,
        *,
        nlu_analysis: NLUAnalysis | None = None,
        clarification_history: list[ClarificationAnswer] | None = None,
        corrections: list[str] | None = None,
    ) -> AmbiguityAssessment:
        """Calculate 0-100 ambiguity score and classification via AmbiguityDetector."""
        return self._ambiguity_detector.evaluate(
            question,
            schema,
            nlu_analysis=nlu_analysis,
            clarification_history=clarification_history,
            corrections=corrections,
        )

    def analyze(
        self,
        question: str,
        schema: DatabaseSchema,
        *,
        dialect: str,
        clarification_history: list[ClarificationAnswer] | None = None,
        clarification_round: int = 0,
        nlu_analysis: NLUAnalysis | None = None,
        corrections: list[str] | None = None,
        asked_questions: list[str] | None = None,
        session_context_summary: str = "",
        selected_interpretation: QueryInterpretation | None = None,
    ) -> AmbiguityAnalysis:
        """Evaluate ambiguity and return either one next question or READY_FOR_SQL."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ClarificationError("Question cannot be empty.")

        history = list(clarification_history or [])
        correction_list = list(corrections or [])
        asked_list = list(asked_questions or [])
        assessment = self.score_ambiguity(
            cleaned_question,
            schema,
            nlu_analysis=nlu_analysis,
            clarification_history=history,
            corrections=correction_list,
        )
        if clarification_round >= self._max_clarification_rounds:
            logger.info(
                "Reached max clarification rounds (%d); marking request READY_FOR_SQL.",
                self._max_clarification_rounds,
            )
            return AmbiguityAnalysis(
                status=ClarificationStatus.READY_FOR_SQL,
                is_ambiguous=False,
                confidence=0.85,
                summary="Clarification rounds completed; sufficient context collected for SQL generation.",
                ambiguity_assessment=assessment,
                resolved_clarifications=history,
                clarification_round=clarification_round,
                best_guess_interpretation=self.build_enriched_question(
                    cleaned_question, history, correction_list
                ),
            )

        messages = build_clarification_messages(
            question=cleaned_question,
            schema=schema,
            clarification_history=history,
            dialect=dialect,
            nlu_analysis=nlu_analysis,
            corrections=correction_list,
            asked_questions=asked_list,
            session_context_summary=session_context_summary,
            ambiguity_assessment=assessment,
            selected_interpretation=selected_interpretation,
        )
        try:
            payload, _ = self._llm_service.complete_json(messages)
        except LLMServiceError as exc:
            raise ClarificationError(
                f"Ambiguity detection failed: {exc.message}",
                original_error=exc,
            ) from exc

        return self._normalize_analysis(
            payload,
            cleaned_question,
            history,
            clarification_round,
            schema=schema,
            assessment=assessment,
            nlu_analysis=nlu_analysis,
            asked_list=asked_list,
            corrections=correction_list,
        )

    def record_answer(
        self,
        context: ConversationContext,
        question: ClarificationQuestion | None,
        answer_text: str,
    ) -> ConversationContext:
        """Return updated ConversationContext remembering the user's clarification response."""
        cleaned_answer = answer_text.strip()
        if not cleaned_answer:
            raise ClarificationError("Clarification answer cannot be empty.")

        updated = context.model_copy(deep=True)
        q_id = question.id if question else f"q{updated.clarification_round + 1}"
        q_text = question.question if question else "User clarification"

        updated.clarification_history.append(
            ClarificationAnswer(
                question_id=q_id,
                question_text=q_text,
                answer=cleaned_answer,
            )
        )
        updated.clarification_round += 1
        updated.enriched_question = self.build_enriched_question(
            updated.original_question,
            updated.clarification_history,
        )
        return updated

    def build_enriched_question(
        self,
        original_question: str,
        answers: list[ClarificationAnswer],
        corrections: list[str] | None = None,
    ) -> str:
        """Combine original user question with remembered answers and corrections."""
        parts: list[str] = [original_question.strip()]
        if answers:
            clauses = [f"{item.question_text} -> {item.answer}" for item in answers]
            parts.append(f"Clarified: {'; '.join(clauses)}")
        if corrections:
            parts.append(f"Corrections: {'; '.join(corrections)}")
        if len(parts) == 1:
            return parts[0]
        return f"{parts[0]} ({' | '.join(parts[1:])})"

    def _normalize_analysis(
        self,
        payload: dict[str, Any],
        question: str,
        history: list[ClarificationAnswer],
        clarification_round: int,
        *,
        schema: DatabaseSchema | None = None,
        assessment: AmbiguityAssessment | None = None,
        nlu_analysis: NLUAnalysis | None = None,
        asked_list: list[str] | None = None,
        corrections: list[str] | None = None,
    ) -> AmbiguityAnalysis:
        raw_status = str(payload.get("status") or "").strip().upper()
        is_ambiguous = bool(payload.get("is_ambiguous", False))
        if raw_status == ClarificationStatus.READY_FOR_SQL.value:
            is_ambiguous = False
        elif raw_status == ClarificationStatus.NEEDS_CLARIFICATION.value:
            is_ambiguous = True

        confidence = _clamp_confidence(payload.get("confidence", 0.85))
        summary = str(payload.get("summary") or "").strip()
        best_guess = str(payload.get("best_guess_interpretation") or "").strip()
        unresolvable_raw = payload.get("unresolvable_reason")
        unresolvable_reason = (
            str(unresolvable_raw).strip() if unresolvable_raw else None
        )

        raw_ambiguities = payload.get("detected_ambiguities") or []
        detected_ambiguities = [
            str(item).strip() for item in raw_ambiguities if str(item).strip()
        ]

        raw_types = payload.get("ambiguity_types") or []
        ambiguity_types: list[AmbiguityType] = []
        if isinstance(raw_types, list):
            for raw_t in raw_types:
                parsed = _parse_ambiguity_type(raw_t)
                if parsed not in ambiguity_types:
                    ambiguity_types.append(parsed)

        asked_keys = {_normalize_question_key(item.question_text) for item in history}
        if asked_list:
            asked_keys.update(_normalize_question_key(q) for q in asked_list)
        questions: list[ClarificationQuestion] = []
        raw_questions = payload.get("questions") or []
        if isinstance(raw_questions, list):
            for idx, item in enumerate(raw_questions, start=1):
                if not isinstance(item, dict):
                    continue
                q_text = str(item.get("question") or "").strip()
                if not q_text:
                    continue
                if _normalize_question_key(q_text) in asked_keys:
                    logger.info("Skipping duplicate clarification question: %s", q_text)
                    continue

                raw_options = item.get("options") or []
                options = [
                    str(opt).strip() for opt in raw_options if str(opt).strip()
                ][:5]
                q_type = _parse_ambiguity_type(item.get("ambiguity_type"))
                if q_type != AmbiguityType.OTHER and q_type not in ambiguity_types:
                    ambiguity_types.append(q_type)

                q_id = f"r{clarification_round + 1}_q1"
                questions.append(
                    ClarificationQuestion(
                        id=q_id,
                        question=q_text,
                        ambiguity_type=q_type,
                        rationale=str(item.get("rationale") or "").strip(),
                        options=options,
                        allow_multiple=bool(item.get("allow_multiple", False)),
                        allow_custom_input=bool(item.get("allow_custom_input", True)),
                        default_assumption=str(
                            item.get("default_assumption") or ""
                        ).strip(),
                    )
                )
                if len(questions) >= _MAX_QUESTIONS_PER_ROUND:
                    break

        if is_ambiguous and not questions:
            if unresolvable_reason and not history:
                questions.append(
                    ClarificationQuestion(
                        id=f"r{clarification_round + 1}_q1",
                        question=(
                            "The database may not directly contain the requested concept. "
                            "How would you like to proceed?"
                        ),
                        ambiguity_type=AmbiguityType.MISSING_SCHEMA_CONCEPT,
                        rationale=unresolvable_reason,
                        options=[
                            "Use closest available schema columns",
                            "Rephrase or narrow the question",
                        ],
                        allow_custom_input=True,
                        default_assumption="",
                    )
                )
            else:
                is_ambiguous = False

        if not is_ambiguous and assessment is not None and schema is not None:
            # Supporting signal: when ambiguity score is High or Very high (>= 51)
            # and rounds remain, reinforce with a targeted clarification question if unseen.
            if (
                assessment.level in (AmbiguityLevel.HIGH, AmbiguityLevel.VERY_HIGH)
                and not unresolvable_reason
                and clarification_round < self._max_clarification_rounds
            ):
                fallback_q = self._ambiguity_detector.suggest_fallback_question(
                    assessment,
                    schema,
                    clarification_round=clarification_round,
                )
                if (
                    fallback_q is not None
                    and _normalize_question_key(fallback_q.question) not in asked_keys
                ):
                    logger.info(
                        "Ambiguity score %d/100 (%s) triggered supporting clarification question.",
                        assessment.score,
                        assessment.level.value,
                    )
                    questions = [fallback_q]
                    is_ambiguous = True
                    if fallback_q.ambiguity_type not in ambiguity_types:
                        ambiguity_types.append(fallback_q.ambiguity_type)

        if (
            is_ambiguous
            and assessment is not None
            and assessment.score <= 15
            and clarification_round == 0
            and not unresolvable_reason
            and not (nlu_analysis and nlu_analysis.has_ambiguities_or_gaps())
        ):
            logger.info(
                "Ambiguity score %d/100 (%s); bypassing unnecessary clarification to proceed to SQL.",
                assessment.score,
                assessment.level.value,
            )
            is_ambiguous = False
            questions = []

        if not is_ambiguous:
            questions = []

        status = (
            ClarificationStatus.NEEDS_CLARIFICATION
            if is_ambiguous and questions
            else ClarificationStatus.READY_FOR_SQL
        )

        if not best_guess:
            best_guess = self.build_enriched_question(question, history, corrections)

        return AmbiguityAnalysis(
            status=status,
            is_ambiguous=status == ClarificationStatus.NEEDS_CLARIFICATION,
            confidence=confidence,
            summary=summary
            or (
                "Clarification requested to resolve query ambiguity."
                if status == ClarificationStatus.NEEDS_CLARIFICATION
                else "Sufficient information available; ready for SQL generation."
            ),
            ambiguity_types=ambiguity_types,
            detected_ambiguities=detected_ambiguities,
            ambiguity_assessment=assessment,
            current_question=questions[0] if questions else None,
            questions=questions,
            resolved_clarifications=history,
            clarification_round=clarification_round,
            best_guess_interpretation=best_guess,
            unresolvable_reason=unresolvable_reason,
        )

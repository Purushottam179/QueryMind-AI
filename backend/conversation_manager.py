"""Conversational context management across questions, clarifications, edits, and corrections."""

from __future__ import annotations

from backend.models import (
    AmbiguityType,
    ClarificationAnswer,
    ClarificationQuestion,
    ClarificationStatus,
    ConversationContext,
    ConversationSession,
    ConversationTurn,
    QueryInterpretation,
)
from utils.exceptions import ClarificationError


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().split()).rstrip("?.!")


class ConversationManager:
    """Manages structured multi-turn conversation state, history, edits, and corrections."""

    def create_session(self) -> ConversationSession:
        """Create a clean structured conversation session."""
        return ConversationSession()

    def start_question(
        self,
        session: ConversationSession,
        question: str,
    ) -> ConversationContext:
        """Start a new question in the session while archiving any prior context."""
        cleaned = (question or "").strip()
        if not cleaned:
            raise ClarificationError("Question cannot be empty.")

        if session.active_context is not None:
            session.completed_contexts.append(session.active_context)

        context = ConversationContext(
            original_question=cleaned,
            enriched_question=cleaned,
        )
        self._append_turn(
            session,
            context,
            role="user",
            turn_type="question",
            content=cleaned,
        )
        session.past_questions.append(cleaned)
        session.active_context = context
        return context

    def record_clarification_question(
        self,
        session: ConversationSession | None,
        context: ConversationContext,
        question: ClarificationQuestion,
    ) -> ConversationContext:
        """Record an AI clarification question to track history and avoid repeats."""
        normalized = _normalize_text(question.question)
        if normalized and all(
            _normalize_text(existing) != normalized
            for existing in context.asked_questions
        ):
            context.asked_questions.append(question.question)

        self._append_turn(
            session,
            context,
            role="assistant",
            turn_type="clarification_question",
            content=question.question,
            metadata={
                "question_id": question.id,
                "ambiguity_type": question.ambiguity_type.value,
                "options": list(question.options),
            },
        )
        if session is not None:
            session.active_context = context
        return context

    def record_clarification_answer(
        self,
        session: ConversationSession | None,
        context: ConversationContext,
        question: ClarificationQuestion | None,
        answer_text: str,
        *,
        question_id: str | None = None,
        question_text: str | None = None,
        ambiguity_type: AmbiguityType | None = None,
        available_options: list[str] | None = None,
    ) -> ConversationContext:
        """Store a user's clarification answer and update the combined request."""
        cleaned_answer = (answer_text or "").strip()
        if not cleaned_answer:
            raise ClarificationError("Clarification answer cannot be empty.")

        updated = context.model_copy(deep=True)
        resolved_q_id = (
            question_id
            or (question.id if question else f"r{updated.clarification_round + 1}_q1")
        )
        resolved_q_text = (
            question_text
            or (question.question if question else "User clarification")
        )
        resolved_type = (
            ambiguity_type
            or (question.ambiguity_type if question else AmbiguityType.OTHER)
        )
        resolved_options = (
            list(available_options)
            if available_options is not None
            else (list(question.options) if question else [])
        )

        if resolved_q_text and all(
            _normalize_text(existing) != _normalize_text(resolved_q_text)
            for existing in updated.asked_questions
        ):
            updated.asked_questions.append(resolved_q_text)

        updated.clarification_history.append(
            ClarificationAnswer(
                question_id=resolved_q_id,
                question_text=resolved_q_text,
                answer=cleaned_answer,
                ambiguity_type=resolved_type,
                available_options=resolved_options,
            )
        )
        updated.clarification_round += 1
        updated.enriched_question = self.build_combined_request(updated)

        self._append_turn(
            session,
            updated,
            role="user",
            turn_type="clarification_answer",
            content=cleaned_answer,
            metadata={"question_id": resolved_q_id, "question_text": resolved_q_text},
        )
        if session is not None:
            session.active_context = updated
        return updated

    def modify_clarification_answer(
        self,
        session: ConversationSession | None,
        context: ConversationContext,
        question_id: str,
        new_answer: str,
    ) -> ConversationContext:
        """Modify a previously stored clarification answer and recompute combined intent."""
        cleaned = (new_answer or "").strip()
        if not cleaned:
            raise ClarificationError("Updated clarification answer cannot be empty.")

        updated = context.model_copy(deep=True)
        target_item: ClarificationAnswer | None = None
        for item in updated.clarification_history:
            if item.question_id == question_id:
                target_item = item
                break

        if target_item is None:
            raise ClarificationError(
                f"Previous clarification answer '{question_id}' was not found."
            )

        previous_answer = target_item.answer
        target_item.answer = cleaned
        target_item.was_modified = True
        updated.clarification_status = ClarificationStatus.NEEDS_CLARIFICATION
        updated.enriched_question = self.build_combined_request(updated)

        self._append_turn(
            session,
            updated,
            role="user",
            turn_type="answer_edit",
            content=f"Changed '{target_item.question_text}' from '{previous_answer}' to '{cleaned}'",
            metadata={"question_id": question_id},
        )
        if session is not None:
            session.active_context = updated
        return updated

    def apply_correction(
        self,
        session: ConversationSession | None,
        context: ConversationContext,
        correction_text: str,
    ) -> ConversationContext:
        """Record a user's natural-language correction or refinement on the active request."""
        cleaned = (correction_text or "").strip()
        if not cleaned:
            raise ClarificationError("Correction text cannot be empty.")

        updated = context.model_copy(deep=True)
        updated.corrections.append(cleaned)
        updated.clarification_status = ClarificationStatus.NEEDS_CLARIFICATION
        updated.enriched_question = self.build_combined_request(updated)

        self._append_turn(
            session,
            updated,
            role="user",
            turn_type="correction",
            content=cleaned,
        )
        if session is not None:
            session.active_context = updated
        return updated

    def record_interpretation_selection(
        self,
        session: ConversationSession | None,
        context: ConversationContext,
        interpretation: QueryInterpretation,
    ) -> ConversationContext:
        """Persist the user's selected query interpretation and update combined intent."""
        updated = context.model_copy(deep=True)
        updated.selected_interpretation = interpretation
        if updated.detected_interpretations is not None:
            updated.detected_interpretations = updated.detected_interpretations.model_copy(
                update={
                    "selection_required": False,
                    "selected_interpretation": interpretation,
                }
            )

        summary_label = (
            f"{interpretation.title}"
            + (f" ({interpretation.metric_formula})" if interpretation.metric_formula else "")
        )
        answer_obj = ClarificationAnswer(
            question_id="interp_selection",
            question_text="Intended query interpretation",
            answer=summary_label,
            ambiguity_type=AmbiguityType.AMBIGUOUS_REFERENCE,
            available_options=(
                [item.title for item in updated.detected_interpretations.interpretations]
                if updated.detected_interpretations is not None
                else []
            ),
        )
        replaced = False
        for idx, existing in enumerate(updated.clarification_history):
            if existing.question_id == "interp_selection":
                answer_obj.was_modified = True
                updated.clarification_history[idx] = answer_obj
                replaced = True
                break
        if not replaced:
            updated.clarification_history.append(answer_obj)
            updated.clarification_round += 1

        updated.enriched_question = self.build_combined_request(updated)
        self._append_turn(
            session,
            updated,
            role="user",
            turn_type="interpretation_selection",
            content=f"Selected interpretation: {interpretation.title}",
            metadata={
                "interpretation_id": interpretation.id,
                "metric_formula": interpretation.metric_formula,
            },
        )
        if session is not None:
            session.active_context = updated
        return updated

    def record_sql_completion(
        self,
        session: ConversationSession | None,
        context: ConversationContext,
        sql: str,
        row_count: int,
    ) -> None:
        """Record completed SQL execution summary into conversation turns."""
        self._append_turn(
            session,
            context,
            role="assistant",
            turn_type="sql_result",
            content=f"Executed SQL ({row_count} rows): {sql}",
            metadata={"row_count": row_count},
        )
        if session is not None:
            session.active_context = context

    def has_asked_question(
        self, context: ConversationContext, candidate_question: str
    ) -> bool:
        """Return True if candidate_question was already asked or answered in context."""
        candidate_key = _normalize_text(candidate_question)
        if not candidate_key:
            return False
        asked_set = {_normalize_text(q) for q in context.asked_questions}
        answered_set = {
            _normalize_text(item.question_text) for item in context.clarification_history
        }
        return candidate_key in (asked_set | answered_set)

    def build_combined_request(self, context: ConversationContext) -> str:
        """Combine original user intent with all clarification answers and corrections."""
        parts: list[str] = [context.original_question.strip()]
        if context.selected_interpretation is not None:
            interp = context.selected_interpretation
            desc = f" — {interp.description}" if interp.description else ""
            parts.append(f"Selected Interpretation: {interp.title}{desc}")
        if context.clarification_history:
            clarified_clauses = [
                f"{item.question_text} -> {item.answer}"
                for item in context.clarification_history
                if item.question_id != "interp_selection"
            ]
            if clarified_clauses:
                parts.append(f"Clarifications: {'; '.join(clarified_clauses)}")
        if context.corrections:
            parts.append(f"User Corrections: {'; '.join(context.corrections)}")
        if len(parts) == 1:
            return parts[0]
        return f"{parts[0]} ({' | '.join(parts[1:])})"

    def build_session_context_summary(
        self,
        session: ConversationSession | None,
        *,
        max_previous: int = 3,
    ) -> str:
        """Summarize previous questions and resolutions from earlier turns in the session."""
        if session is None or not session.completed_contexts:
            return ""
        recent = session.completed_contexts[-max_previous:]
        lines: list[str] = []
        for idx, ctx in enumerate(recent, start=1):
            lines.append(f"{idx}. Previous Request: {ctx.enriched_question or ctx.original_question}")
        return "\n".join(lines)

    def reset_session(
        self, session: ConversationSession | None = None
    ) -> ConversationSession:
        """Reset conversation state cleanly while issuing a fresh ConversationSession."""
        if session is not None:
            session.active_context = None
            session.past_questions.clear()
            session.completed_contexts.clear()
            session.turn_log.clear()
        return self.create_session()

    def _append_turn(
        self,
        session: ConversationSession | None,
        context: ConversationContext,
        *,
        role: str,
        turn_type: str,
        content: str,
        metadata: dict[str, object] | None = None,
    ) -> None:
        next_id = (
            (len(session.turn_log) + 1)
            if session is not None
            else (len(context.turns) + 1)
        )
        turn = ConversationTurn(
            turn_id=next_id,
            role=role,  # type: ignore[arg-type]
            turn_type=turn_type,  # type: ignore[arg-type]
            content=content,
            metadata=metadata or {},
        )
        context.turns.append(turn)
        if session is not None:
            session.turn_log.append(turn)

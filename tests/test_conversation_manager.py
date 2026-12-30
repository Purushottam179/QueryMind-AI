"""Tests for ConversationManager, multi-turn history, edits, corrections, and reset."""

from __future__ import annotations

import pytest

from backend.conversation_manager import ConversationManager
from backend.models import AmbiguityType, ClarificationQuestion, ClarificationStatus
from utils.exceptions import ClarificationError


def test_conversation_manager_builds_combined_request_across_turns() -> None:
    mgr = ConversationManager()
    session = mgr.create_session()

    ctx = mgr.start_question(session, "Show me the top customers.")
    q1 = ClarificationQuestion(
        id="r1_q1",
        question="Based on what criteria?",
        ambiguity_type=AmbiguityType.AMBIGUOUS_RANKING,
        options=["Total spending", "Order count"],
    )
    ctx = mgr.record_clarification_question(session, ctx, q1)
    ctx = mgr.record_clarification_answer(session, ctx, q1, "Total spending")

    q2 = ClarificationQuestion(
        id="r2_q1",
        question="How many customers should I display?",
        ambiguity_type=AmbiguityType.UNCLEAR_NUMERICAL_CONDITION,
        options=["Top 5", "Top 10", "Top 20"],
    )
    ctx = mgr.record_clarification_question(session, ctx, q2)
    ctx = mgr.record_clarification_answer(session, ctx, q2, "Top 10")

    assert ctx.clarification_round == 2
    assert len(ctx.clarification_history) == 2
    assert "Show me the top customers." in ctx.enriched_question
    assert "Total spending" in ctx.enriched_question
    assert "Top 10" in ctx.enriched_question
    assert mgr.has_asked_question(ctx, "based on what criteria") is True
    assert mgr.has_asked_question(ctx, "Which city?") is False
    assert len(session.turn_log) == 5


def test_modify_previous_answer_and_apply_correction() -> None:
    mgr = ConversationManager()
    session = mgr.create_session()
    ctx = mgr.start_question(session, "Show me the top customers.")

    q1 = ClarificationQuestion(
        id="r1_q1",
        question="Based on what criteria?",
        ambiguity_type=AmbiguityType.AMBIGUOUS_RANKING,
        options=["Total spending", "Order count"],
    )
    ctx = mgr.record_clarification_answer(session, ctx, q1, "Total spending")
    ctx.clarification_status = ClarificationStatus.READY_FOR_SQL

    # Modify previous answer
    ctx = mgr.modify_clarification_answer(session, ctx, "r1_q1", "Order count")
    assert ctx.clarification_history[0].answer == "Order count"
    assert ctx.clarification_history[0].was_modified is True
    assert "Order count" in ctx.enriched_question
    assert "Total spending" not in ctx.enriched_question
    assert ctx.clarification_status == ClarificationStatus.NEEDS_CLARIFICATION

    # Apply natural-language correction
    ctx = mgr.apply_correction(session, ctx, "Actually show top 5 only")
    assert ctx.corrections == ["Actually show top 5 only"]
    assert "Actually show top 5 only" in ctx.enriched_question

    with pytest.raises(ClarificationError):
        mgr.modify_clarification_answer(session, ctx, "missing_id", "Value")


def test_session_archives_previous_questions_and_resets_cleanly() -> None:
    mgr = ConversationManager()
    session = mgr.create_session()

    first_ctx = mgr.start_question(session, "Count customers by city")
    mgr.record_sql_completion(session, first_ctx, "SELECT city, COUNT(*) FROM customers GROUP BY city", 7)

    second_ctx = mgr.start_question(session, "Now filter by New York")
    assert session.past_questions == ["Count customers by city", "Now filter by New York"]
    assert len(session.completed_contexts) == 1
    assert "Count customers by city" in mgr.build_session_context_summary(session)
    assert session.active_context is second_ctx

    fresh = mgr.reset_session(session)
    assert fresh.active_context is None
    assert fresh.past_questions == []
    assert fresh.completed_contexts == []
    assert fresh.turn_log == []

"""Shared prompt formatting helpers for schema context and clarification logs."""

from __future__ import annotations

from backend.models import ClarificationAnswer, DatabaseSchema


def build_schema_context_block(schema: DatabaseSchema, include_samples: bool = True) -> str:
    """Format DatabaseSchema into a deterministic prompt context section."""
    return schema.to_prompt_context(include_samples=include_samples)


def format_clarification_history(answers: list[ClarificationAnswer]) -> str:
    """Format resolved clarification Q&A pairs for prompt consumption."""
    if not answers:
        return "None provided yet."
    lines: list[str] = []
    for idx, item in enumerate(answers, start=1):
        lines.append(f"{idx}. Question: {item.question_text}")
        lines.append(f"   User Answer: {item.answer}")
    return "\n".join(lines)

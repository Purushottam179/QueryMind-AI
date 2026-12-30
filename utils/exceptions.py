"""Domain exception hierarchy for the Text-to-SQL application."""

from __future__ import annotations

from typing import Any


class TextToSQLError(Exception):
    """Base exception for all application-level errors."""

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        original_error: Exception | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}
        self.original_error = original_error


class ConfigurationError(TextToSQLError):
    """Raised when application settings or environment variables are invalid."""


class DatabaseConnectionError(TextToSQLError):
    """Raised when database connectivity or switching fails."""


class SchemaExtractionError(TextToSQLError):
    """Raised when database schema metadata cannot be inspected."""


class LLMServiceError(TextToSQLError):
    """Raised when an LLM provider request fails or returns unusable output."""


class NLUError(TextToSQLError):
    """Raised when natural language understanding analysis fails."""


class ClarificationError(TextToSQLError):
    """Raised when ambiguity analysis or clarification processing fails."""


class SQLGenerationError(TextToSQLError):
    """Raised when SQL generation or repair fails."""


class SQLValidationError(TextToSQLError):
    """Raised when SQL fails AST parsing, safety checks, or schema grounding."""


class QueryExecutionError(TextToSQLError):
    """Raised when validated SQL execution fails at runtime."""


class VisualizationError(TextToSQLError):
    """Raised when building a chart specification or Plotly figure fails."""


class ResultExplanationError(TextToSQLError):
    """Raised when generating a natural-language result explanation fails."""

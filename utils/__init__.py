"""Cross-cutting utilities package for configuration, logging, exceptions, and helpers."""

from utils.config import AppSettings, PROVIDER_PRESETS, get_settings
from utils.exceptions import (
    ClarificationError,
    ConfigurationError,
    DatabaseConnectionError,
    LLMServiceError,
    NLUError,
    QueryExecutionError,
    ResultExplanationError,
    SchemaExtractionError,
    SQLGenerationError,
    SQLValidationError,
    TextToSQLError,
    VisualizationError,
)
from utils.logger import configure_logging, get_logger

__all__ = [
    "AppSettings",
    "PROVIDER_PRESETS",
    "get_settings",
    "TextToSQLError",
    "ConfigurationError",
    "DatabaseConnectionError",
    "SchemaExtractionError",
    "LLMServiceError",
    "NLUError",
    "ClarificationError",
    "SQLGenerationError",
    "SQLValidationError",
    "QueryExecutionError",
    "ResultExplanationError",
    "VisualizationError",
    "configure_logging",
    "get_logger",
]

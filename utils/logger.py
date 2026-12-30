"""Centralized logging configuration with sensitive-credential redaction."""

from __future__ import annotations

import logging
import re
import sys

_SENSITIVE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(gsk_[A-Za-z0-9_-]{8,})"), "***REDACTED_GROQ_KEY***"),
    (re.compile(r"(sk-[A-Za-z0-9_-]{8,})"), "***REDACTED_API_KEY***"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._-]+", re.IGNORECASE), r"\1***REDACTED***"),
    (re.compile(r"(://[^:\s/]+:)([^@\s/]+)(@)"), r"\1***\3"),
)


class SensitiveDataFilter(logging.Filter):
    """Logging filter that redacts API keys, bearer tokens, and DB passwords."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = message
        for pattern, replacement in _SENSITIVE_PATTERNS:
            redacted = pattern.sub(replacement, redacted)
        if redacted != message:
            record.msg = redacted
            record.args = ()
        return True


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger formatting and redaction filters once."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        handler.addFilter(SensitiveDataFilter())
        root_logger.addHandler(handler)
    else:
        for handler in root_logger.handlers:
            if not any(isinstance(flt, SensitiveDataFilter) for flt in handler.filters):
                handler.addFilter(SensitiveDataFilter())


def get_logger(name: str) -> logging.Logger:
    """Retrieve a module-scoped logger with redaction safety."""
    return logging.getLogger(name)

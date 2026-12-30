"""Pure utility helpers for JSON extraction, SQL dialect mapping, and formatting."""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlparse, urlunparse

_FENCE_PATTERN = re.compile(
    r"^\s*```(?:json|sql)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)

_SQLALCHEMY_TO_SQLGLOT_DIALECT: dict[str, str] = {
    "sqlite": "sqlite",
    "sqlite3": "sqlite",
    "postgresql": "postgres",
    "postgres": "postgres",
    "psycopg": "postgres",
    "psycopg2": "postgres",
    "mysql": "mysql",
    "pymysql": "mysql",
    "mariadb": "mysql",
    "mssql": "tsql",
    "pyodbc": "tsql",
    "tsql": "tsql",
    "oracle": "oracle",
    "duckdb": "duckdb",
    "bigquery": "bigquery",
    "snowflake": "snowflake",
}


def strip_markdown_fences(text: str) -> str:
    """Remove wrapping markdown code fences such as ```sql ... ``` or ```json ... ```."""
    cleaned = text.strip()
    match = _FENCE_PATTERN.match(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from LLM output, tolerating markdown fences or extra prose."""
    cleaned = strip_markdown_fences(text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start == -1:
        raise ValueError("No JSON object opening brace '{' found in text.")

    depth = 0
    in_string = False
    escape_next = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start : idx + 1]
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        return parsed
                    raise ValueError("Extracted JSON value is not an object.")

    raise ValueError("Unbalanced JSON object braces in response text.")


def map_sqlalchemy_to_sqlglot_dialect(sa_dialect: str) -> str:
    """Normalize a SQLAlchemy dialect/driver string to a SQLGlot dialect identifier."""
    base = sa_dialect.split("+")[0].strip().lower()
    return _SQLALCHEMY_TO_SQLGLOT_DIALECT.get(base, base or "sqlite")


def mask_database_url(database_url: str) -> str:
    """Mask embedded credentials inside a SQLAlchemy connection URL for safe display."""
    if not database_url:
        return ""
    if database_url.startswith("sqlite"):
        return database_url
    try:
        parsed = urlparse(database_url)
        if parsed.password:
            netloc = parsed.netloc.replace(f":{parsed.password}@", ":***@")
            return urlunparse(parsed._replace(netloc=netloc))
        return database_url
    except ValueError:
        return re.sub(r":([^:@/]+)@", ":***@", database_url)


def format_duration_ms(duration_ms: float) -> str:
    """Format millisecond duration into a human-friendly string."""
    if duration_ms < 1000:
        return f"{duration_ms:.0f} ms"
    return f"{duration_ms / 1000:.2f} s"


def truncate_text(text: str, max_len: int = 120) -> str:
    """Truncate text cleanly with an ellipsis when exceeding max_len."""
    if len(text) <= max_len:
        return text
    return f"{text[: max(0, max_len - 3)].rstrip()}..."

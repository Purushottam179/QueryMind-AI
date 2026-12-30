"""Application configuration powered by environment variables and .env files."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROVIDER_PRESETS: dict[str, dict[str, str | list[str]]] = {
    "groq": {
        "label": "Groq (OpenAI-Compatible)",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "models": [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "qwen/qwen3-32b",
            "meta-llama/llama-4-scout-17b-16e-instruct",
        ],
    },
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "models": [
            "gpt-4o-mini",
            "gpt-4o",
            "gpt-4.1-mini",
        ],
    },
    "custom": {
        "label": "Custom OpenAI-Compatible Endpoint",
        "base_url": "http://localhost:11434/v1",
        "default_model": "llama3.1",
        "models": ["llama3.1", "qwen2.5-coder"],
    },
}


class AppSettings(BaseSettings):
    """Centralized, validated settings for backend, LLM, database, and UI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "QUERYMIND AI"

    # LLM configuration
    llm_provider: str = "groq"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "llama-3.3-70b-versatile"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.5)
    llm_max_tokens: int = Field(default=1500, ge=128, le=16384)
    llm_timeout_seconds: float = Field(default=30.0, gt=1.0, le=300.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    # Database configuration
    database_url: str = "sqlite:///database/retail_analytics.db"
    default_sqlite_path: str = "database/retail_analytics.db"
    auto_seed_sample_db: bool = True

    # Safety & Pipeline Guardrails
    max_query_rows: int = Field(default=1000, ge=1, le=50000)
    query_timeout_seconds: int = Field(default=15, ge=1, le=300)
    approved_tables: str = ""
    allow_select_star: bool = True
    max_clarification_rounds: int = Field(default=5, ge=0, le=10)
    max_sql_repair_attempts: int = Field(default=2, ge=0, le=5)
    sample_rows_per_table: int = Field(default=3, ge=0, le=10)

    # Logging
    log_level: str = "INFO"

    @field_validator("llm_provider")
    @classmethod
    def _normalize_provider(cls, value: str) -> str:
        normalized = value.strip().lower()
        return normalized if normalized in PROVIDER_PRESETS else "custom"

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        return value.strip().upper() or "INFO"

    @property
    def resolved_base_url(self) -> str:
        """Return effective OpenAI-compatible base URL based on provider and explicit setting."""
        base = self.llm_base_url.strip()
        if base:
            if (
                self.llm_provider == "openai"
                and base == PROVIDER_PRESETS["groq"]["base_url"]
            ):
                return str(PROVIDER_PRESETS["openai"]["base_url"])
            return base
        preset = PROVIDER_PRESETS.get(self.llm_provider, PROVIDER_PRESETS["groq"])
        return str(preset["base_url"])

    @property
    def resolved_default_sqlite_path(self) -> Path:
        """Return normalized Path object for the default sample SQLite file."""
        return Path(self.default_sqlite_path)

    @property
    def approved_tables_list(self) -> list[str]:
        """Parse comma-separated approved table allowlist into cleaned table names."""
        if not self.approved_tables.strip():
            return []
        return [t.strip() for t in self.approved_tables.split(",") if t.strip()]


def _read_streamlit_secrets() -> dict[str, Any]:
    """Safely load optional configuration keys from Streamlit secrets without failing outside UI."""
    try:
        import streamlit as st

        secrets_obj = st.secrets
        if not hasattr(secrets_obj, "to_dict"):
            return {}
        raw = secrets_obj.to_dict()
    except Exception:
        return {}

    if not isinstance(raw, dict):
        return {}

    valid_fields = set(AppSettings.model_fields.keys())
    extracted: dict[str, Any] = {}

    def _consume_mapping(mapping: dict[str, Any]) -> None:
        for k, v in mapping.items():
            if not isinstance(k, str):
                continue
            key_lower = k.strip().lower()
            if key_lower in valid_fields and v not in (None, ""):
                extracted[key_lower] = v
            elif key_lower in ("groq_api_key", "openai_api_key") and v not in (None, ""):
                extracted.setdefault("llm_api_key", v)

    _consume_mapping(raw)
    for section_key in ("llm", "database", "security", "secrets"):
        sub = raw.get(section_key)
        if isinstance(sub, dict):
            _consume_mapping(sub)

    return extracted


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached application settings loaded from env, .env, and Streamlit secrets."""
    secret_overrides = _read_streamlit_secrets()
    # Environment variables always take precedence over secrets.toml entries
    filtered_overrides = {
        field_name: value
        for field_name, value in secret_overrides.items()
        if os.getenv(field_name.upper()) is None and os.getenv(field_name) is None
    }
    settings = AppSettings(**filtered_overrides)

    # Support standard GROQ_API_KEY / GROQ_MODEL / OPENAI_API_KEY aliases in OS env or .env
    dotenv_map = (
        {str(k).upper(): str(v) for k, v in dotenv_values(".env").items() if v is not None}
        if Path(".env").exists()
        else {}
    )
    placeholder_keys = {
        "",
        "your_groq_api_key_here",
        "your_groq_or_openai_api_key_here",
        "your_api_key_here",
        "changeme",
    }

    groq_model = (os.getenv("GROQ_MODEL") or dotenv_map.get("GROQ_MODEL", "")).strip()
    if groq_model and os.getenv("LLM_MODEL") is None and not dotenv_map.get("LLM_MODEL"):
        settings = settings.model_copy(update={"llm_model": groq_model})

    current_key = settings.llm_api_key.strip()
    if current_key in placeholder_keys:
        settings = settings.model_copy(update={"llm_api_key": ""})

    if not settings.llm_api_key.strip():
        groq_key = (os.getenv("GROQ_API_KEY") or dotenv_map.get("GROQ_API_KEY", "")).strip()
        openai_key = (os.getenv("OPENAI_API_KEY") or dotenv_map.get("OPENAI_API_KEY", "")).strip()
        if groq_key and groq_key not in placeholder_keys:
            settings = settings.model_copy(update={"llm_api_key": groq_key})
        elif openai_key and openai_key not in placeholder_keys:
            updates: dict[str, Any] = {"llm_api_key": openai_key}
            if settings.llm_provider == "groq" and os.getenv("LLM_PROVIDER") is None:
                updates["llm_provider"] = "openai"
                updates["llm_base_url"] = str(PROVIDER_PRESETS["openai"]["base_url"])
                if settings.llm_model == str(PROVIDER_PRESETS["groq"]["default_model"]):
                    updates["llm_model"] = str(PROVIDER_PRESETS["openai"]["default_model"])
            settings = settings.model_copy(update=updates)

    return settings

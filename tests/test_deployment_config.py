"""Tests for deployment readiness, Streamlit secrets loading, gitignore hygiene, and DB init fallback."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from sqlalchemy.exc import OperationalError

from database import initializer
from utils.config import AppSettings, get_settings
from utils.logger import SensitiveDataFilter


def test_gitignore_and_templates_exclude_real_secrets_and_dbs() -> None:
    root = Path(__file__).resolve().parent.parent
    gitignore = (root / ".gitignore").read_text(encoding="utf-8")
    for pattern in (
        ".env",
        ".streamlit/secrets.toml",
        "database/*.db",
        "database/.uploads/",
        "*.key",
    ):
        assert pattern in gitignore

    env_example = (root / ".env.example").read_text(encoding="utf-8")
    assert "GROQ_API_KEY=your_groq_api_key_here" in env_example
    assert "gsk_" not in env_example and "sk-" not in env_example

    secrets_example = (root / ".streamlit" / "secrets.toml.example").read_text(
        encoding="utf-8"
    )
    assert 'GROQ_API_KEY = "your_groq_api_key_here"' in secrets_example
    assert "gsk_" not in secrets_example


def test_get_settings_loads_streamlit_secrets_and_env_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import streamlit as st

    class _FakeSecrets:
        def to_dict(self) -> dict[str, object]:
            return {
                "LLM_PROVIDER": "groq",
                "GROQ_API_KEY": "gsk_from_streamlit_secrets_test",
                "database": {"DATABASE_URL": "sqlite:///database/custom_cloud.db"},
            }

    get_settings.cache_clear()
    try:
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.setattr(st, "secrets", _FakeSecrets())

        loaded = get_settings()
        assert loaded.llm_api_key == "gsk_from_streamlit_secrets_test"
        assert loaded.database_url == "sqlite:///database/custom_cloud.db"

        # Environment variable overrides secrets.toml
        get_settings.cache_clear()
        monkeypatch.setenv("LLM_API_KEY", "sk_from_env_override")
        loaded_env = get_settings()
        assert loaded_env.llm_api_key == "sk_from_env_override"

        # Supports standard OPENAI_API_KEY fallback when LLM_API_KEY is unset
        get_settings.cache_clear()
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        monkeypatch.setattr(st, "secrets", {})
        monkeypatch.setenv("OPENAI_API_KEY", "sk_from_openai_alias")
        loaded_openai = get_settings()
        assert loaded_openai.llm_api_key == "sk_from_openai_alias"
        assert loaded_openai.llm_provider == "openai"
    finally:
        get_settings.cache_clear()


def test_ensure_database_initialized_falls_back_to_temp_on_readonly_fs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    readonly_target = tmp_path / "readonly_dir" / "retail_analytics.db"
    fallback_dir = tmp_path / "writable_temp"
    monkeypatch.setattr(initializer.tempfile, "gettempdir", lambda: str(fallback_dir))

    real_seed = initializer.seed_sample_database

    def _mock_seed_oserror(path: str | Path, *, force: bool = False) -> Path:
        p = Path(path)
        if "readonly_dir" in p.as_posix():
            raise PermissionError("Read-only deployment mount")
        return real_seed(p, force=force)

    monkeypatch.setattr(initializer, "seed_sample_database", _mock_seed_oserror)

    settings = AppSettings(
        database_url=f"sqlite:///{readonly_target.as_posix()}",
        auto_seed_sample_db=True,
    )
    mgr = initializer.create_connection_manager(settings)
    try:
        ok, _ = mgr.test_connection()
        assert ok is True
        expected_fallback = fallback_dir / "querymind_ai" / "retail_analytics.db"
        assert expected_fallback.exists()
        assert "retail_analytics.db" in mgr.database_url
    finally:
        mgr.dispose()

    # Streamlit Cloud mounts often raise SQLAlchemy OperationalError during CREATE TABLE
    cloud_target = tmp_path / "cloud_readonly_dir" / "retail_analytics.db"
    cloud_fallback = tmp_path / "writable_temp_sql"
    monkeypatch.setattr(initializer.tempfile, "gettempdir", lambda: str(cloud_fallback))

    def _mock_seed_operational_error(path: str | Path, *, force: bool = False) -> Path:
        p = Path(path)
        if "cloud_readonly_dir" in p.as_posix():
            raise OperationalError(
                "CREATE TABLE customers (...)",
                {},
                Exception("attempt to write a readonly database"),
            )
        return real_seed(p, force=force)

    monkeypatch.setattr(initializer, "seed_sample_database", _mock_seed_operational_error)

    cloud_settings = AppSettings(
        database_url=f"sqlite:///{cloud_target.as_posix()}",
        auto_seed_sample_db=True,
    )
    cloud_mgr = initializer.create_connection_manager(cloud_settings)
    try:
        ok, _ = cloud_mgr.test_connection()
        assert ok is True
        assert (cloud_fallback / "querymind_ai" / "retail_analytics.db").exists()
    finally:
        cloud_mgr.dispose()


def test_sensitive_data_filter_redacts_keys_and_db_passwords() -> None:
    flt = SensitiveDataFilter()
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Connected gsk_abcdef1234567890 and postgresql://admin:supersecret@db.host/app",
        args=(),
        exc_info=None,
    )
    assert flt.filter(record) is True
    assert "gsk_abcdef" not in record.msg
    assert "supersecret" not in record.msg
    assert "***REDACTED_GROQ_KEY***" in record.msg
    assert "postgresql://admin:***@db.host/app" in record.msg

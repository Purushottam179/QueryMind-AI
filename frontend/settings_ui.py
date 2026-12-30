"""Settings section for configuring LLM API, database connections, and security guardrails."""

from __future__ import annotations

import streamlit as st

from database.initializer import resolve_sample_database_url
from frontend.state import (
    AppServices,
    is_clarification_bypassed,
    is_sql_preview_enabled,
    save_uploaded_sqlite,
    set_clarification_bypassed,
    set_sql_preview_enabled,
    switch_database_connection,
)
from frontend.styles import render_pill
from utils.config import PROVIDER_PRESETS
from utils.exceptions import DatabaseConnectionError, SchemaExtractionError


def render_settings(services: AppServices) -> None:
    """Render clean card-based configuration for LLM, database, clarification, and security."""
    st.markdown(
        """
        <div class="qm-hero">
            <div class="qm-hero-left">
                <div>
                    <h1>Settings</h1>
                    <p>Configure AI provider credentials, database connectivity, and SQL security policies.</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_llm, tab_db, tab_security = st.tabs(
        ["AI & LLM Provider", "Database Connection", "Clarification & Security"]
    )

    with tab_llm:
        _render_llm_settings(services)

    with tab_db:
        _render_database_settings(services)

    with tab_security:
        _render_security_settings(services)


def _render_llm_settings(services: AppServices) -> None:
    is_ready = services.llm_service.is_configured()
    st.markdown(
        render_pill(
            f"Active Model: {services.llm_service.model}" if is_ready else "API Key Required",
            "success" if is_ready else "warn",
        ),
        unsafe_allow_html=True,
    )

    provider_keys = list(PROVIDER_PRESETS.keys())
    default_provider = (
        services.settings.llm_provider
        if services.settings.llm_provider in provider_keys
        else "groq"
    )
    selected_provider = st.selectbox(
        "LLM Provider Preset",
        options=provider_keys,
        index=provider_keys.index(default_provider),
        format_func=lambda key: str(PROVIDER_PRESETS[key]["label"]),
        key="settings_llm_provider",
    )
    preset = PROVIDER_PRESETS[selected_provider]
    fetched_models: list[str] = st.session_state.get("settings_fetched_models", [])
    suggested_models = list(dict.fromkeys(fetched_models + list(preset["models"])))

    if st.session_state.get("_settings_last_provider") != selected_provider:
        st.session_state["_settings_last_provider"] = selected_provider
        st.session_state["settings_llm_base_url"] = str(preset["base_url"])
        st.session_state["settings_llm_model_select"] = str(preset["default_model"])
        st.session_state.pop("settings_fetched_models", None)

    base_url_input = st.text_input(
        "OpenAI-Compatible Base URL",
        value=services.llm_service.base_url or str(preset["base_url"]),
        key="settings_llm_base_url",
    )

    col_mod, col_fetch = st.columns([3, 1.3])
    with col_mod:
        model_options = suggested_models + ["Custom..."]
        default_mod_idx = (
            model_options.index(services.llm_service.model)
            if services.llm_service.model in model_options
            else 0
        )
        model_choice = st.selectbox(
            "Model",
            options=model_options,
            index=default_mod_idx,
            key="settings_llm_model_select",
        )
    with col_fetch:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        fetch_clicked = st.button(
            "↻ Fetch Models",
            use_container_width=True,
            key="settings_fetch_models",
        )

    if model_choice == "Custom...":
        model_input = st.text_input(
            "Custom Model Identifier",
            value=services.llm_service.model,
            key="settings_llm_custom_model",
        )
    else:
        model_input = model_choice

    api_key_input = st.text_input(
        "API Key",
        value="",
        type="password",
        placeholder="Loaded from .env (enter to override in session)",
        key="settings_llm_api_key",
    )
    if api_key_input.strip().startswith("sk-") and selected_provider == "groq":
        st.warning(
            "This key starts with `sk-` (OpenAI format), while `Groq` is selected (`gsk_...`). "
            "Switch **LLM Provider Preset** above to **OpenAI** if this is an OpenAI key."
        )

    if fetch_clicked:
        if api_key_input.strip():
            services.llm_service.update_config(
                api_key=api_key_input,
                base_url=base_url_input,
                model=model_input,
                provider=selected_provider,
            )
        discovered = services.llm_service.list_available_models()
        if discovered:
            st.session_state["settings_fetched_models"] = discovered
            if model_input not in discovered:
                st.session_state["settings_llm_model_select"] = discovered[0]
            st.success(f"Found {len(discovered)} accessible chat model(s).")
            st.rerun()
        else:
            st.warning(
                "Could not fetch models. Save a valid API key first or verify provider/base URL."
            )
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=float(services.settings.llm_temperature),
        step=0.05,
        key="settings_llm_temp",
    )

    col_save, col_test, _ = st.columns([1.2, 1.3, 2])
    with col_save:
        save_clicked = st.button(
            "Save LLM Settings",
            type="primary",
            use_container_width=True,
            key="settings_save_llm",
        )
    with col_test:
        test_clicked = st.button(
            "Test API Connection",
            type="secondary",
            use_container_width=True,
            key="settings_test_llm",
        )

    if save_clicked:
        services.llm_service.update_config(
            api_key=api_key_input if api_key_input.strip() else None,
            base_url=base_url_input,
            model=model_input,
            provider=selected_provider,
            temperature=temperature,
        )
        st.success(
            f"Updated {services.llm_service.sdk_name.upper()} SDK configuration to `{services.llm_service.model}`."
        )
        st.rerun()

    if test_clicked:
        services.llm_service.update_config(
            api_key=api_key_input if api_key_input.strip() else None,
            base_url=base_url_input,
            model=model_input,
            provider=selected_provider,
            temperature=temperature,
        )
        with st.spinner("Testing LLM API connectivity..."):
            ok, msg = services.llm_service.test_connection()
        if ok:
            st.success(msg)
        else:
            st.error(msg)


def _render_database_settings(services: AppServices) -> None:
    ok, msg = services.connection_manager.test_connection()
    st.markdown(
        render_pill(msg, "success" if ok else "error"),
        unsafe_allow_html=True,
    )

    mode = st.radio(
        "Database Source",
        options=["Built-in Sample Retail SQLite", "Upload SQLite (.db)", "Custom SQLAlchemy URL"],
        key="settings_db_mode",
    )
    if mode == "Built-in Sample Retail SQLite":
        if st.button("Reconnect Sample Retail DB", type="primary", key="settings_connect_sample"):
            try:
                sample_url = resolve_sample_database_url(services.settings)
                switch_database_connection(services, sample_url)
                st.success("Connected to sample retail_analytics.db.")
                st.rerun()
            except DatabaseConnectionError as exc:
                st.error(exc.message)

    elif mode == "Upload SQLite (.db)":
        uploaded = st.file_uploader(
            "Choose a SQLite file",
            type=["db", "sqlite", "sqlite3"],
            key="settings_sqlite_upload",
        )
        if uploaded is not None and st.button(
            "Load Uploaded SQLite Database",
            type="primary",
            key="settings_load_upload",
        ):
            try:
                new_url = save_uploaded_sqlite(uploaded.name, uploaded.getvalue())
                switch_database_connection(services, new_url)
                st.success(f"Connected to `{uploaded.name}`.")
                st.rerun()
            except DatabaseConnectionError as exc:
                st.error(exc.message)

    else:
        custom_url = st.text_input(
            "SQLAlchemy Connection URL",
            type="password",
            placeholder="postgresql+psycopg2://user:password@host:5432/dbname",
            key="settings_custom_db_url",
        )
        if st.button("Connect Custom Database", type="primary", key="settings_connect_custom"):
            try:
                switch_database_connection(services, custom_url)
                st.success("Connected to custom database.")
                st.rerun()
            except DatabaseConnectionError as exc:
                st.error(exc.message)


def _render_security_settings(services: AppServices) -> None:
    enable_clarification = st.toggle(
        "Enable Intelligent Clarification Engine",
        value=not is_clarification_bypassed(),
        help="Detects ambiguous questions and asks clarifying questions before generating SQL.",
        key="settings_enable_clarification",
    )
    set_clarification_bypassed(not enable_clarification)

    preview_enabled = st.toggle(
        "Preview Generated SQL Before Execution",
        value=is_sql_preview_enabled(),
        help="Displays validated SQL and explanation in a preview editor before querying the database.",
        key="settings_preview_before_exec",
    )
    set_sql_preview_enabled(preview_enabled)

    col_lim, col_to = st.columns(2)
    with col_lim:
        max_rows = st.number_input(
            "Maximum Result Limit (Rows)",
            min_value=10,
            max_value=10000,
            value=int(services.sql_validator.max_rows),
            step=50,
            key="settings_max_rows",
        )
    with col_to:
        timeout_sec = st.number_input(
            "Query Execution Timeout (Seconds)",
            min_value=1,
            max_value=120,
            value=int(services.query_executor.timeout_seconds),
            step=1,
            key="settings_timeout_sec",
        )

    try:
        all_tables = services.schema_service.extract_schema().table_names()
    except SchemaExtractionError:
        all_tables = []

    current_approved = services.sql_validator.approved_tables
    default_selected = (
        [t for t in all_tables if t.lower() in current_approved]
        if current_approved
        else all_tables
    )
    selected_tables = st.multiselect(
        "Approved Database Tables",
        options=all_tables,
        default=default_selected,
        key="settings_approved_tables",
    )

    services.sql_validator.update_policy(
        max_rows=int(max_rows),
        approved_tables=selected_tables if len(selected_tables) < len(all_tables) else [],
    )
    services.query_executor.update_limits(
        max_rows=int(max_rows),
        timeout_seconds=float(timeout_sec),
    )
    st.caption(
        f"Active Policy: Read-Only `SELECT` via SQLGlot · Max `{services.sql_validator.max_rows}` rows · "
        f"Timeout `{int(services.query_executor.timeout_seconds)}s` · Parameterized binds enabled."
    )

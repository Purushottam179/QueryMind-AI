"""Centralized Streamlit session_state management and service wiring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import streamlit as st

from backend.clarification_engine import ClarificationEngine
from backend.conversation_manager import ConversationManager
from backend.interpretation_detector import InterpretationDetector
from backend.models import (
    ClarificationAnswer,
    ConversationContext,
    ConversationSession,
    PipelineResponse,
)
from backend.nlu_engine import NaturalLanguageUnderstandingEngine
from backend.pipeline import TextToSQLPipeline
from backend.query_execution_engine import QueryExecutionEngine
from backend.result_explanation_engine import ResultExplanationEngine
from backend.sql_generation_engine import SQLGenerationEngine
from backend.sql_optimization_engine import SQLOptimizationEngine
from backend.sql_validation_engine import SQLValidationEngine
from backend.visualization_engine import VisualizationEngine
from database.connection_manager import DatabaseConnectionManager
from database.initializer import create_connection_manager
from services.llm_service import LLMService
from services.query_history_service import QueryHistoryService
from services.schema_service import SchemaExtractionService
from utils.config import AppSettings
from utils.logger import get_logger

logger = get_logger(__name__)

_CONTAINER_KEY = "_app_services"
_ACTIVE_RESPONSE_KEY = "active_pipeline_response"
_CONVERSATION_SESSION_KEY = "conversation_session"
_CONVERSATION_CONTEXT_KEY = "conversation_context"
_CLARIFICATION_TRANSCRIPT_KEY = "clarification_transcript"
_QUESTION_DRAFT_KEY = "question_draft"
_BYPASS_CLARIFICATION_KEY = "bypass_clarification"
_PREVIEW_BEFORE_EXECUTE_KEY = "preview_sql_before_execute"
_ACTIVE_PAGE_KEY = "active_nav_page"
_UPLOADED_DB_PATH_KEY = "uploaded_sqlite_path"
_TEMP_UPLOAD_DIR = Path("database/.uploads")

NAV_PAGES: tuple[str, ...] = (
    "Dashboard",
    "AI Query Assistant",
    "Database Explorer",
    "Query History",
    "Analytics",
    "Settings",
)


@dataclass
class AppServices:
    """Dependency container bound to the user's Streamlit session."""

    settings: AppSettings
    connection_manager: DatabaseConnectionManager
    llm_service: LLMService
    schema_service: SchemaExtractionService
    sql_validator: SQLValidationEngine
    sql_optimizer: SQLOptimizationEngine
    query_executor: QueryExecutionEngine
    history_service: QueryHistoryService
    pipeline: TextToSQLPipeline


def _build_services(settings: AppSettings) -> AppServices:
    connection_manager = create_connection_manager(settings)
    llm_service = LLMService(
        api_key=settings.llm_api_key,
        base_url=settings.resolved_base_url,
        model=settings.llm_model,
        provider=settings.llm_provider,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
    schema_service = SchemaExtractionService(
        connection_manager,
        sample_rows_per_table=settings.sample_rows_per_table,
    )
    history_service = QueryHistoryService(max_entries=50)

    conversation_manager = ConversationManager()
    nlu_engine = NaturalLanguageUnderstandingEngine(llm_service)
    interpretation_detector = InterpretationDetector(llm_service)
    clarification_engine = ClarificationEngine(
        llm_service,
        max_clarification_rounds=settings.max_clarification_rounds,
    )
    sql_generator = SQLGenerationEngine(
        llm_service,
        default_limit=settings.max_query_rows,
    )
    sql_validator = SQLValidationEngine(
        max_rows=settings.max_query_rows,
        allow_select_star=settings.allow_select_star,
        enforce_limit=True,
        approved_tables=settings.approved_tables_list or None,
        parameterize_literals=True,
    )
    sql_optimizer = SQLOptimizationEngine(
        llm_service,
        sql_validator=sql_validator,
    )
    query_executor = QueryExecutionEngine(
        connection_manager,
        max_rows=settings.max_query_rows,
        timeout_seconds=float(settings.query_timeout_seconds),
    )
    visualization_engine = VisualizationEngine()
    result_explainer = ResultExplanationEngine(llm_service)

    pipeline = TextToSQLPipeline(
        connection_manager=connection_manager,
        schema_service=schema_service,
        nlu_engine=nlu_engine,
        interpretation_detector=interpretation_detector,
        sql_optimizer=sql_optimizer,
        conversation_manager=conversation_manager,
        clarification_engine=clarification_engine,
        sql_generator=sql_generator,
        sql_validator=sql_validator,
        query_executor=query_executor,
        visualization_engine=visualization_engine,
        result_explainer=result_explainer,
        history_service=history_service,
        max_sql_repair_attempts=settings.max_sql_repair_attempts,
    )
    return AppServices(
        settings=settings,
        connection_manager=connection_manager,
        llm_service=llm_service,
        schema_service=schema_service,
        sql_validator=sql_validator,
        sql_optimizer=sql_optimizer,
        query_executor=query_executor,
        history_service=history_service,
        pipeline=pipeline,
    )


def ensure_initialized(settings: AppSettings) -> AppServices:
    """Initialize session services and UI state keys once per session."""
    if _CONTAINER_KEY not in st.session_state:
        st.session_state[_CONTAINER_KEY] = _build_services(settings)
    if _ACTIVE_RESPONSE_KEY not in st.session_state:
        st.session_state[_ACTIVE_RESPONSE_KEY] = None
    if _CONVERSATION_SESSION_KEY not in st.session_state:
        st.session_state[_CONVERSATION_SESSION_KEY] = ConversationSession()
    if _CONVERSATION_CONTEXT_KEY not in st.session_state:
        st.session_state[_CONVERSATION_CONTEXT_KEY] = None
    if _CLARIFICATION_TRANSCRIPT_KEY not in st.session_state:
        st.session_state[_CLARIFICATION_TRANSCRIPT_KEY] = []
    if _QUESTION_DRAFT_KEY not in st.session_state:
        st.session_state[_QUESTION_DRAFT_KEY] = ""
    if _BYPASS_CLARIFICATION_KEY not in st.session_state:
        st.session_state[_BYPASS_CLARIFICATION_KEY] = False
    if _PREVIEW_BEFORE_EXECUTE_KEY not in st.session_state:
        st.session_state[_PREVIEW_BEFORE_EXECUTE_KEY] = True
    if _ACTIVE_PAGE_KEY not in st.session_state:
        st.session_state[_ACTIVE_PAGE_KEY] = "AI Query Assistant"
    if _UPLOADED_DB_PATH_KEY not in st.session_state:
        st.session_state[_UPLOADED_DB_PATH_KEY] = None
    return st.session_state[_CONTAINER_KEY]


def get_active_response() -> PipelineResponse | None:
    """Return current PipelineResponse stored in session state."""
    return st.session_state.get(_ACTIVE_RESPONSE_KEY)


def set_active_response(response: PipelineResponse | None) -> None:
    """Persist active PipelineResponse and conversation state in Streamlit session storage."""
    st.session_state[_ACTIVE_RESPONSE_KEY] = response
    session = get_conversation_session()
    if response is None:
        st.session_state[_CONVERSATION_CONTEXT_KEY] = None
        st.session_state[_CLARIFICATION_TRANSCRIPT_KEY] = []
    else:
        session.active_context = response.context
        st.session_state[_CONVERSATION_CONTEXT_KEY] = response.context
        st.session_state[_CLARIFICATION_TRANSCRIPT_KEY] = list(
            response.context.clarification_history
        )


def get_conversation_session() -> ConversationSession:
    """Return structured ConversationSession from Streamlit session storage."""
    if _CONVERSATION_SESSION_KEY not in st.session_state:
        st.session_state[_CONVERSATION_SESSION_KEY] = ConversationSession()
    return st.session_state[_CONVERSATION_SESSION_KEY]


def reset_conversation(services: AppServices) -> None:
    """Reset the active session conversation state, clarifications, and draft."""
    current_session = get_conversation_session()
    st.session_state[_CONVERSATION_SESSION_KEY] = services.pipeline.reset_conversation(
        current_session
    )
    st.session_state[_ACTIVE_RESPONSE_KEY] = None
    st.session_state[_CONVERSATION_CONTEXT_KEY] = None
    st.session_state[_CLARIFICATION_TRANSCRIPT_KEY] = []
    st.session_state[_QUESTION_DRAFT_KEY] = ""


def get_conversation_context() -> ConversationContext | None:
    """Return active multi-turn conversation context from session storage."""
    return st.session_state.get(_CONVERSATION_CONTEXT_KEY)


def get_clarification_transcript() -> list[ClarificationAnswer]:
    """Return remembered clarification Q&A pairs for the active session."""
    return list(st.session_state.get(_CLARIFICATION_TRANSCRIPT_KEY, []))


def get_question_draft() -> str:
    """Return current question text draft."""
    return str(st.session_state.get(_QUESTION_DRAFT_KEY, ""))


def set_question_draft(text: str) -> None:
    """Update question text draft."""
    st.session_state[_QUESTION_DRAFT_KEY] = text


def is_clarification_bypassed() -> bool:
    """Return whether the user disabled the Clarification Engine."""
    return bool(st.session_state.get(_BYPASS_CLARIFICATION_KEY, False))


def set_clarification_bypassed(bypass: bool) -> None:
    """Toggle clarification engine bypass flag."""
    st.session_state[_BYPASS_CLARIFICATION_KEY] = bypass


def is_sql_preview_enabled() -> bool:
    """Return whether generated SQL should be previewed before execution."""
    return bool(st.session_state.get(_PREVIEW_BEFORE_EXECUTE_KEY, True))


def set_sql_preview_enabled(enabled: bool) -> None:
    """Toggle SQL preview-before-execution mode."""
    st.session_state[_PREVIEW_BEFORE_EXECUTE_KEY] = enabled


def get_active_page() -> str:
    """Return currently active SaaS navigation section."""
    page = str(st.session_state.get(_ACTIVE_PAGE_KEY, "AI Query Assistant"))
    return page if page in NAV_PAGES else "AI Query Assistant"


def set_active_page(page: str) -> None:
    """Switch active SaaS navigation section."""
    if page in NAV_PAGES:
        st.session_state[_ACTIVE_PAGE_KEY] = page


def save_uploaded_sqlite(file_name: str, file_bytes: bytes) -> str:
    """Persist an uploaded SQLite database file and return its SQLAlchemy URL."""
    safe_name = Path(file_name).name
    try:
        _TEMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        target = _TEMP_UPLOAD_DIR / safe_name
        target.write_bytes(file_bytes)
    except OSError:
        fallback_dir = Path(tempfile.gettempdir()) / "querymind_uploads"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        target = fallback_dir / safe_name
        target.write_bytes(file_bytes)
    st.session_state[_UPLOADED_DB_PATH_KEY] = str(target)
    resolved = target.resolve().as_posix()
    return f"sqlite:///{resolved}"


def switch_database_connection(services: AppServices, new_database_url: str) -> None:
    """Switch active database connection and invalidate stale schema/results."""
    services.connection_manager.switch_database(new_database_url)
    services.schema_service.invalidate_cache()
    reset_conversation(services)
    logger.info("Session switched database to %s", services.connection_manager.masked_url)

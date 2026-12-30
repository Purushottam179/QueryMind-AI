"""End-to-end Text-to-SQL Pipeline coordinating NLU, conversation context, clarification, SQL, and viz."""

from __future__ import annotations

import time

from backend.clarification_engine import ClarificationEngine
from backend.conversation_manager import ConversationManager
from backend.interpretation_detector import InterpretationDetector
from backend.models import (
    ChartType,
    ClarificationAnswer,
    ClarificationStatus,
    ConversationContext,
    ConversationSession,
    DatabaseSchema,
    PipelineResponse,
    PipelineStage,
    QueryExecutionResult,
    QueryInterpretation,
    ResultExplanation,
    SQLGenerationResult,
    ValidationResult,
    VisualizationSpec,
)
from backend.nlu_engine import NaturalLanguageUnderstandingEngine
from backend.query_execution_engine import QueryExecutionEngine
from backend.result_explanation_engine import ResultExplanationEngine
from backend.sql_generation_engine import SQLGenerationEngine
from backend.sql_optimization_engine import SQLOptimizationEngine
from backend.sql_validation_engine import SQLValidationEngine
from backend.visualization_engine import VisualizationEngine
from database.connection_manager import DatabaseConnectionManager
from services.query_history_service import QueryHistoryService
from services.schema_service import SchemaExtractionService
from utils.exceptions import TextToSQLError
from utils.logger import get_logger

logger = get_logger(__name__)

_CORRECTABLE_VALIDATION_CODES = {
    "SQL_SYNTAX_ERROR",
    "UNKNOWN_COLUMN",
    "UNKNOWN_TABLE",
    "UNKNOWN_TABLE_ALIAS",
}


class TextToSQLPipeline:
    """Facade orchestrating multi-turn conversational Text-to-SQL workflows."""

    def __init__(
        self,
        *,
        connection_manager: DatabaseConnectionManager,
        schema_service: SchemaExtractionService,
        clarification_engine: ClarificationEngine,
        sql_generator: SQLGenerationEngine,
        sql_validator: SQLValidationEngine,
        query_executor: QueryExecutionEngine,
        visualization_engine: VisualizationEngine,
        result_explainer: ResultExplanationEngine | None = None,
        nlu_engine: NaturalLanguageUnderstandingEngine | None = None,
        interpretation_detector: InterpretationDetector | None = None,
        sql_optimizer: SQLOptimizationEngine | None = None,
        conversation_manager: ConversationManager | None = None,
        history_service: QueryHistoryService | None = None,
        max_sql_repair_attempts: int = 2,
    ) -> None:
        self._connection_manager = connection_manager
        self._schema_service = schema_service
        self._nlu_engine = nlu_engine
        self._interpretation_detector = interpretation_detector
        self._sql_optimizer = sql_optimizer
        self._conversation_manager = conversation_manager or ConversationManager()
        self._clarification_engine = clarification_engine
        self._sql_generator = sql_generator
        self._sql_validator = sql_validator
        self._query_executor = query_executor
        self._visualization_engine = visualization_engine
        self._result_explainer = result_explainer
        self._history_service = history_service
        self._max_sql_repair_attempts = max_sql_repair_attempts

    def start_query(
        self,
        question: str,
        *,
        bypass_clarification: bool = False,
        preview_before_execute: bool = False,
        session: ConversationSession | None = None,
    ) -> PipelineResponse:
        """Start processing a new natural-language question within an optional session."""
        start_time = time.perf_counter()
        cleaned = (question or "").strip()

        if not cleaned:
            empty_ctx = ConversationContext(original_question="", enriched_question="")
            return PipelineResponse(
                stage=PipelineStage.FAILED,
                context=empty_ctx,
                error_message="Please enter a natural-language question.",
            )

        context = (
            self._conversation_manager.start_question(session, cleaned)
            if session is not None
            else ConversationContext(original_question=cleaned, enriched_question=cleaned)
        )
        session_summary = self._conversation_manager.build_session_context_summary(session)

        try:
            schema = self._schema_service.extract_schema()
            if self._nlu_engine is not None:
                context.nlu_analysis = self._nlu_engine.analyze(cleaned, schema)

            if self._interpretation_detector is not None:
                interp_result = self._interpretation_detector.detect(
                    cleaned,
                    schema,
                    nlu_analysis=context.nlu_analysis,
                    selected_interpretation=context.selected_interpretation,
                    clarification_history=context.clarification_history,
                )
                context.detected_interpretations = interp_result
                if interp_result.selection_required and interp_result.interpretations:
                    context.ambiguity_assessment = (
                        self._clarification_engine.score_ambiguity(
                            cleaned,
                            schema,
                            nlu_analysis=context.nlu_analysis,
                        )
                    )
                    logger.info(
                        "Multiple distinct interpretations (%d) detected; requesting user selection.",
                        len(interp_result.interpretations),
                    )
                    return PipelineResponse(
                        stage=PipelineStage.AWAITING_INTERPRETATION,
                        context=context,
                        clarification_status=ClarificationStatus.NEEDS_CLARIFICATION,
                        schema_summary_tables=schema.table_names(),
                        nlu_analysis=context.nlu_analysis,
                        interpretation_detection=interp_result,
                        ambiguity_assessment=context.ambiguity_assessment,
                        total_latency_ms=round(
                            (time.perf_counter() - start_time) * 1000, 2
                        ),
                    )

            if bypass_clarification:
                context.clarification_status = ClarificationStatus.READY_FOR_SQL
                context.ambiguity_assessment = self._clarification_engine.score_ambiguity(
                    cleaned,
                    schema,
                    nlu_analysis=context.nlu_analysis,
                )
                return self._execute_sql_stages(
                    context=context,
                    schema=schema,
                    session=session,
                    session_summary=session_summary,
                    preview_before_execute=preview_before_execute,
                    start_time=start_time,
                )

            return self._evaluate_and_continue(
                context=context,
                schema=schema,
                session=session,
                session_summary=session_summary,
                preview_before_execute=preview_before_execute,
                start_time=start_time,
            )
        except TextToSQLError as exc:
            logger.warning("Pipeline failed during start_query: %s", exc.message)
            response = PipelineResponse(
                stage=PipelineStage.FAILED,
                context=context,
                error_message=exc.message,
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )
            self._record_history(response)
            return response

    def submit_interpretation(
        self,
        context: ConversationContext,
        interpretation: QueryInterpretation | str,
        *,
        preview_before_execute: bool = False,
        session: ConversationSession | None = None,
    ) -> PipelineResponse:
        """Apply the user's selected query interpretation and continue toward SQL."""
        start_time = time.perf_counter()
        if isinstance(interpretation, str):
            cleaned = interpretation.strip()
            if not cleaned:
                return PipelineResponse(
                    stage=PipelineStage.FAILED,
                    context=context,
                    interpretation_detection=context.detected_interpretations,
                    error_message="Please select or specify an interpretation before continuing.",
                )
            interp_obj = QueryInterpretation(
                id="interp_custom",
                title=cleaned,
                description=cleaned,
            )
        else:
            interp_obj = interpretation

        updated_context = self._conversation_manager.record_interpretation_selection(
            session, context, interp_obj
        )
        session_summary = self._conversation_manager.build_session_context_summary(session)
        try:
            schema = self._schema_service.extract_schema()
            return self._evaluate_and_continue(
                context=updated_context,
                schema=schema,
                session=session,
                session_summary=session_summary,
                preview_before_execute=preview_before_execute,
                start_time=start_time,
            )
        except TextToSQLError as exc:
            logger.warning("Pipeline failed during submit_interpretation: %s", exc.message)
            response = PipelineResponse(
                stage=PipelineStage.FAILED,
                context=updated_context,
                interpretation_detection=updated_context.detected_interpretations,
                error_message=exc.message,
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )
            self._record_history(response)
            return response

    def submit_clarifications(
        self,
        context: ConversationContext,
        answers: list[ClarificationAnswer],
        *,
        preview_before_execute: bool = False,
        session: ConversationSession | None = None,
    ) -> PipelineResponse:
        """Store user clarification answers in conversation state and advance or finish."""
        start_time = time.perf_counter()
        updated_context = context.model_copy(deep=True)
        for ans in answers:
            updated_context = self._conversation_manager.record_clarification_answer(
                session,
                updated_context,
                question=None,
                answer_text=ans.answer,
                question_id=ans.question_id,
                question_text=ans.question_text,
                ambiguity_type=ans.ambiguity_type,
                available_options=ans.available_options,
            )

        session_summary = self._conversation_manager.build_session_context_summary(session)
        try:
            schema = self._schema_service.extract_schema()
            return self._evaluate_and_continue(
                context=updated_context,
                schema=schema,
                session=session,
                session_summary=session_summary,
                preview_before_execute=preview_before_execute,
                start_time=start_time,
            )
        except TextToSQLError as exc:
            logger.warning("Pipeline failed during submit_clarifications: %s", exc.message)
            response = PipelineResponse(
                stage=PipelineStage.FAILED,
                context=updated_context,
                error_message=exc.message,
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )
            self._record_history(response)
            return response

    def modify_clarification_answer(
        self,
        context: ConversationContext,
        question_id: str,
        new_answer: str,
        *,
        preview_before_execute: bool = False,
        session: ConversationSession | None = None,
    ) -> PipelineResponse:
        """Update a previous clarification answer and re-evaluate ambiguity or re-run SQL."""
        start_time = time.perf_counter()
        try:
            updated_context = self._conversation_manager.modify_clarification_answer(
                session, context, question_id, new_answer
            )
            schema = self._schema_service.extract_schema()
            session_summary = self._conversation_manager.build_session_context_summary(
                session
            )
            return self._evaluate_and_continue(
                context=updated_context,
                schema=schema,
                session=session,
                session_summary=session_summary,
                preview_before_execute=preview_before_execute,
                start_time=start_time,
            )
        except TextToSQLError as exc:
            response = PipelineResponse(
                stage=PipelineStage.FAILED,
                context=context,
                error_message=exc.message,
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )
            self._record_history(response)
            return response

    def submit_correction(
        self,
        context: ConversationContext,
        correction_text: str,
        *,
        preview_before_execute: bool = False,
        session: ConversationSession | None = None,
    ) -> PipelineResponse:
        """Apply a user correction or refinement and re-evaluate/regenerate SQL."""
        start_time = time.perf_counter()
        try:
            updated_context = self._conversation_manager.apply_correction(
                session, context, correction_text
            )
            schema = self._schema_service.extract_schema()
            session_summary = self._conversation_manager.build_session_context_summary(
                session
            )
            return self._evaluate_and_continue(
                context=updated_context,
                schema=schema,
                session=session,
                session_summary=session_summary,
                preview_before_execute=preview_before_execute,
                start_time=start_time,
            )
        except TextToSQLError as exc:
            response = PipelineResponse(
                stage=PipelineStage.FAILED,
                context=context,
                error_message=exc.message,
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )
            self._record_history(response)
            return response

    def reset_conversation(
        self, session: ConversationSession | None = None
    ) -> ConversationSession:
        """Reset conversation state cleanly."""
        return self._conversation_manager.reset_session(session)

    def execute_previewed_sql(
        self,
        preview_response: PipelineResponse,
        *,
        edited_sql: str | None = None,
        session: ConversationSession | None = None,
    ) -> PipelineResponse:
        """Validate (re-validate if edited) and execute a previewed SQL response."""
        start_time = time.perf_counter()
        active_context = preview_response.context
        target_sql = (
            edited_sql
            if edited_sql is not None
            else (
                preview_response.validation.validated_sql
                if preview_response.validation
                else (
                    preview_response.sql_generation.sql
                    if preview_response.sql_generation
                    else ""
                )
            )
        )
        try:
            schema = self._schema_service.extract_schema()
            validation = self._sql_validator.validate(
                target_sql,
                schema,
                dialect=self._connection_manager.sqlglot_dialect,
            )
            sql_gen = (
                preview_response.sql_generation.model_copy(
                    update={"sql": validation.validated_sql}
                )
                if preview_response.sql_generation
                else SQLGenerationResult(
                    sql=validation.validated_sql,
                    explanation="Validated SQL executed by user.",
                    referenced_tables=validation.referenced_tables,
                )
            )
            if not validation.is_valid:
                response = PipelineResponse(
                    stage=PipelineStage.FAILED,
                    context=active_context,
                    clarification_status=active_context.clarification_status,
                    schema_summary_tables=schema.table_names(),
                    nlu_analysis=preview_response.nlu_analysis,
                    ambiguity_assessment=(
                        preview_response.ambiguity_assessment
                        or active_context.ambiguity_assessment
                    ),
                    ambiguity_analysis=preview_response.ambiguity_analysis,
                    sql_generation=sql_gen,
                    validation=validation,
                    error_message="; ".join(validation.errors),
                    total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
                )
                self._record_history(response)
                return response

            execution = self._query_executor.execute_validated(validation)
            if not execution.success:
                response = PipelineResponse(
                    stage=PipelineStage.FAILED,
                    context=active_context,
                    clarification_status=active_context.clarification_status,
                    schema_summary_tables=schema.table_names(),
                    nlu_analysis=preview_response.nlu_analysis,
                    ambiguity_assessment=(
                        preview_response.ambiguity_assessment
                        or active_context.ambiguity_assessment
                    ),
                    ambiguity_analysis=preview_response.ambiguity_analysis,
                    sql_generation=sql_gen,
                    validation=validation,
                    execution=execution,
                    error_message=f"Query execution failed: {execution.error_message}",
                    total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
                )
                self._record_history(response)
                return response

            viz = self._visualization_engine.recommend_and_build(
                execution.dataframe,
                question=active_context.original_question,
            )
            explanation = self._explain_results(
                question=active_context.enriched_question or active_context.original_question,
                sql=validation.validated_sql,
                execution=execution,
            )
            self._conversation_manager.record_sql_completion(
                session, active_context, validation.validated_sql, execution.row_count
            )
            response = PipelineResponse(
                stage=PipelineStage.COMPLETED,
                context=active_context,
                clarification_status=active_context.clarification_status,
                schema_summary_tables=schema.table_names(),
                nlu_analysis=preview_response.nlu_analysis,
                interpretation_detection=active_context.detected_interpretations,
                ambiguity_assessment=(
                    preview_response.ambiguity_assessment
                    or active_context.ambiguity_assessment
                ),
                ambiguity_analysis=preview_response.ambiguity_analysis,
                sql_generation=sql_gen,
                validation=validation,
                sql_optimization=preview_response.sql_optimization,
                execution=execution,
                visualization=viz,
                result_explanation=explanation,
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )
            self._record_history(response)
            return response
        except TextToSQLError as exc:
            return PipelineResponse(
                stage=PipelineStage.FAILED,
                context=active_context,
                error_message=exc.message,
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )

    def optimize_sql(
        self,
        response: PipelineResponse,
        *,
        sql_override: str | None = None,
        use_llm: bool = True,
    ) -> PipelineResponse:
        """Analyze valid SQL for optimizations without executing the optimized SQL."""
        target_sql = (
            sql_override
            if sql_override is not None
            else (
                response.validation.validated_sql
                if response.validation and response.validation.validated_sql
                else (response.sql_generation.sql if response.sql_generation else "")
            )
        )
        schema = self._schema_service.extract_schema()
        optimizer = self._sql_optimizer or SQLOptimizationEngine(
            sql_validator=self._sql_validator
        )
        opt_result = optimizer.optimize(
            target_sql,
            schema,
            dialect=self._connection_manager.sqlglot_dialect,
            question=response.context.enriched_question or response.context.original_question,
            use_llm=use_llm,
        )
        return response.model_copy(update={"sql_optimization": opt_result})

    def execute_optimized_sql(
        self,
        response: PipelineResponse,
        *,
        edited_optimized_sql: str | None = None,
        session: ConversationSession | None = None,
    ) -> PipelineResponse:
        """Explicitly validate optimized SQL through SQLValidationEngine before executing."""
        start_time = time.perf_counter()
        active_context = response.context
        target_sql = (
            edited_optimized_sql
            if edited_optimized_sql is not None
            else (
                response.sql_optimization.optimized_sql
                if response.sql_optimization
                else ""
            )
        )
        try:
            schema = self._schema_service.extract_schema()
            validation = self._sql_validator.validate(
                target_sql,
                schema,
                dialect=self._connection_manager.sqlglot_dialect,
            )
            updated_opt = (
                response.sql_optimization.model_copy(
                    update={
                        "optimized_sql": (
                            validation.validated_sql
                            if validation.is_valid
                            else target_sql
                        ),
                        "optimized_validation": validation,
                        "is_optimized_valid": validation.is_valid,
                        "validation_errors": list(validation.errors),
                    }
                )
                if response.sql_optimization is not None
                else None
            )

            if not validation.is_valid:
                failed = PipelineResponse(
                    stage=PipelineStage.FAILED,
                    context=active_context,
                    clarification_status=active_context.clarification_status,
                    schema_summary_tables=schema.table_names(),
                    nlu_analysis=response.nlu_analysis,
                    interpretation_detection=active_context.detected_interpretations,
                    ambiguity_assessment=(
                        response.ambiguity_assessment
                        or active_context.ambiguity_assessment
                    ),
                    ambiguity_analysis=response.ambiguity_analysis,
                    sql_generation=response.sql_generation,
                    validation=validation,
                    sql_optimization=updated_opt,
                    error_message=(
                        "Optimized SQL blocked by security/validation engine: "
                        + "; ".join(validation.errors)
                    ),
                    total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
                )
                self._record_history(failed)
                return failed

            execution = self._query_executor.execute_validated(validation)
            if not execution.success:
                failed = PipelineResponse(
                    stage=PipelineStage.FAILED,
                    context=active_context,
                    clarification_status=active_context.clarification_status,
                    schema_summary_tables=schema.table_names(),
                    nlu_analysis=response.nlu_analysis,
                    interpretation_detection=active_context.detected_interpretations,
                    ambiguity_assessment=(
                        response.ambiguity_assessment
                        or active_context.ambiguity_assessment
                    ),
                    ambiguity_analysis=response.ambiguity_analysis,
                    sql_generation=response.sql_generation,
                    validation=validation,
                    sql_optimization=updated_opt,
                    execution=execution,
                    error_message=f"Optimized SQL execution failed: {execution.error_message}",
                    total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
                )
                self._record_history(failed)
                return failed

            viz = self._visualization_engine.recommend_and_build(
                execution.dataframe,
                question=active_context.original_question,
            )
            explanation = self._explain_results(
                question=active_context.enriched_question or active_context.original_question,
                sql=validation.validated_sql,
                execution=execution,
            )
            self._conversation_manager.record_sql_completion(
                session, active_context, validation.validated_sql, execution.row_count
            )
            opt_sql_gen = (
                response.sql_generation.model_copy(
                    update={"sql": validation.validated_sql}
                )
                if response.sql_generation is not None
                else SQLGenerationResult(
                    sql=validation.validated_sql,
                    explanation="Executed validated optimized SQL query.",
                    referenced_tables=validation.referenced_tables,
                )
            )
            completed = PipelineResponse(
                stage=PipelineStage.COMPLETED,
                context=active_context,
                clarification_status=active_context.clarification_status,
                schema_summary_tables=schema.table_names(),
                nlu_analysis=response.nlu_analysis,
                interpretation_detection=active_context.detected_interpretations,
                ambiguity_assessment=(
                    response.ambiguity_assessment
                    or active_context.ambiguity_assessment
                ),
                ambiguity_analysis=response.ambiguity_analysis,
                sql_generation=opt_sql_gen,
                validation=validation,
                sql_optimization=updated_opt,
                execution=execution,
                visualization=viz,
                result_explanation=explanation,
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )
            self._record_history(completed)
            return completed
        except TextToSQLError as exc:
            return PipelineResponse(
                stage=PipelineStage.FAILED,
                context=active_context,
                sql_optimization=response.sql_optimization,
                error_message=exc.message,
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )

    def skip_clarifications_and_run(
        self,
        context: ConversationContext,
        *,
        session: ConversationSession | None = None,
    ) -> PipelineResponse:
        """Bypass pending clarification questions using the engine's best guess."""
        start_time = time.perf_counter()
        updated_context = context.model_copy(deep=True)
        updated_context.clarification_status = ClarificationStatus.READY_FOR_SQL
        best_guess = (
            updated_context.last_ambiguity_analysis.best_guess_interpretation
            if updated_context.last_ambiguity_analysis
            else updated_context.enriched_question
        )
        session_summary = self._conversation_manager.build_session_context_summary(session)
        try:
            schema = self._schema_service.extract_schema()
            return self._execute_sql_stages(
                context=updated_context,
                schema=schema,
                session=session,
                session_summary=session_summary,
                best_guess=best_guess,
                analysis=updated_context.last_ambiguity_analysis,
                start_time=start_time,
            )
        except TextToSQLError as exc:
            response = PipelineResponse(
                stage=PipelineStage.FAILED,
                context=updated_context,
                error_message=exc.message,
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )
            self._record_history(response)
            return response

    def rerun_sql(
        self,
        sql: str,
        *,
        question: str = "",
        context: ConversationContext | None = None,
        session: ConversationSession | None = None,
    ) -> PipelineResponse:
        """Re-validate user-edited SQL via SQLGlot and execute against the database."""
        start_time = time.perf_counter()
        active_context = context or ConversationContext(
            original_question=question or "Custom SQL query",
            enriched_question=question or "Custom SQL query",
            clarification_status=ClarificationStatus.READY_FOR_SQL,
        )
        try:
            schema = self._schema_service.extract_schema()
            validation = self._sql_validator.validate(
                sql,
                schema,
                dialect=self._connection_manager.sqlglot_dialect,
            )
            if not validation.is_valid:
                response = PipelineResponse(
                    stage=PipelineStage.FAILED,
                    context=active_context,
                    schema_summary_tables=schema.table_names(),
                    ambiguity_assessment=active_context.ambiguity_assessment,
                    validation=validation,
                    error_message="; ".join(validation.errors),
                    total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
                )
                self._record_history(response)
                return response

            execution = self._query_executor.execute_validated(validation)
            if not execution.success:
                response = PipelineResponse(
                    stage=PipelineStage.FAILED,
                    context=active_context,
                    schema_summary_tables=schema.table_names(),
                    ambiguity_assessment=active_context.ambiguity_assessment,
                    validation=validation,
                    execution=execution,
                    error_message=execution.error_message,
                    total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
                )
                self._record_history(response)
                return response

            viz = self._visualization_engine.recommend_and_build(
                execution.dataframe,
                question=active_context.original_question,
            )
            explanation = self._explain_results(
                question=active_context.enriched_question or active_context.original_question,
                sql=validation.validated_sql,
                execution=execution,
            )
            self._conversation_manager.record_sql_completion(
                session, active_context, validation.validated_sql, execution.row_count
            )
            response = PipelineResponse(
                stage=PipelineStage.COMPLETED,
                context=active_context,
                clarification_status=active_context.clarification_status,
                schema_summary_tables=schema.table_names(),
                ambiguity_assessment=active_context.ambiguity_assessment,
                sql_generation=SQLGenerationResult(
                    sql=validation.validated_sql,
                    explanation="Executed user-edited SQL query after AST safety validation.",
                    referenced_tables=validation.referenced_tables,
                ),
                validation=validation,
                execution=execution,
                visualization=viz,
                result_explanation=explanation,
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )
            self._record_history(response)
            return response
        except TextToSQLError as exc:
            return PipelineResponse(
                stage=PipelineStage.FAILED,
                context=active_context,
                error_message=exc.message,
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )

    def revisualize(
        self,
        response: PipelineResponse,
        *,
        chart_type: ChartType,
        x_column: str | None = None,
        y_column: str | None = None,
        color_column: str | None = None,
    ) -> VisualizationSpec | None:
        """Rebuild Plotly figure with user-selected chart overrides."""
        if not response.execution or response.execution.dataframe is None:
            return None
        return self._visualization_engine.recommend_and_build(
            response.execution.dataframe,
            question=response.context.original_question,
            override_chart_type=chart_type,
            x_column=x_column,
            y_column=y_column,
            color_column=color_column,
        )

    def _evaluate_and_continue(
        self,
        *,
        context: ConversationContext,
        schema: DatabaseSchema,
        session: ConversationSession | None,
        session_summary: str,
        preview_before_execute: bool = False,
        start_time: float,
    ) -> PipelineResponse:
        analysis = self._clarification_engine.analyze(
            question=context.original_question,
            schema=schema,
            dialect=self._connection_manager.sqlglot_dialect,
            clarification_history=context.clarification_history,
            clarification_round=context.clarification_round,
            nlu_analysis=context.nlu_analysis,
            corrections=context.corrections,
            asked_questions=context.asked_questions,
            session_context_summary=session_summary,
            selected_interpretation=context.selected_interpretation,
        )
        context.last_ambiguity_analysis = analysis
        context.ambiguity_assessment = analysis.ambiguity_assessment
        context.clarification_status = analysis.status

        if (
            analysis.status == ClarificationStatus.NEEDS_CLARIFICATION
            and analysis.questions
        ):
            self._conversation_manager.record_clarification_question(
                session, context, analysis.questions[0]
            )
            return PipelineResponse(
                stage=PipelineStage.AWAITING_CLARIFICATION,
                context=context,
                clarification_status=ClarificationStatus.NEEDS_CLARIFICATION,
                schema_summary_tables=schema.table_names(),
                nlu_analysis=context.nlu_analysis,
                interpretation_detection=context.detected_interpretations,
                ambiguity_assessment=analysis.ambiguity_assessment,
                ambiguity_analysis=analysis,
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )

        logger.info("Clarifications sufficient; request marked READY_FOR_SQL.")
        resolved_best_guess = (
            f"{context.selected_interpretation.title}: {context.selected_interpretation.description}"
            if context.selected_interpretation is not None
            else analysis.best_guess_interpretation
        )
        return self._execute_sql_stages(
            context=context,
            schema=schema,
            session=session,
            session_summary=session_summary,
            best_guess=resolved_best_guess,
            analysis=analysis,
            preview_before_execute=preview_before_execute,
            start_time=start_time,
        )

    def _execute_sql_stages(
        self,
        *,
        context: ConversationContext,
        schema: DatabaseSchema,
        session: ConversationSession | None = None,
        session_summary: str = "",
        best_guess: str = "",
        analysis=None,
        preview_before_execute: bool = False,
        start_time: float,
    ) -> PipelineResponse:
        dialect = self._connection_manager.sqlglot_dialect
        sql_result = self._sql_generator.generate_sql(
            question=context.original_question,
            schema=schema,
            dialect=dialect,
            clarification_history=context.clarification_history,
            best_guess_interpretation=best_guess,
            nlu_analysis=context.nlu_analysis,
            corrections=context.corrections,
            combined_request=context.enriched_question,
            session_context_summary=session_summary,
            conversation_context=context,
        )

        assessment = context.ambiguity_assessment or (
            analysis.ambiguity_assessment if analysis is not None else None
        )
        if not sql_result.can_answer:
            response = PipelineResponse(
                stage=PipelineStage.FAILED,
                context=context,
                clarification_status=context.clarification_status,
                schema_summary_tables=schema.table_names(),
                nlu_analysis=context.nlu_analysis,
                ambiguity_assessment=assessment,
                ambiguity_analysis=analysis,
                sql_generation=sql_result,
                error_message=sql_result.schema_gap_message or sql_result.explanation,
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )
            self._record_history(response)
            return response

        validation, sql_result = self._validate_with_repair(
            sql_result=sql_result,
            context=context,
            schema=schema,
            dialect=dialect,
        )
        if not sql_result.can_answer:
            response = PipelineResponse(
                stage=PipelineStage.FAILED,
                context=context,
                clarification_status=context.clarification_status,
                schema_summary_tables=schema.table_names(),
                nlu_analysis=context.nlu_analysis,
                ambiguity_assessment=assessment,
                ambiguity_analysis=analysis,
                sql_generation=sql_result,
                error_message=sql_result.schema_gap_message or sql_result.explanation,
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )
            self._record_history(response)
            return response
        if not validation.is_valid:
            response = PipelineResponse(
                stage=PipelineStage.FAILED,
                context=context,
                schema_summary_tables=schema.table_names(),
                nlu_analysis=context.nlu_analysis,
                ambiguity_assessment=assessment,
                ambiguity_analysis=analysis,
                sql_generation=sql_result,
                validation=validation,
                error_message=f"SQL validation failed: {'; '.join(validation.errors)}",
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )
            self._record_history(response)
            return response

        optimization = (
            self._sql_optimizer.optimize(
                validation.validated_sql,
                schema,
                dialect=dialect,
                question=context.enriched_question or context.original_question,
            )
            if self._sql_optimizer is not None
            else None
        )

        if preview_before_execute:
            return PipelineResponse(
                stage=PipelineStage.AWAITING_SQL_APPROVAL,
                context=context,
                clarification_status=context.clarification_status,
                schema_summary_tables=schema.table_names(),
                nlu_analysis=context.nlu_analysis,
                interpretation_detection=context.detected_interpretations,
                ambiguity_assessment=assessment,
                ambiguity_analysis=analysis,
                sql_generation=sql_result,
                validation=validation,
                sql_optimization=optimization,
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )

        execution = self._query_executor.execute_validated(validation)
        if (
            not execution.success
            and sql_result.repair_attempts < self._max_sql_repair_attempts
        ):
            repaired_attempt = sql_result.repair_attempts + 1
            repaired = self._sql_generator.repair_sql(
                question=context.enriched_question or context.original_question,
                failed_sql=validation.validated_sql,
                error_feedback=execution.error_message or "Database execution error",
                schema=schema,
                dialect=dialect,
                clarification_history=context.clarification_history,
                attempt=repaired_attempt,
            )
            validation, sql_result = self._validate_with_repair(
                sql_result=repaired,
                context=context,
                schema=schema,
                dialect=dialect,
            )
            if validation.is_valid:
                execution = self._query_executor.execute_validated(validation)

        if not execution.success:
            response = PipelineResponse(
                stage=PipelineStage.FAILED,
                context=context,
                schema_summary_tables=schema.table_names(),
                nlu_analysis=context.nlu_analysis,
                ambiguity_assessment=assessment,
                ambiguity_analysis=analysis,
                sql_generation=sql_result,
                validation=validation,
                execution=execution,
                error_message=f"Query execution failed: {execution.error_message}",
                total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
            )
            self._record_history(response)
            return response

        viz = self._visualization_engine.recommend_and_build(
            execution.dataframe,
            question=context.original_question,
        )
        explanation = self._explain_results(
            question=context.enriched_question or context.original_question,
            sql=validation.validated_sql,
            execution=execution,
        )
        self._conversation_manager.record_sql_completion(
            session, context, validation.validated_sql, execution.row_count
        )
        response = PipelineResponse(
            stage=PipelineStage.COMPLETED,
            context=context,
            clarification_status=context.clarification_status,
            schema_summary_tables=schema.table_names(),
            nlu_analysis=context.nlu_analysis,
            interpretation_detection=context.detected_interpretations,
            ambiguity_assessment=assessment,
            ambiguity_analysis=analysis,
            sql_generation=sql_result,
            validation=validation,
            sql_optimization=optimization,
            execution=execution,
            visualization=viz,
            result_explanation=explanation,
            total_latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
        )
        self._record_history(response)
        return response

    def _validate_with_repair(
        self,
        *,
        sql_result: SQLGenerationResult,
        context: ConversationContext,
        schema: DatabaseSchema,
        dialect: str,
    ) -> tuple[ValidationResult, SQLGenerationResult]:
        validation = self._sql_validator.validate(
            sql_result.sql,
            schema,
            dialect=dialect,
        )
        current_sql_result = sql_result
        attempt = current_sql_result.repair_attempts

        while (
            not validation.is_valid
            and attempt < self._max_sql_repair_attempts
            and self._is_correctable_validation(validation)
        ):
            attempt += 1
            logger.info(
                "Attempting SQL repair (%d/%d) due to: %s",
                attempt,
                self._max_sql_repair_attempts,
                "; ".join(validation.errors),
            )
            current_sql_result = self._sql_generator.repair_sql(
                question=context.enriched_question or context.original_question,
                failed_sql=current_sql_result.sql,
                error_feedback="; ".join(validation.errors),
                schema=schema,
                dialect=dialect,
                clarification_history=context.clarification_history,
                attempt=attempt,
            )
            if not current_sql_result.can_answer:
                break
            validation = self._sql_validator.validate(
                current_sql_result.sql,
                schema,
                dialect=dialect,
            )

        return validation, current_sql_result

    def _is_correctable_validation(self, validation: ValidationResult) -> bool:
        """Allow repair only for syntax/schema errors, never for hard security violations."""
        error_codes = {
            issue.code
            for issue in validation.issues
            if issue.severity.value == "error"
        }
        return bool(error_codes) and error_codes.issubset(_CORRECTABLE_VALIDATION_CODES)

    def _explain_results(
        self,
        *,
        question: str,
        sql: str,
        execution: QueryExecutionResult,
    ) -> ResultExplanation | None:
        if self._result_explainer is None or not execution.success:
            return None
        return self._result_explainer.explain(
            question=question,
            sql=sql,
            execution=execution,
        )

    def _record_history(self, response: PipelineResponse) -> None:
        if self._history_service is not None:
            self._history_service.record_pipeline_response(response)

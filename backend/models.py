"""Core strongly typed domain models shared across backend, services, prompts, and frontend."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import json
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class LLMMessage(BaseModel):
    """Single message in an OpenAI-compatible chat conversation."""

    role: Literal["system", "user", "assistant"]
    content: str


class LLMResponse(BaseModel):
    """Normalized LLM response payload with token usage and latency metadata."""

    content: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: float = 0.0


class ColumnSchema(BaseModel):
    """Metadata describing a database column."""

    name: str
    data_type: str
    nullable: bool = True
    primary_key: bool = False
    default: str | None = None
    description: str = ""


class ForeignKeySchema(BaseModel):
    """Metadata describing a foreign key constraint between two tables."""

    constrained_columns: list[str]
    referred_table: str
    referred_columns: list[str]
    constraint_name: str | None = None


class TableRelationship(BaseModel):
    """Explicit relationship inferred between two tables from foreign-key metadata."""

    source_table: str
    source_columns: list[str]
    target_table: str
    target_columns: list[str]
    relationship_type: str = "many-to-one"
    join_condition: str


class TableSchema(BaseModel):
    """Metadata describing a database table, its columns, keys, relations, and sample rows."""

    name: str
    columns: list[ColumnSchema] = Field(default_factory=list)
    primary_keys: list[str] = Field(default_factory=list)
    foreign_keys: list[ForeignKeySchema] = Field(default_factory=list)
    row_count: int = 0
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)

    def column_names(self) -> list[str]:
        """Return ordered list of column names."""
        return [col.name for col in self.columns]

    def has_column(self, column_name: str) -> bool:
        """Case-insensitive check whether a column exists on this table."""
        target = column_name.lower()
        return any(col.name.lower() == target for col in self.columns)


class DatabaseSchema(BaseModel):
    """Complete extracted schema snapshot for a connected database."""

    dialect: str
    database_name: str
    tables: list[TableSchema] = Field(default_factory=list)
    relationships: list[TableRelationship] = Field(default_factory=list)

    def table_names(self) -> list[str]:
        """Return ordered list of table names."""
        return [table.name for table in self.tables]

    def get_table(self, table_name: str) -> TableSchema | None:
        """Return TableSchema matching table_name (case-insensitive), or None."""
        target = table_name.lower()
        for table in self.tables:
            if table.name.lower() == target:
                return table
        return None

    def get_column_names(self, table_name: str) -> set[str]:
        """Return lowercase column name set for a table, or empty set if missing."""
        table = self.get_table(table_name)
        if table is None:
            return set()
        return {col.name.lower() for col in table.columns}

    def get_relationships_for_table(self, table_name: str) -> list[TableRelationship]:
        """Return all relationships where table_name is either source or target."""
        target = table_name.lower()
        return [
            rel
            for rel in self.relationships
            if rel.source_table.lower() == target or rel.target_table.lower() == target
        ]

    def to_prompt_context(self, include_samples: bool = True) -> str:
        """Serialize schema into a concise, LLM-friendly structured reference."""
        lines: list[str] = [
            f"Database: {self.database_name} (SQL dialect: {self.dialect})",
            "",
        ]
        for table in self.tables:
            pk_label = f", PK: ({', '.join(table.primary_keys)})" if table.primary_keys else ""
            lines.append(f"TABLE {table.name} (approx. {table.row_count} rows{pk_label}):")
            for col in table.columns:
                flags: list[str] = []
                if col.primary_key:
                    flags.append("PK")
                if not col.nullable:
                    flags.append("NOT NULL")
                flag_str = f" [{' '.join(flags)}]" if flags else ""
                desc_str = f" — {col.description}" if col.description else ""
                lines.append(f"  - {col.name}: {col.data_type}{flag_str}{desc_str}")

            for fk in table.foreign_keys:
                src = ", ".join(fk.constrained_columns)
                dst = ", ".join(fk.referred_columns)
                lines.append(f"  * FK ({src}) -> {fk.referred_table}({dst})")

            if include_samples and table.sample_rows:
                lines.append("  * Sample rows:")
                for row in table.sample_rows[:3]:
                    lines.append(f"    {row}")
            lines.append("")

        if self.relationships:
            lines.append("RELATIONSHIPS:")
            for rel in self.relationships:
                lines.append(
                    f"  - {rel.source_table} -> {rel.target_table} ({rel.relationship_type}): "
                    f"{rel.join_condition}"
                )
            lines.append("")

        return "\n".join(lines).strip()


class AmbiguityType(str, Enum):
    """Canonical taxonomy of natural-language ambiguities detected before SQL generation."""

    MISSING_AGGREGATION = "missing_aggregation_criteria"
    UNCLEAR_DATE_RANGE = "unclear_date_range"
    AMBIGUOUS_RANKING = "ambiguous_ranking_criteria"
    UNCLEAR_NUMERICAL_CONDITION = "unclear_numerical_condition"
    MISSING_GROUPING = "missing_grouping_condition"
    AMBIGUOUS_REFERENCE = "ambiguous_reference"
    MISSING_COMPARISON = "missing_comparison_criteria"
    MISSING_SCHEMA_CONCEPT = "missing_schema_concept"
    OTHER = "other"


class ClarificationStatus(str, Enum):
    """Clarification readiness state determining whether SQL generation can proceed."""

    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    READY_FOR_SQL = "READY_FOR_SQL"


class AggregationRequirement(BaseModel):
    """Identified aggregation or metric rollup requirement."""

    function: str = "unspecified"
    target_column: str | None = None
    metric_concept: str = ""
    group_by_columns: list[str] = Field(default_factory=list)
    description: str = ""


class FilterCondition(BaseModel):
    """Identified explicit or implied filtering condition."""

    column: str | None = None
    concept: str = ""
    operator: str = "unspecified"
    value: str | None = None
    is_explicit: bool = True
    description: str = ""


class SortingRequirement(BaseModel):
    """Identified ordering or top-N ranking requirement."""

    sort_by: str | None = None
    direction: str = "unspecified"
    limit: int | None = None
    is_criteria_specified: bool = True
    description: str = ""


class TemporalConstraint(BaseModel):
    """Identified date or time constraint in the user's question."""

    expression: str
    target_column: str | None = None
    granularity: str = ""
    is_relative: bool = False
    requires_clarification: bool = False
    description: str = ""


class AmbiguousExpression(BaseModel):
    """Subjective, underspecified, or multi-meaning phrase detected during NLU."""

    expression: str
    ambiguity_reason: str
    possible_interpretations: list[str] = Field(default_factory=list)
    requires_clarification: bool = True


class NLUAnalysis(BaseModel):
    """Structured semantic analysis produced prior to clarification and SQL generation."""

    user_intent: str
    intent_summary: str = ""
    required_tables: list[str] = Field(default_factory=list)
    relevant_columns: list[str] = Field(default_factory=list)
    aggregations: list[AggregationRequirement] = Field(default_factory=list)
    filters: list[FilterCondition] = Field(default_factory=list)
    sorting: SortingRequirement | None = None
    date_time_constraints: list[TemporalConstraint] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    ambiguous_expressions: list[AmbiguousExpression] = Field(default_factory=list)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)

    def has_ambiguities_or_gaps(self) -> bool:
        """Return True when missing information or ambiguous expressions were found."""
        return bool(self.missing_information or self.ambiguous_expressions)

    def to_json_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of the NLU result."""
        return self.model_dump(mode="json")

    def to_json(self, indent: int | None = 2) -> str:
        """Serialize NLU result to formatted JSON string (compact when indent is None)."""
        if indent is None:
            return json.dumps(self.to_json_dict(), separators=(",", ":"))
        return json.dumps(self.to_json_dict(), indent=indent)


class ClarificationQuestion(BaseModel):
    """Single clarification question presented to resolve query ambiguity."""

    id: str
    question: str
    ambiguity_type: AmbiguityType = AmbiguityType.OTHER
    rationale: str = ""
    options: list[str] = Field(default_factory=list)
    allow_multiple: bool = False
    allow_custom_input: bool = True
    default_assumption: str = ""


class ClarificationAnswer(BaseModel):
    """User-provided answer to a clarification question."""

    question_id: str
    question_text: str
    answer: str
    ambiguity_type: AmbiguityType = AmbiguityType.OTHER
    available_options: list[str] = Field(default_factory=list)
    was_modified: bool = False


class AmbiguityLevel(str, Enum):
    """Categorical ambiguity bands mapped cleanly from a 0-100 score."""

    LOW = "Low ambiguity"
    MODERATE = "Moderate ambiguity"
    HIGH = "High ambiguity"
    VERY_HIGH = "Very high ambiguity"


def classify_ambiguity_score(score: int) -> AmbiguityLevel:
    """Classify a 0-100 ambiguity score into Low/Moderate/High/Very high bands."""
    clamped = max(0, min(100, int(round(score))))
    if clamped <= 25:
        return AmbiguityLevel.LOW
    if clamped <= 50:
        return AmbiguityLevel.MODERATE
    if clamped <= 75:
        return AmbiguityLevel.HIGH
    return AmbiguityLevel.VERY_HIGH


class AmbiguityDimensionBreakdown(BaseModel):
    """Score contribution from a single ambiguity risk dimension."""

    dimension: str
    label: str
    points: int = Field(default=0, ge=0, le=100)
    reason: str


class AmbiguityAssessment(BaseModel):
    """Quantitative 0-100 ambiguity assessment used to guide clarification decisions."""

    score: int = Field(default=0, ge=0, le=100)
    level: AmbiguityLevel = AmbiguityLevel.LOW
    explanation: str = ""
    factors: list[AmbiguityDimensionBreakdown] = Field(default_factory=list)
    resolved_dimensions: list[str] = Field(default_factory=list)
    recommended_action: Literal[
        "proceed_to_sql", "consider_clarification", "ask_clarification"
    ] = "proceed_to_sql"


class AmbiguityAnalysis(BaseModel):
    """Output of the Intelligent Clarification Engine evaluating a natural-language question."""

    status: ClarificationStatus = ClarificationStatus.READY_FOR_SQL
    is_ambiguous: bool
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    summary: str = ""
    ambiguity_types: list[AmbiguityType] = Field(default_factory=list)
    detected_ambiguities: list[str] = Field(default_factory=list)
    ambiguity_assessment: AmbiguityAssessment | None = None
    current_question: ClarificationQuestion | None = None
    questions: list[ClarificationQuestion] = Field(default_factory=list)
    resolved_clarifications: list[ClarificationAnswer] = Field(default_factory=list)
    clarification_round: int = 0
    best_guess_interpretation: str = ""
    unresolvable_reason: str | None = None


class SQLGenerationResult(BaseModel):
    """Output of the AI-powered SQL Generation Engine."""

    can_answer: bool = True
    sql: str = ""
    explanation: str = ""
    assumptions: list[str] = Field(default_factory=list)
    referenced_tables: list[str] = Field(default_factory=list)
    columns_involved: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    uncertainty_indicators: list[str] = Field(default_factory=list)
    missing_schema_elements: list[str] = Field(default_factory=list)
    schema_gap_message: str | None = None
    was_repaired: bool = False
    repair_attempts: int = 0

    @property
    def tables_involved(self) -> list[str]:
        """Alias returning tables referenced by the generated SQL."""
        return self.referenced_tables

    @property
    def uncertainty_level(self) -> str:
        """Return categorical uncertainty level ('low', 'medium', 'high')."""
        if not self.can_answer or self.confidence < 0.6:
            return "high"
        if self.uncertainty_indicators or self.confidence < 0.85:
            return "medium"
        return "low"


class ValidationSeverity(str, Enum):
    """Severity level for SQL validation findings."""

    ERROR = "error"
    WARNING = "warning"


class ValidationIssue(BaseModel):
    """Individual syntax, safety, or schema validation issue."""

    code: str
    message: str
    severity: ValidationSeverity


class ValidationResult(BaseModel):
    """Output of the SQLGlot-backed SQL Validation Engine."""

    is_valid: bool
    original_sql: str
    validated_sql: str
    parameterized_sql: str = ""
    bind_params: dict[str, Any] = Field(default_factory=dict)
    dialect: str
    statement_type: str = ""
    referenced_tables: list[str] = Field(default_factory=list)
    referenced_columns: list[str] = Field(default_factory=list)
    limit_applied: int | None = None
    issues: list[ValidationIssue] = Field(default_factory=list)

    @property
    def execution_sql(self) -> str:
        """Return parameterized SQL when available, otherwise validated SQL."""
        return self.parameterized_sql or self.validated_sql

    @property
    def errors(self) -> list[str]:
        """Return list of error messages."""
        return [
            issue.message
            for issue in self.issues
            if issue.severity == ValidationSeverity.ERROR
        ]

    @property
    def warnings(self) -> list[str]:
        """Return list of warning messages."""
        return [
            issue.message
            for issue in self.issues
            if issue.severity == ValidationSeverity.WARNING
        ]


class ExecutionStatus(str, Enum):
    """Outcome status of a validated SQL execution."""

    SUCCESS = "SUCCESS"
    EMPTY = "EMPTY"
    FAILED = "FAILED"


class QueryExecutionResult(BaseModel):
    """Output of the Query Execution Engine containing a Pandas DataFrame and metadata."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    success: bool
    status: ExecutionStatus = ExecutionStatus.SUCCESS
    is_empty: bool = False
    sql: str
    dataframe: Any = None
    row_count: int = 0
    column_names: list[str] = Field(default_factory=list)
    column_types: dict[str, str] = Field(default_factory=dict)
    execution_time_ms: float = 0.0
    truncated: bool = False
    dialect: str = "sqlite"
    executed_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    max_rows_limit: int = 1000
    timeout_seconds: float = 15.0
    bind_param_count: int = 0
    summary_message: str = ""
    error_type: str | None = None
    error_message: str | None = None

    def metadata_dict(self) -> dict[str, Any]:
        """Return JSON-serializable structured execution metadata excluding row payload."""
        return {
            "status": self.status.value,
            "success": self.success,
            "is_empty": self.is_empty,
            "row_count": self.row_count,
            "column_names": list(self.column_names),
            "column_types": dict(self.column_types),
            "execution_time_ms": self.execution_time_ms,
            "truncated": self.truncated,
            "dialect": self.dialect,
            "executed_at": self.executed_at,
            "max_rows_limit": self.max_rows_limit,
            "timeout_seconds": self.timeout_seconds,
            "bind_param_count": self.bind_param_count,
            "summary_message": self.summary_message,
            "error_type": self.error_type,
            "error_message": self.error_message,
        }


class ChartType(str, Enum):
    """Supported visualization types produced by the Visualization Engine."""

    AUTO = "auto"
    BAR = "bar"
    GROUPED_BAR = "grouped_bar"
    LINE = "line"
    AREA = "area"
    SCATTER = "scatter"
    PIE = "pie"
    HISTOGRAM = "histogram"
    KPI = "kpi"
    TABLE_ONLY = "table_only"


class VisualizationSpec(BaseModel):
    """Chart recommendation and rendered Plotly figure specification."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    chart_type: ChartType
    title: str
    x_column: str | None = None
    y_column: str | None = None
    color_column: str | None = None
    x_label: str | None = None
    y_label: str | None = None
    is_chart_suitable: bool = True
    figure: Any = None
    rationale: str = ""
    kpi_value: str | None = None
    kpi_label: str | None = None
    summary_insight: str | None = None


class ValueHighlight(BaseModel):
    """Grounded extreme value highlight extracted from query results."""

    label: str
    column: str
    value: str


class ResultExplanation(BaseModel):
    """AI-generated natural-language explanation grounded in actual DataFrame results."""

    summary: str
    key_observations: list[str] = Field(default_factory=list)
    highest_value: ValueHighlight | None = None
    lowest_value: ValueHighlight | None = None
    important_trends: list[str] = Field(default_factory=list)
    record_summary: str = ""
    grounded_stats: dict[str, Any] = Field(default_factory=dict)
    is_llm_generated: bool = True


class QueryInterpretation(BaseModel):
    """Single candidate semantic meaning detected for an underspecified question."""

    id: str
    title: str
    description: str = ""
    metric_formula: str = ""
    tables_involved: list[str] = Field(default_factory=list)
    result_impact: str = ""
    relevance_score: float = Field(default=0.85, ge=0.0, le=1.0)


class InterpretationDetectionResult(BaseModel):
    """Multiple valid interpretations identified prior to SQL generation."""

    has_multiple_interpretations: bool = False
    interpretations: list[QueryInterpretation] = Field(default_factory=list)
    selection_required: bool = False
    selected_interpretation: QueryInterpretation | None = None
    summary: str = ""


class PipelineStage(str, Enum):
    """High-level execution stage of a Text-to-SQL request."""

    IDLE = "idle"
    AWAITING_INTERPRETATION = "awaiting_interpretation"
    AWAITING_CLARIFICATION = "awaiting_clarification"
    AWAITING_SQL_APPROVAL = "awaiting_sql_approval"
    COMPLETED = "completed"
    FAILED = "failed"


class ConversationTurn(BaseModel):
    """Single chronological turn in the conversational Text-to-SQL session."""

    turn_id: int
    role: Literal["user", "assistant", "system"]
    turn_type: Literal[
        "question",
        "interpretation_selection",
        "clarification_question",
        "clarification_answer",
        "correction",
        "answer_edit",
        "sql_result",
    ]
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConversationContext(BaseModel):
    """Structured state tracking multi-turn clarification and corrections for a user request."""

    conversation_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    original_question: str
    nlu_analysis: NLUAnalysis | None = None
    detected_interpretations: InterpretationDetectionResult | None = None
    selected_interpretation: QueryInterpretation | None = None
    clarification_status: ClarificationStatus = ClarificationStatus.NEEDS_CLARIFICATION
    clarification_round: int = 0
    clarification_history: list[ClarificationAnswer] = Field(default_factory=list)
    corrections: list[str] = Field(default_factory=list)
    asked_questions: list[str] = Field(default_factory=list)
    turns: list[ConversationTurn] = Field(default_factory=list)
    ambiguity_assessment: AmbiguityAssessment | None = None
    last_ambiguity_analysis: AmbiguityAnalysis | None = None
    enriched_question: str = ""


class ConversationSession(BaseModel):
    """Top-level session-scoped conversation container persisted across Streamlit reruns."""

    session_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    active_context: ConversationContext | None = None
    past_questions: list[str] = Field(default_factory=list)
    completed_contexts: list[ConversationContext] = Field(default_factory=list)
    turn_log: list[ConversationTurn] = Field(default_factory=list)


class OptimizationCategory(str, Enum):
    """Supported SQL optimization review categories."""

    UNNECESSARY_JOIN = "unnecessary_join"
    REDUNDANT_CONDITION = "redundant_condition"
    INEFFICIENT_STRUCTURE = "inefficient_structure"
    EXPENSIVE_OPERATION = "expensive_operation"
    ALTERNATIVE_STRUCTURE = "alternative_structure"


class OptimizationSeverity(str, Enum):
    """Priority/impact level of a SQL optimization finding."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class OptimizationFinding(BaseModel):
    """Individual optimization finding with clear explanation and impact."""

    category: OptimizationCategory
    severity: OptimizationSeverity = OptimizationSeverity.MEDIUM
    title: str
    explanation: str
    expected_impact: str = ""
    source: Literal["ast", "ai", "combined"] = "ast"


class IndexRecommendation(BaseModel):
    """Advisory database index recommendation (never executed automatically)."""

    table_name: str
    columns: list[str] = Field(default_factory=list)
    index_name: str
    create_statement: str
    rationale: str


class SQLOptimizationResult(BaseModel):
    """Complete optimization review and SQLGlot-validated candidate SQL."""

    original_sql: str
    optimized_sql: str
    has_improvements: bool = False
    summary: str = ""
    findings: list[OptimizationFinding] = Field(default_factory=list)
    index_recommendations: list[IndexRecommendation] = Field(default_factory=list)
    alternative_structures: list[str] = Field(default_factory=list)
    optimized_validation: ValidationResult | None = None
    is_optimized_valid: bool = False
    validation_errors: list[str] = Field(default_factory=list)
    is_llm_assisted: bool = False
    executed_automatically: bool = False


class PipelineResponse(BaseModel):
    """Complete result returned from TextToSQLPipeline to the presentation layer."""

    stage: PipelineStage
    context: ConversationContext
    clarification_status: ClarificationStatus = ClarificationStatus.READY_FOR_SQL
    schema_summary_tables: list[str] = Field(default_factory=list)
    nlu_analysis: NLUAnalysis | None = None
    interpretation_detection: InterpretationDetectionResult | None = None
    ambiguity_assessment: AmbiguityAssessment | None = None
    ambiguity_analysis: AmbiguityAnalysis | None = None
    sql_generation: SQLGenerationResult | None = None
    validation: ValidationResult | None = None
    sql_optimization: SQLOptimizationResult | None = None
    execution: QueryExecutionResult | None = None
    visualization: VisualizationSpec | None = None
    result_explanation: ResultExplanation | None = None
    error_message: str | None = None
    total_latency_ms: float = 0.0

    @property
    def has_results(self) -> bool:
        """Return True when SQL executed successfully."""
        return bool(self.execution and self.execution.success)

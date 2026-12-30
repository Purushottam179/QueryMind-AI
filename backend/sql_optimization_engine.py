"""AI-assisted + SQLGlot AST SQL Optimization Engine with mandatory security validation."""

from __future__ import annotations

import re
from typing import Any

from sqlglot import exp, parse_one
from sqlglot.errors import ParseError

from backend.models import (
    DatabaseSchema,
    IndexRecommendation,
    OptimizationCategory,
    OptimizationFinding,
    OptimizationSeverity,
    SQLOptimizationResult,
    ValidationResult,
)
from backend.sql_validation_engine import SQLValidationEngine
from prompts.sql_optimization_prompts import build_sql_optimization_messages
from services.llm_service import LLMService
from utils.exceptions import LLMServiceError
from utils.helpers import strip_markdown_fences
from utils.logger import get_logger

logger = get_logger(__name__)

_CATEGORY_MAP = {item.value: item for item in OptimizationCategory}
_SEVERITY_MAP = {item.value: item for item in OptimizationSeverity}


def _clean_ident(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", name.strip().lower()).strip("_")


class SQLOptimizationEngine:
    """Analyzes validated SQL for efficiency/index improvements without auto-executing."""

    def __init__(
        self,
        llm_service: LLMService | None = None,
        *,
        sql_validator: SQLValidationEngine | None = None,
    ) -> None:
        self._llm_service = llm_service
        self._sql_validator = sql_validator or SQLValidationEngine()

    def optimize(
        self,
        sql: str,
        schema: DatabaseSchema,
        *,
        dialect: str = "sqlite",
        question: str = "",
        use_llm: bool = True,
    ) -> SQLOptimizationResult:
        """Analyze SQL via AST + optional LLM, validate candidate SQL, and never execute it."""
        cleaned_sql = strip_markdown_fences(sql or "").strip()
        if not cleaned_sql:
            return SQLOptimizationResult(
                original_sql="",
                optimized_sql="",
                has_improvements=False,
                summary="No SQL query provided for optimization.",
                is_optimized_valid=False,
                validation_errors=["SQL query is empty."],
                executed_automatically=False,
            )

        (
            ast_rewritten_sql,
            ast_findings,
            ast_indexes,
            ast_alternatives,
        ) = self._analyze_ast(cleaned_sql, schema, dialect=dialect)

        candidate_sql = ast_rewritten_sql
        all_findings = list(ast_findings)
        all_indexes = list(ast_indexes)
        all_alternatives = list(ast_alternatives)
        summary = ""
        is_llm_assisted = False
        llm_has_improvements: bool | None = None

        if (
            use_llm
            and self._llm_service is not None
            and self._llm_service.is_configured()
        ):
            try:
                messages = build_sql_optimization_messages(
                    sql=cleaned_sql,
                    schema=schema,
                    dialect=dialect,
                    question=question,
                    static_findings=ast_findings,
                )
                payload, _ = self._llm_service.complete_json(messages)
                (
                    llm_sql,
                    llm_findings,
                    llm_indexes,
                    llm_alts,
                    llm_summary,
                    llm_flag,
                ) = self._parse_llm_payload(payload, fallback_sql=ast_rewritten_sql)
                is_llm_assisted = True
                llm_has_improvements = llm_flag
                if llm_sql:
                    candidate_sql = llm_sql
                all_findings = self._merge_findings(all_findings, llm_findings)
                all_indexes = self._merge_indexes(all_indexes, llm_indexes)
                all_alternatives = self._merge_strings(all_alternatives, llm_alts)
                summary = llm_summary
            except LLMServiceError as exc:
                logger.warning(
                    "LLM SQL optimization skipped (%s); using AST analysis.",
                    exc.message,
                )

        # Always validate optimized SQL through the security & validation engine before allowing execution
        opt_validation: ValidationResult = self._sql_validator.validate(
            candidate_sql,
            schema,
            dialect=dialect,
        )

        # If LLM rewrite introduced an unsafe/invalid query, record exact error cleanly and block execution
        display_optimized_sql = (
            opt_validation.validated_sql
            if opt_validation.is_valid and opt_validation.validated_sql
            else candidate_sql
        )

        sql_changed = (
            self._normalize_sql_compare(display_optimized_sql)
            != self._normalize_sql_compare(cleaned_sql)
        )
        has_improvements = bool(
            sql_changed
            or all_findings
            or all_indexes
            or all_alternatives
            or llm_has_improvements
        )

        if not opt_validation.is_valid:
            final_summary = (
                "Candidate optimized SQL failed security/schema validation and cannot be executed: "
                + "; ".join(opt_validation.errors)
            )
        elif not summary:
            if has_improvements:
                final_summary = (
                    f"Identified {len(all_findings)} optimization finding(s) and "
                    f"{len(all_indexes)} index recommendation(s). Review before choosing whether to run."
                )
            else:
                final_summary = (
                    "Query structure is already clean and efficient for the active schema."
                )
        else:
            final_summary = summary

        return SQLOptimizationResult(
            original_sql=cleaned_sql,
            optimized_sql=display_optimized_sql,
            has_improvements=has_improvements,
            summary=final_summary,
            findings=all_findings,
            index_recommendations=all_indexes,
            alternative_structures=all_alternatives,
            optimized_validation=opt_validation,
            is_optimized_valid=opt_validation.is_valid,
            validation_errors=list(opt_validation.errors),
            is_llm_assisted=is_llm_assisted,
            executed_automatically=False,
        )

    def _analyze_ast(
        self,
        sql: str,
        schema: DatabaseSchema,
        *,
        dialect: str,
    ) -> tuple[
        str,
        list[OptimizationFinding],
        list[IndexRecommendation],
        list[str],
    ]:
        findings: list[OptimizationFinding] = []
        alternatives: list[str] = []
        indexes: list[IndexRecommendation] = []

        try:
            tree = parse_one(sql, read=dialect)
        except ParseError:
            return sql, findings, indexes, alternatives

        working = tree.copy()
        main_select = working if isinstance(working, exp.Select) else working.find(exp.Select)
        if main_select is None:
            return sql, findings, indexes, alternatives

        alias_to_table = self._extract_alias_map(main_select, schema)
        has_select_star = any(isinstance(e, exp.Star) for e in main_select.expressions)

        # 1. Identify unnecessary joins (where joined table columns are never referenced outside JOIN ON)
        findings.extend(
            self._prune_unnecessary_joins(
                main_select, alias_to_table, schema, has_select_star=has_select_star
            )
        )

        # 2. Identify redundant conditions & DISTINCT + GROUP BY
        findings.extend(self._clean_redundant_conditions(main_select))

        # 3. Check inefficient structures (SELECT *, non-sargable WHERE functions, IN subquery)
        struct_findings, struct_alts = self._detect_inefficient_structures(main_select)
        findings.extend(struct_findings)
        alternatives.extend(struct_alts)

        # 4. Identify potentially expensive operations (CROSS JOIN, LIKE '%...', COUNT(DISTINCT), OR)
        exp_findings, exp_alts = self._detect_expensive_operations(main_select)
        findings.extend(exp_findings)
        alternatives.extend(exp_alts)

        # 5. Suggest appropriate indexes for filtered, joined, grouped, and sorted columns
        indexes.extend(self._suggest_indexes(main_select, alias_to_table, schema))

        try:
            rewritten = working.sql(dialect=dialect)
        except Exception:
            rewritten = sql

        return rewritten or sql, findings, indexes, alternatives

    def _extract_alias_map(
        self, select: exp.Select, schema: DatabaseSchema
    ) -> dict[str, str]:
        alias_map: dict[str, str] = {}
        from_node = select.args.get("from_")
        if isinstance(from_node, exp.From) and isinstance(from_node.this, exp.Table):
            t_name = from_node.this.name
            matched = schema.get_table(t_name)
            canonical = matched.name if matched else t_name
            alias = from_node.this.alias_or_name
            alias_map[alias.lower()] = canonical
            alias_map[canonical.lower()] = canonical

        for join in select.args.get("joins") or []:
            if isinstance(join, exp.Join) and isinstance(join.this, exp.Table):
                t_name = join.this.name
                matched = schema.get_table(t_name)
                canonical = matched.name if matched else t_name
                alias = join.this.alias_or_name
                alias_map[alias.lower()] = canonical
                alias_map[canonical.lower()] = canonical
        return alias_map

    def _prune_unnecessary_joins(
        self,
        select: exp.Select,
        alias_to_table: dict[str, str],
        schema: DatabaseSchema,
        *,
        has_select_star: bool,
    ) -> list[OptimizationFinding]:
        joins: list[exp.Join] = list(select.args.get("joins") or [])
        if not joins or has_select_star:
            return []

        # Collect all column references anywhere in SELECT except inside Join ON/USING clauses
        referenced_qualifiers: set[str] = set()
        referenced_bare_cols: set[str] = set()
        for col in select.find_all(exp.Column):
            if col.find_ancestor(exp.Join) is not None and col.find_ancestor(exp.Select) is select:
                # Only skip ON/USING inside joins attached directly to this select
                parent_join = col.find_ancestor(exp.Join)
                if parent_join in joins:
                    continue
            if col.table:
                referenced_qualifiers.add(col.table.lower())
            else:
                referenced_bare_cols.add(col.name.lower())

        findings: list[OptimizationFinding] = []
        kept_joins: list[exp.Join] = []

        for join in joins:
            if not isinstance(join.this, exp.Table):
                kept_joins.append(join)
                continue

            table_alias = join.this.alias_or_name.lower()
            table_name = alias_to_table.get(table_alias, join.this.name)
            table_schema = schema.get_table(table_name)
            join_side = (join.side or "").upper()
            join_kind = (join.kind or "").upper()

            if join_kind == "CROSS":
                kept_joins.append(join)
                continue

            used_bare = bool(
                table_schema
                and any(table_schema.has_column(col) for col in referenced_bare_cols)
            )
            is_referenced = (table_alias in referenced_qualifiers) or (
                table_name.lower() in referenced_qualifiers
            ) or used_bare

            if not is_referenced:
                # Safe to prune LEFT JOIN unconditionally; prune INNER JOIN when target table is joined on PK
                on_expr = join.args.get("on")
                pk_safe = False
                if table_schema and on_expr is not None and table_schema.primary_keys:
                    pk_set = {k.lower() for k in table_schema.primary_keys}
                    on_cols = {
                        c.name.lower()
                        for c in on_expr.find_all(exp.Column)
                        if not c.table or c.table.lower() in {table_alias, table_name.lower()}
                    }
                    if pk_set.issubset(on_cols):
                        pk_safe = True

                can_remove = join_side == "LEFT" or pk_safe
                if can_remove:
                    findings.append(
                        OptimizationFinding(
                            category=OptimizationCategory.UNNECESSARY_JOIN,
                            severity=OptimizationSeverity.HIGH,
                            title=f"Unnecessary JOIN on '{table_name}'",
                            explanation=(
                                f"Table '{table_name}' (alias '{join.this.alias_or_name}') is joined "
                                "without any of its columns being selected, filtered, grouped, or sorted."
                            ),
                            expected_impact="Removing the unused join eliminates an unnecessary table/index lookup.",
                            source="ast",
                        )
                    )
                    continue
                else:
                    findings.append(
                        OptimizationFinding(
                            category=OptimizationCategory.UNNECESSARY_JOIN,
                            severity=OptimizationSeverity.MEDIUM,
                            title=f"Unused columns from joined table '{table_name}'",
                            explanation=(
                                f"No columns from '{table_name}' appear in SELECT/WHERE/GROUP BY/ORDER BY; "
                                "if referential filtering isn't intended, replace or remove the join."
                            ),
                            expected_impact="Could simplify query execution plan and reduce join memory.",
                            source="ast",
                        )
                    )

            kept_joins.append(join)

        if len(kept_joins) != len(joins):
            select.set("joins", kept_joins)

        return findings

    def _clean_redundant_conditions(self, select: exp.Select) -> list[OptimizationFinding]:
        findings: list[OptimizationFinding] = []
        where = select.args.get("where")
        if isinstance(where, exp.Where) and where.this is not None:
            conjuncts = self._flatten_and(where.this)
            unique_conjuncts: list[exp.Expression] = []
            seen_sql: set[str] = set()
            removed_tautology = False
            removed_duplicate = False
            simplified_single_in = False

            for cond in conjuncts:
                if self._is_tautology(cond):
                    removed_tautology = True
                    continue

                if isinstance(cond, exp.In):
                    exprs = cond.expressions
                    if exprs and len(exprs) == 1 and not cond.args.get("query"):
                        cond = exp.EQ(this=cond.this.copy(), expression=exprs[0].copy())
                        simplified_single_in = True

                norm = cond.sql().strip().lower()
                if norm in seen_sql:
                    removed_duplicate = True
                    continue
                seen_sql.add(norm)
                unique_conjuncts.append(cond)

            if removed_tautology:
                findings.append(
                    OptimizationFinding(
                        category=OptimizationCategory.REDUNDANT_CONDITION,
                        severity=OptimizationSeverity.LOW,
                        title="Removed always-true tautological predicate",
                        explanation="Conditions such as `1 = 1` or identical literal comparisons have no filtering effect.",
                        expected_impact="Simplifies the WHERE predicate tree for the query planner.",
                        source="ast",
                    )
                )
            if removed_duplicate:
                findings.append(
                    OptimizationFinding(
                        category=OptimizationCategory.REDUNDANT_CONDITION,
                        severity=OptimizationSeverity.MEDIUM,
                        title="Duplicate WHERE predicate eliminated",
                        explanation="The same filtering condition appeared multiple times in WHERE AND clauses.",
                        expected_impact="Prevents redundant condition evaluation and improves readability.",
                        source="ast",
                    )
                )
            if simplified_single_in:
                findings.append(
                    OptimizationFinding(
                        category=OptimizationCategory.REDUNDANT_CONDITION,
                        severity=OptimizationSeverity.LOW,
                        title="Single-value IN simplified to equality (=)",
                        explanation="A single-element `IN (...)` list is equivalent to a direct `=` comparison.",
                        expected_impact="Cleaner equality predicate for index seek matching.",
                        source="ast",
                    )
                )

            if removed_tautology or removed_duplicate or simplified_single_in:
                if not unique_conjuncts:
                    select.set("where", None)
                else:
                    combined = unique_conjuncts[0]
                    for nxt in unique_conjuncts[1:]:
                        combined = exp.And(this=combined, expression=nxt)
                    select.set("where", exp.Where(this=combined))

        # Check redundant DISTINCT paired with GROUP BY
        if select.args.get("distinct") is not None and select.args.get("group") is not None:
            select.set("distinct", None)
            findings.append(
                OptimizationFinding(
                    category=OptimizationCategory.REDUNDANT_CONDITION,
                    severity=OptimizationSeverity.MEDIUM,
                    title="Redundant DISTINCT combined with GROUP BY",
                    explanation="GROUP BY already guarantees distinctness per grouped key set, making SELECT DISTINCT redundant.",
                    expected_impact="Eliminates an extra deduplication/sort pass.",
                    source="ast",
                )
            )

        return findings

    def _detect_inefficient_structures(
        self, select: exp.Select
    ) -> tuple[list[OptimizationFinding], list[str]]:
        findings: list[OptimizationFinding] = []
        alternatives: list[str] = []

        if any(isinstance(e, exp.Star) for e in select.expressions):
            findings.append(
                OptimizationFinding(
                    category=OptimizationCategory.INEFFICIENT_STRUCTURE,
                    severity=OptimizationSeverity.LOW,
                    title="SELECT * retrieves all table columns",
                    explanation="Selecting explicit columns instead of `SELECT *` reduces memory transfer and prevents fetching unnecessary wide text fields.",
                    expected_impact="Lowers row serialization overhead and enables covering-index scans.",
                    source="ast",
                )
            )
            alternatives.append(
                "Project only required columns explicitly (e.g., `SELECT col1, col2 FROM ...`) instead of `SELECT *`."
            )

        where = select.args.get("where")
        if isinstance(where, exp.Where):
            # Non-sargable function applied to filtered column
            for func in where.find_all(exp.Func):
                cols_inside = list(func.find_all(exp.Column))
                if cols_inside:
                    col_name = cols_inside[0].sql()
                    findings.append(
                        OptimizationFinding(
                            category=OptimizationCategory.INEFFICIENT_STRUCTURE,
                            severity=OptimizationSeverity.HIGH,
                            title=f"Non-sargable expression around '{col_name}' in WHERE",
                            explanation=(
                                f"Applying function `{func.sql()}` directly to column `{col_name}` inside WHERE "
                                "can block B-tree index lookups and trigger a full table scan."
                            ),
                            expected_impact="Rewriting as an explicit range comparison (>= start AND < end) allows index range scans.",
                            source="ast",
                        )
                    )
                    alternatives.append(
                        f"Replace `{func.sql()}` filter on `{col_name}` with a direct sargable boundary (`{col_name} >= ... AND {col_name} < ...`)."
                    )
                    break

            # Subquery inside IN (SELECT ...)
            for in_expr in where.find_all(exp.In):
                if in_expr.args.get("query") is not None:
                    findings.append(
                        OptimizationFinding(
                            category=OptimizationCategory.INEFFICIENT_STRUCTURE,
                            severity=OptimizationSeverity.MEDIUM,
                            title="Subquery inside IN (SELECT ...)",
                            explanation="Correlated or large `IN (SELECT ...)` subqueries can materialize large intermediate lists.",
                            expected_impact="Using `EXISTS` or an explicit `INNER JOIN` / CTE often produces a cleaner semi-join plan.",
                            source="ast",
                        )
                    )
                    alternatives.append(
                        "Rewrite `WHERE col IN (SELECT ...)` using `WHERE EXISTS (SELECT 1 FROM ...)` or a pre-filtered CTE + `JOIN`."
                    )
                    break

        return findings, alternatives

    def _detect_expensive_operations(
        self, select: exp.Select
    ) -> tuple[list[OptimizationFinding], list[str]]:
        findings: list[OptimizationFinding] = []
        alternatives: list[str] = []

        for join in select.args.get("joins") or []:
            if isinstance(join, exp.Join) and (join.kind or "").upper() == "CROSS":
                findings.append(
                    OptimizationFinding(
                        category=OptimizationCategory.EXPENSIVE_OPERATION,
                        severity=OptimizationSeverity.HIGH,
                        title="Unbounded CROSS JOIN (Cartesian product)",
                        explanation="CROSS JOIN combines every row across tables (`M × N`), growing quadratically.",
                        expected_impact="Add an explicit `INNER JOIN ... ON` key condition if a relationship exists.",
                        source="ast",
                    )
                )

        where = select.args.get("where")
        if isinstance(where, exp.Where):
            for like_expr in where.find_all(exp.Like, exp.ILike):
                pat = like_expr.expression
                if isinstance(pat, exp.Literal) and pat.is_string and str(pat.this).startswith("%"):
                    findings.append(
                        OptimizationFinding(
                            category=OptimizationCategory.EXPENSIVE_OPERATION,
                            severity=OptimizationSeverity.MEDIUM,
                            title="Leading-wildcard LIKE scan",
                            explanation=f"`{like_expr.sql()}` starts with `%`, forcing a full scan rather than an index prefix lookup.",
                            expected_impact="Use exact prefix matching (`'val%'`) or indexed equality when exact domain values are known.",
                            source="ast",
                        )
                    )
                    break

            if where.find(exp.Or) is not None:
                findings.append(
                    OptimizationFinding(
                        category=OptimizationCategory.EXPENSIVE_OPERATION,
                        severity=OptimizationSeverity.LOW,
                        title="Disjunction (OR) inside WHERE",
                        explanation="`OR` across distinct predicates can inhibit single-index seeks unless converted to `IN` or `UNION ALL`.",
                        expected_impact="Consider `IN (...)` when matching multiple constants on the same column.",
                        source="ast",
                    )
                )

        for count_expr in select.find_all(exp.Count):
            if isinstance(count_expr.this, exp.Distinct):
                findings.append(
                    OptimizationFinding(
                        category=OptimizationCategory.EXPENSIVE_OPERATION,
                        severity=OptimizationSeverity.LOW,
                        title="COUNT(DISTINCT ...) deduplication cost",
                        explanation="`COUNT(DISTINCT ...)` requires sorting or hashing distinct values across matching rows.",
                        expected_impact="Ensure supporting index or pre-filter rows in WHERE before distinct counting.",
                        source="ast",
                    )
                )
                break

        joins = select.args.get("joins") or []
        if len(joins) >= 2 and select.args.get("group") is not None:
            alternatives.append(
                "For multi-table aggregations, consider pre-aggregating line/order rows in a CTE (`WITH ...`) before joining dimension attributes."
            )

        return findings, alternatives

    def _suggest_indexes(
        self,
        select: exp.Select,
        alias_to_table: dict[str, str],
        schema: DatabaseSchema,
    ) -> list[IndexRecommendation]:
        table_where_cols: dict[str, list[str]] = {}
        table_join_cols: dict[str, list[str]] = {}
        table_sort_group_cols: dict[str, list[str]] = {}

        def _resolve(col: exp.Column) -> tuple[str, str] | None:
            col_name = col.name
            if not col_name:
                return None
            if col.table:
                tbl = alias_to_table.get(col.table.lower())
                if tbl:
                    ts = schema.get_table(tbl)
                    if ts and ts.has_column(col_name):
                        canonical_col = next(
                            c.name for c in ts.columns if c.name.lower() == col_name.lower()
                        )
                        return tbl, canonical_col
                return None
            # Unqualified column -> find matching table among active tables in query
            active_tables = list(dict.fromkeys(alias_to_table.values()))
            for tbl in active_tables:
                ts = schema.get_table(tbl)
                if ts and ts.has_column(col_name):
                    canonical_col = next(
                        c.name for c in ts.columns if c.name.lower() == col_name.lower()
                    )
                    return tbl, canonical_col
            return None

        where = select.args.get("where")
        if isinstance(where, exp.Where):
            for col in where.find_all(exp.Column):
                resolved = _resolve(col)
                if resolved:
                    tbl, col_n = resolved
                    bucket = table_where_cols.setdefault(tbl, [])
                    if col_n not in bucket:
                        bucket.append(col_n)

        for join in select.args.get("joins") or []:
            if isinstance(join, exp.Join) and join.args.get("on") is not None:
                for col in join.args["on"].find_all(exp.Column):
                    resolved = _resolve(col)
                    if resolved:
                        tbl, col_n = resolved
                        bucket = table_join_cols.setdefault(tbl, [])
                        if col_n not in bucket:
                            bucket.append(col_n)

        for clause_name in ("group", "order"):
            clause = select.args.get(clause_name)
            if clause is not None:
                for col in clause.find_all(exp.Column):
                    resolved = _resolve(col)
                    if resolved:
                        tbl, col_n = resolved
                        bucket = table_sort_group_cols.setdefault(tbl, [])
                        if col_n not in bucket:
                            bucket.append(col_n)

        recommendations: list[IndexRecommendation] = []
        seen_keys: set[tuple[str, tuple[str, ...]]] = set()

        for table in schema.tables:
            t_name = table.name
            single_pk = table.primary_keys[0].lower() if len(table.primary_keys) == 1 else None

            # Recommend composite index when both WHERE filters and join/order columns exist, or single non-PK indexes
            where_cols = [c for c in table_where_cols.get(t_name, []) if c.lower() != single_pk]
            join_cols = [c for c in table_join_cols.get(t_name, []) if c.lower() != single_pk]
            sg_cols = [c for c in table_sort_group_cols.get(t_name, []) if c.lower() != single_pk]

            if len(where_cols) >= 2:
                cols = where_cols[:3]
                key = (t_name.lower(), tuple(c.lower() for c in cols))
                if key not in seen_keys:
                    seen_keys.add(key)
                    idx_name = f"idx_{_clean_ident(t_name)}_{'_'.join(_clean_ident(c) for c in cols)}"
                    recommendations.append(
                        IndexRecommendation(
                            table_name=t_name,
                            columns=cols,
                            index_name=idx_name,
                            create_statement=f"CREATE INDEX IF NOT EXISTS {idx_name} ON {t_name} ({', '.join(cols)});",
                            rationale=f"Composite index accelerates multi-column WHERE filtering on {', '.join(cols)}.",
                        )
                    )
            else:
                for col_n in where_cols:
                    key = (t_name.lower(), (col_n.lower(),))
                    if key not in seen_keys:
                        seen_keys.add(key)
                        idx_name = f"idx_{_clean_ident(t_name)}_{_clean_ident(col_n)}"
                        recommendations.append(
                            IndexRecommendation(
                                table_name=t_name,
                                columns=[col_n],
                                index_name=idx_name,
                                create_statement=f"CREATE INDEX IF NOT EXISTS {idx_name} ON {t_name} ({col_n});",
                                rationale=f"Speeds up WHERE predicate filtering on `{t_name}.{col_n}`.",
                            )
                        )

            for col_n in join_cols:
                key = (t_name.lower(), (col_n.lower(),))
                if key not in seen_keys:
                    seen_keys.add(key)
                    idx_name = f"idx_{_clean_ident(t_name)}_{_clean_ident(col_n)}"
                    recommendations.append(
                        IndexRecommendation(
                            table_name=t_name,
                            columns=[col_n],
                            index_name=idx_name,
                            create_statement=f"CREATE INDEX IF NOT EXISTS {idx_name} ON {t_name} ({col_n});",
                            rationale=f"Foreign/join key index avoids nested-loop table scans during JOIN on `{t_name}.{col_n}`.",
                        )
                    )

            for col_n in sg_cols[:1]:
                key = (t_name.lower(), (col_n.lower(),))
                if key not in seen_keys and not where_cols and not join_cols:
                    seen_keys.add(key)
                    idx_name = f"idx_{_clean_ident(t_name)}_{_clean_ident(col_n)}"
                    recommendations.append(
                        IndexRecommendation(
                            table_name=t_name,
                            columns=[col_n],
                            index_name=idx_name,
                            create_statement=f"CREATE INDEX IF NOT EXISTS {idx_name} ON {t_name} ({col_n});",
                            rationale=f"Supports ordered GROUP BY / ORDER BY on `{t_name}.{col_n}` with fewer temporary sorts.",
                        )
                    )

        return recommendations[:6]

    def _flatten_and(self, node: exp.Expression) -> list[exp.Expression]:
        if isinstance(node, exp.And):
            return self._flatten_and(node.left) + self._flatten_and(node.right)
        return [node]

    def _is_tautology(self, node: exp.Expression) -> bool:
        if isinstance(node, exp.Boolean) and node.this is True:
            return True
        if isinstance(node, exp.EQ):
            left = node.left.sql().strip().lower()
            right = node.right.sql().strip().lower()
            if left == right:
                return True
        return False

    def _parse_llm_payload(
        self, payload: dict[str, Any], *, fallback_sql: str
    ) -> tuple[
        str,
        list[OptimizationFinding],
        list[IndexRecommendation],
        list[str],
        str,
        bool | None,
    ]:
        raw_flag = payload.get("has_improvements")
        flag: bool | None = raw_flag if isinstance(raw_flag, bool) else None
        raw_sql = str(payload.get("optimized_sql") or "").strip()
        opt_sql = strip_markdown_fences(raw_sql) if raw_sql else fallback_sql
        summary = str(payload.get("summary") or "").strip()

        findings: list[OptimizationFinding] = []
        raw_findings = payload.get("findings") or []
        if isinstance(raw_findings, list):
            for item in raw_findings:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title") or "").strip()
                explanation = str(item.get("explanation") or "").strip()
                if not title or not explanation:
                    continue
                raw_cat = str(item.get("category") or "").strip().lower()
                cat = _CATEGORY_MAP.get(raw_cat, OptimizationCategory.INEFFICIENT_STRUCTURE)
                raw_sev = str(item.get("severity") or "").strip().lower()
                sev = _SEVERITY_MAP.get(raw_sev, OptimizationSeverity.MEDIUM)
                findings.append(
                    OptimizationFinding(
                        category=cat,
                        severity=sev,
                        title=title,
                        explanation=explanation,
                        expected_impact=str(item.get("expected_impact") or "").strip(),
                        source="ai",
                    )
                )

        indexes: list[IndexRecommendation] = []
        raw_indexes = payload.get("index_recommendations") or []
        if isinstance(raw_indexes, list):
            for item in raw_indexes:
                if not isinstance(item, dict):
                    continue
                tbl = str(item.get("table_name") or "").strip()
                cols = [str(c).strip() for c in (item.get("columns") or []) if str(c).strip()]
                stmt = str(item.get("create_statement") or "").strip()
                if not tbl or not cols or not stmt:
                    continue
                idx_name = str(
                    item.get("index_name")
                    or f"idx_{_clean_ident(tbl)}_{'_'.join(_clean_ident(c) for c in cols)}"
                ).strip()
                indexes.append(
                    IndexRecommendation(
                        table_name=tbl,
                        columns=cols,
                        index_name=idx_name,
                        create_statement=stmt,
                        rationale=str(item.get("rationale") or "").strip(),
                    )
                )

        alternatives = [
            str(s).strip()
            for s in (payload.get("alternative_structures") or [])
            if str(s).strip()
        ]
        return opt_sql, findings, indexes, alternatives, summary, flag

    def _merge_findings(
        self,
        ast_items: list[OptimizationFinding],
        llm_items: list[OptimizationFinding],
    ) -> list[OptimizationFinding]:
        merged = list(ast_items)
        seen_titles = {f.title.lower() for f in ast_items}
        for item in llm_items:
            if item.title.lower() not in seen_titles:
                seen_titles.add(item.title.lower())
                merged.append(item)
        return merged

    def _merge_indexes(
        self,
        ast_items: list[IndexRecommendation],
        llm_items: list[IndexRecommendation],
    ) -> list[IndexRecommendation]:
        merged = list(ast_items)
        seen = {(i.table_name.lower(), tuple(c.lower() for c in i.columns)) for i in ast_items}
        for item in llm_items:
            key = (item.table_name.lower(), tuple(c.lower() for c in item.columns))
            if key not in seen:
                seen.add(key)
                merged.append(item)
        return merged[:6]

    def _merge_strings(self, a: list[str], b: list[str]) -> list[str]:
        result: list[str] = []
        seen: set[str] = set()
        for item in a + b:
            k = item.lower()
            if k not in seen:
                seen.add(k)
                result.append(item)
        return result

    def _normalize_sql_compare(self, sql: str) -> str:
        return " ".join(sql.strip().rstrip(";").split()).lower()

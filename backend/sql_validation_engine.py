"""SQLGlot-powered AST parsing, security hardening, parameterization, and schema validation."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from sqlglot import exp, parse
from sqlglot.errors import ParseError

from backend.models import (
    DatabaseSchema,
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from utils.helpers import strip_markdown_fences

_ALLOWED_ROOT_TYPES = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
    exp.Subquery,
)

_FORBIDDEN_NODE_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Create",
    "Alter",
    "TruncateTable",
    "Truncate",
    "Command",
    "Commit",
    "Rollback",
    "Transaction",
    "Merge",
    "LoadData",
    "Pragma",
    "Set",
    "Use",
    "Attach",
    "Detach",
    "Grant",
    "Revoke",
    "Copy",
    "Explain",
    "Analyze",
    "Vacuum",
    "Replace",
)

_FORBIDDEN_NODE_TYPES = tuple(
    getattr(exp, name) for name in _FORBIDDEN_NODE_NAMES if hasattr(exp, name)
)

_SYSTEM_TABLE_NAMES = {
    "sqlite_master",
    "sqlite_schema",
    "sqlite_temp_master",
    "sqlite_temp_schema",
    "sqlite_stat1",
    "sqlite_stat4",
    "sqlite_sequence",
    "information_schema",
    "pg_catalog",
    "pg_tables",
    "pg_class",
    "pg_user",
    "pg_shadow",
    "sys",
    "mysql",
}

_SYSTEM_TABLE_PREFIXES = ("sqlite_", "pragma_", "pg_")

_DANGEROUS_FUNCTIONS = {
    "LOAD_EXTENSION",
    "FTS3_TOKENIZER",
    "WRITEFILE",
    "READFILE",
    "EDIT",
    "RANDOMBLOB",
    "ZEROBLOB",
    "SLEEP",
    "BENCHMARK",
    "PG_SLEEP",
    "WAITFOR",
    "XP_CMDSHELL",
    "DBMS_LOCK",
    "EVAL",
}

_SPECIAL_SQL_KEYWORDS = {
    "current_date",
    "current_time",
    "current_timestamp",
    "localtime",
    "localtimestamp",
}

_COMPARISON_PARENT_TYPES = (
    exp.EQ,
    exp.NEQ,
    exp.GT,
    exp.GTE,
    exp.LT,
    exp.LTE,
    exp.Like,
    exp.ILike,
    exp.In,
    exp.Between,
)


class SQLValidationEngine:
    """Validates and parameterizes SQL using SQLGlot AST inspection and security policies."""

    def __init__(
        self,
        *,
        max_rows: int = 1000,
        allow_select_star: bool = True,
        enforce_limit: bool = True,
        approved_tables: Iterable[str] | None = None,
        parameterize_literals: bool = True,
    ) -> None:
        self._max_rows = max_rows
        self._allow_select_star = allow_select_star
        self._enforce_limit = enforce_limit
        self._approved_tables: set[str] | None = (
            {t.strip().lower() for t in approved_tables if t.strip()}
            if approved_tables is not None
            else None
        )
        if self._approved_tables is not None and not self._approved_tables:
            self._approved_tables = None
        self._parameterize_literals = parameterize_literals

    @property
    def max_rows(self) -> int:
        """Return configured maximum result row limit."""
        return self._max_rows

    @property
    def approved_tables(self) -> set[str] | None:
        """Return configured approved table allowlist (lowercase), or None if unrestricted."""
        return set(self._approved_tables) if self._approved_tables is not None else None

    def update_policy(
        self,
        *,
        max_rows: int | None = None,
        approved_tables: Iterable[str] | None = None,
    ) -> None:
        """Update validation row cap or approved table allowlist at runtime."""
        if max_rows is not None and max_rows >= 1:
            self._max_rows = max_rows
        if approved_tables is not None:
            cleaned = {t.strip().lower() for t in approved_tables if t.strip()}
            self._approved_tables = cleaned if cleaned else None

    def validate(
        self,
        sql: str,
        schema: DatabaseSchema,
        *,
        dialect: str | None = None,
        approved_tables: Iterable[str] | None = None,
    ) -> ValidationResult:
        """Parse and validate SQL for read-only safety, injection resistance, schema grounding, and limits."""
        target_dialect = (dialect or schema.dialect or "sqlite").lower()
        cleaned_sql = strip_markdown_fences(sql or "").strip()
        issues: list[ValidationIssue] = []

        effective_approved = self._resolve_approved_tables(approved_tables)

        if not cleaned_sql:
            issues.append(
                ValidationIssue(
                    code="EMPTY_SQL",
                    message="SQL query is empty and cannot be executed.",
                    severity=ValidationSeverity.ERROR,
                )
            )
            return ValidationResult(
                is_valid=False,
                original_sql=sql or "",
                validated_sql="",
                dialect=target_dialect,
                issues=issues,
            )

        try:
            parsed_statements = [
                stmt
                for stmt in parse(cleaned_sql, read=target_dialect)
                if stmt is not None
            ]
        except ParseError as exc:
            issues.append(
                ValidationIssue(
                    code="SQL_SYNTAX_ERROR",
                    message=f"SQL syntax error ({target_dialect}): {exc}",
                    severity=ValidationSeverity.ERROR,
                )
            )
            return ValidationResult(
                is_valid=False,
                original_sql=sql,
                validated_sql=cleaned_sql,
                dialect=target_dialect,
                issues=issues,
            )

        if not parsed_statements:
            issues.append(
                ValidationIssue(
                    code="EMPTY_SQL",
                    message="No executable SQL statement found.",
                    severity=ValidationSeverity.ERROR,
                )
            )
            return ValidationResult(
                is_valid=False,
                original_sql=sql,
                validated_sql="",
                dialect=target_dialect,
                issues=issues,
            )

        if len(parsed_statements) > 1:
            issues.append(
                ValidationIssue(
                    code="MULTIPLE_STATEMENTS_FORBIDDEN",
                    message="Multiple SQL statements are forbidden; only a single read-only SELECT query is permitted.",
                    severity=ValidationSeverity.ERROR,
                )
            )
            return ValidationResult(
                is_valid=False,
                original_sql=sql,
                validated_sql=cleaned_sql,
                dialect=target_dialect,
                statement_type="MULTIPLE",
                issues=issues,
            )

        root = parsed_statements[0]
        statement_type = type(root).__name__.upper()

        self._check_read_only_ast(root, issues)
        self._check_injection_and_dangerous_constructs(root, issues)

        referenced_tables, referenced_columns = self._check_schema_grounding(
            root, schema, effective_approved, issues
        )
        self._check_select_star(root, issues)

        has_errors = any(
            issue.severity == ValidationSeverity.ERROR for issue in issues
        )
        limit_applied: int | None = None
        if not has_errors and self._enforce_limit:
            root, limit_applied = self._apply_limit_guardrail(root, issues)

        validated_sql = root.sql(dialect=target_dialect, pretty=True)
        parameterized_sql = ""
        bind_params: dict[str, Any] = {}
        if not has_errors and self._parameterize_literals:
            parameterized_sql, bind_params = self._parameterize_ast(
                root, target_dialect
            )
        else:
            parameterized_sql = validated_sql

        return ValidationResult(
            is_valid=not has_errors,
            original_sql=sql,
            validated_sql=validated_sql,
            parameterized_sql=parameterized_sql,
            bind_params=bind_params,
            dialect=target_dialect,
            statement_type=statement_type,
            referenced_tables=referenced_tables,
            referenced_columns=referenced_columns,
            limit_applied=limit_applied,
            issues=issues,
        )

    def _resolve_approved_tables(
        self, override: Iterable[str] | None
    ) -> set[str] | None:
        if override is not None:
            cleaned = {t.strip().lower() for t in override if t.strip()}
            return cleaned if cleaned else None
        return self._approved_tables

    def _check_read_only_ast(
        self, root: exp.Expression, issues: list[ValidationIssue]
    ) -> None:
        if not isinstance(root, _ALLOWED_ROOT_TYPES):
            issues.append(
                ValidationIssue(
                    code="NON_READ_ONLY_STATEMENT",
                    message=(
                        f"Statement type '{type(root).__name__.upper()}' is rejected. "
                        "Only read-only SELECT queries are allowed."
                    ),
                    severity=ValidationSeverity.ERROR,
                )
            )
            return

        for node in root.walk():
            if _FORBIDDEN_NODE_TYPES and isinstance(node, _FORBIDDEN_NODE_TYPES):
                issues.append(
                    ValidationIssue(
                        code="FORBIDDEN_AST_OPERATION",
                        message=(
                            f"Forbidden SQL operation '{type(node).__name__.upper()}' detected inside query."
                        ),
                        severity=ValidationSeverity.ERROR,
                    )
                )
            if isinstance(node, exp.Select) and node.args.get("into") is not None:
                issues.append(
                    ValidationIssue(
                        code="SELECT_INTO_FORBIDDEN",
                        message="SELECT ... INTO statements that write tables are forbidden.",
                        severity=ValidationSeverity.ERROR,
                    )
                )

    def _check_injection_and_dangerous_constructs(
        self, root: exp.Expression, issues: list[ValidationIssue]
    ) -> None:
        for table_node in root.find_all(exp.Table):
            tbl_lower = (table_node.name or "").strip().lower()
            db_lower = (table_node.db or "").strip().lower()
            if (
                tbl_lower in _SYSTEM_TABLE_NAMES
                or db_lower in _SYSTEM_TABLE_NAMES
                or tbl_lower.startswith(_SYSTEM_TABLE_PREFIXES)
            ):
                issues.append(
                    ValidationIssue(
                        code="SYSTEM_TABLE_ACCESS_FORBIDDEN",
                        message=(
                            f"Access to internal/system table '{table_node.sql()}' is prohibited."
                        ),
                        severity=ValidationSeverity.ERROR,
                    )
                )

        for node in root.walk():
            if isinstance(node, exp.Anonymous):
                fn_name = (node.name or "").strip().upper()
                if fn_name in _DANGEROUS_FUNCTIONS:
                    issues.append(
                        ValidationIssue(
                            code="DANGEROUS_FUNCTION_FORBIDDEN",
                            message=f"Function '{fn_name}' is blocked by SQL security policy.",
                            severity=ValidationSeverity.ERROR,
                        )
                    )
            elif isinstance(node, exp.Func):
                fn_name = (
                    (node.sql_name() if hasattr(node, "sql_name") else "")
                    or type(node).__name__
                ).strip().upper()
                if fn_name in _DANGEROUS_FUNCTIONS:
                    issues.append(
                        ValidationIssue(
                            code="DANGEROUS_FUNCTION_FORBIDDEN",
                            message=f"Function '{fn_name}' is blocked by SQL security policy.",
                            severity=ValidationSeverity.ERROR,
                        )
                    )

            if isinstance(node, exp.Or):
                if self._is_constant_tautology(node.left) or self._is_constant_tautology(
                    node.right
                ):
                    issues.append(
                        ValidationIssue(
                            code="SQL_INJECTION_TAUTOLOGY",
                            message="Query rejected due to suspected SQL injection tautology pattern (e.g., OR 1=1).",
                            severity=ValidationSeverity.ERROR,
                        )
                    )

    def _is_constant_tautology(self, expr: exp.Expression | None) -> bool:
        if expr is None:
            return False
        if isinstance(expr, exp.Boolean) and bool(expr.this) is True:
            return True
        if isinstance(expr, exp.EQ):
            left, right = expr.left, expr.right
            if isinstance(left, exp.Literal) and isinstance(right, exp.Literal):
                return str(left.this) == str(right.this) and left.is_string == right.is_string
        return False

    def _check_schema_grounding(
        self,
        root: exp.Expression,
        schema: DatabaseSchema,
        approved_tables: set[str] | None,
        issues: list[ValidationIssue],
    ) -> tuple[list[str], list[str]]:
        if not schema.tables:
            return [], []

        cte_names: set[str] = set()
        virtual_projected_cols: dict[str, set[str]] = {}

        for cte_node in root.find_all(exp.CTE):
            cte_alias = (cte_node.alias_or_name or "").strip().lower()
            if cte_alias:
                cte_names.add(cte_alias)
                if cte_node.this is not None:
                    virtual_projected_cols[cte_alias] = self._collect_projected_names(
                        cte_node.this
                    )

        for subquery_node in root.find_all(exp.Subquery):
            sub_alias = (subquery_node.alias or "").strip().lower()
            if sub_alias and subquery_node.this is not None:
                virtual_projected_cols[sub_alias] = self._collect_projected_names(
                    subquery_node.this
                )

        # global alias_map resolves qualified references across correlated subqueries
        alias_map: dict[str, tuple[str, str]] = {}
        referenced_tables: list[str] = []
        seen_tables: set[str] = set()

        for table_node in root.find_all(exp.Table):
            tbl_name = (table_node.name or "").strip()
            if not tbl_name:
                continue
            tbl_lower = tbl_name.lower()
            alias_lower = (table_node.alias or "").strip().lower()

            if tbl_lower in cte_names:
                alias_map[tbl_lower] = ("virtual", tbl_lower)
                if alias_lower:
                    alias_map[alias_lower] = ("virtual", tbl_lower)
                continue

            if tbl_lower in _SYSTEM_TABLE_NAMES or tbl_lower.startswith(_SYSTEM_TABLE_PREFIXES):
                continue

            table_schema = schema.get_table(tbl_name)
            if table_schema is None:
                issues.append(
                    ValidationIssue(
                        code="UNKNOWN_TABLE",
                        message=f"Table '{tbl_name}' does not exist in the active database schema.",
                        severity=ValidationSeverity.ERROR,
                    )
                )
                continue

            if (
                approved_tables is not None
                and table_schema.name.lower() not in approved_tables
            ):
                issues.append(
                    ValidationIssue(
                        code="UNAPPROVED_TABLE",
                        message=(
                            f"Access to table '{table_schema.name}' is restricted; "
                            f"approved tables are: {', '.join(sorted(approved_tables))}."
                        ),
                        severity=ValidationSeverity.ERROR,
                    )
                )
                continue

            if table_schema.name not in seen_tables:
                seen_tables.add(table_schema.name)
                referenced_tables.append(table_schema.name)

            alias_map[table_schema.name.lower()] = ("table", table_schema.name)
            if alias_lower:
                alias_map[alias_lower] = ("table", table_schema.name)

        for sub_alias in virtual_projected_cols:
            alias_map.setdefault(sub_alias, ("virtual", sub_alias))

        referenced_columns: list[str] = []
        seen_cols: set[str] = set()

        for select_node in root.find_all(exp.Select):
            scope_physical_tables, scope_virtual_names = self._get_select_scope_sources(
                select_node, schema, cte_names
            )
            scope_select_aliases = self._collect_projected_names(select_node, shallow=True)
            scope_virtual_cols: set[str] = set()
            for vname in scope_virtual_names:
                scope_virtual_cols.update(virtual_projected_cols.get(vname, set()))

            for col_node in select_node.find_all(exp.Column):
                if col_node.find_ancestor(exp.Select) is not select_node:
                    continue
                if isinstance(col_node.this, exp.Star):
                    continue
                col_name = (col_node.name or "").strip()
                if not col_name or col_name == "*":
                    continue
                col_lower = col_name.lower()
                if col_lower in _SPECIAL_SQL_KEYWORDS:
                    continue

                qualifier = (col_node.table or "").strip()
                qualifier_lower = qualifier.lower()
                col_label = f"{qualifier}.{col_name}" if qualifier else col_name
                if col_label not in seen_cols:
                    seen_cols.add(col_label)
                    referenced_columns.append(col_label)

                if qualifier_lower:
                    target = alias_map.get(qualifier_lower)
                    if target is None:
                        issues.append(
                            ValidationIssue(
                                code="UNKNOWN_TABLE_ALIAS",
                                message=(
                                    f"Table or alias '{qualifier}' in '{col_label}' is not defined in the query."
                                ),
                                severity=ValidationSeverity.ERROR,
                            )
                        )
                        continue
                    kind, real_name = target
                    if kind == "virtual":
                        vcols = virtual_projected_cols.get(real_name, set())
                        if vcols and "*" not in vcols and col_lower not in vcols:
                            issues.append(
                                ValidationIssue(
                                    code="UNKNOWN_COLUMN",
                                    message=(
                                        f"Column '{col_name}' does not exist in subquery/CTE '{qualifier}'."
                                    ),
                                    severity=ValidationSeverity.ERROR,
                                )
                            )
                        continue
                    valid_cols = schema.get_column_names(real_name)
                    if col_lower not in valid_cols:
                        issues.append(
                            ValidationIssue(
                                code="UNKNOWN_COLUMN",
                                message=(
                                    f"Column '{col_name}' does not exist on table '{real_name}'."
                                ),
                                severity=ValidationSeverity.ERROR,
                            )
                        )
                else:
                    if (
                        col_lower in scope_select_aliases
                        and col_node.find_ancestor(exp.Order, exp.Group, exp.Having)
                        is not None
                    ):
                        continue

                    if scope_virtual_names:
                        exists_in_virtual = (
                            "*" in scope_virtual_cols
                            or col_lower in scope_virtual_cols
                            or not scope_virtual_cols
                        )
                        exists_in_phys = any(
                            col_lower in schema.get_column_names(tbl)
                            for tbl in scope_physical_tables
                        )
                        if not exists_in_virtual and not exists_in_phys:
                            issues.append(
                                ValidationIssue(
                                    code="UNKNOWN_COLUMN",
                                    message=(
                                        f"Column '{col_name}' does not exist in referenced source(s)."
                                    ),
                                    severity=ValidationSeverity.ERROR,
                                )
                            )
                        continue

                    if scope_physical_tables:
                        exists_in_scope = any(
                            col_lower in schema.get_column_names(tbl)
                            for tbl in scope_physical_tables
                        )
                        if not exists_in_scope:
                            issues.append(
                                ValidationIssue(
                                    code="UNKNOWN_COLUMN",
                                    message=(
                                        f"Column '{col_name}' does not exist in referenced table(s): "
                                        f"{', '.join(scope_physical_tables)}."
                                    ),
                                    severity=ValidationSeverity.ERROR,
                                )
                            )

        return referenced_tables, referenced_columns

    def _get_select_scope_sources(
        self,
        select_node: exp.Select,
        schema: DatabaseSchema,
        cte_names: set[str],
    ) -> tuple[list[str], list[str]]:
        physical_tables: list[str] = []
        virtual_names: list[str] = []

        # Collect sources from current select and ancestor selects (for correlated subqueries)
        cursor: exp.Expression | None = select_node
        while cursor is not None:
            if cursor is not select_node and isinstance(cursor, (exp.CTE, exp.With)):
                break
            if isinstance(cursor, exp.Select):
                from_expr = cursor.args.get("from_")
                joins = cursor.args.get("joins") or []
                sources = ([from_expr.this] if from_expr and from_expr.this else []) + [
                    j.this for j in joins if j.this is not None
                ]
                for src in sources:
                    if isinstance(src, exp.Table):
                        name = (src.name or "").strip()
                        if not name:
                            continue
                        if name.lower() in cte_names:
                            virtual_names.append(name.lower())
                        else:
                            tbl_schema = schema.get_table(name)
                            if tbl_schema is not None and tbl_schema.name not in physical_tables:
                                physical_tables.append(tbl_schema.name)
                    elif isinstance(src, exp.Subquery):
                        sub_alias = (src.alias or "").strip().lower()
                        if sub_alias:
                            virtual_names.append(sub_alias)
            cursor = cursor.parent

        return physical_tables, virtual_names

    def _collect_projected_names(
        self, expr: exp.Expression, *, shallow: bool = False
    ) -> set[str]:
        names: set[str] = set()
        select_nodes = (
            [expr]
            if (shallow and isinstance(expr, exp.Select))
            else list(expr.find_all(exp.Select))
        )
        for select_node in select_nodes:
            for proj in select_node.expressions:
                if isinstance(proj, exp.Star):
                    names.add("*")
                elif isinstance(proj, exp.Alias) and proj.alias:
                    names.add(proj.alias.lower())
                elif isinstance(proj, exp.Column):
                    if isinstance(proj.this, exp.Star):
                        names.add("*")
                    elif proj.name:
                        names.add(proj.name.lower())
        return names

    def _check_select_star(
        self, root: exp.Expression, issues: list[ValidationIssue]
    ) -> None:
        for star in root.find_all(exp.Star):
            if isinstance(star.parent, exp.Count):
                continue
            if self._allow_select_star:
                issues.append(
                    ValidationIssue(
                        code="SELECT_STAR_WARNING",
                        message="Query uses SELECT *; explicit column selection is recommended.",
                        severity=ValidationSeverity.WARNING,
                    )
                )
            else:
                issues.append(
                    ValidationIssue(
                        code="SELECT_STAR_FORBIDDEN",
                        message="Wildcard SELECT * is disallowed by validation policy.",
                        severity=ValidationSeverity.ERROR,
                    )
                )
            break

    def _apply_limit_guardrail(
        self,
        root: exp.Expression,
        issues: list[ValidationIssue],
    ) -> tuple[exp.Expression, int | None]:
        if not isinstance(root, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
            return root, None

        existing_limit = root.args.get("limit")
        if existing_limit is None:
            if self._is_single_row_aggregate(root):
                return root, None
            limited = root.limit(self._max_rows)
            issues.append(
                ValidationIssue(
                    code="AUTO_LIMIT_APPLIED",
                    message=f"Added safety LIMIT {self._max_rows} to prevent unbounded result sets.",
                    severity=ValidationSeverity.WARNING,
                )
            )
            return limited, self._max_rows

        limit_expr = existing_limit.expression
        if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
            try:
                requested = int(limit_expr.this)
                if requested > self._max_rows:
                    clamped = root.limit(self._max_rows)
                    issues.append(
                        ValidationIssue(
                            code="LIMIT_CLAMPED",
                            message=(
                                f"Requested LIMIT {requested} exceeded max_rows ({self._max_rows}) "
                                f"and was clamped to {self._max_rows}."
                            ),
                            severity=ValidationSeverity.WARNING,
                        )
                    )
                    return clamped, self._max_rows
                return root, requested
            except ValueError:
                return root, None
        return root, None

    def _is_single_row_aggregate(self, root: exp.Expression) -> bool:
        if not isinstance(root, exp.Select):
            return False
        if root.args.get("group") is not None:
            return False
        projections = root.expressions
        if not projections:
            return False
        return all(
            any(isinstance(node, exp.AggFunc) for node in proj.walk())
            for proj in projections
        )

    def _parameterize_ast(
        self, root: exp.Expression, target_dialect: str
    ) -> tuple[str, dict[str, Any]]:
        cloned = root.copy()
        bind_params: dict[str, Any] = {}
        counter = 1

        for lit in list(cloned.find_all(exp.Literal)):
            if lit.find_ancestor(exp.Where, exp.Having) is None:
                continue
            if not isinstance(lit.parent, _COMPARISON_PARENT_TYPES):
                continue

            if lit.is_string:
                value: Any = str(lit.this)
            elif lit.is_int:
                try:
                    value = int(lit.this)
                except ValueError:
                    value = str(lit.this)
            elif lit.is_number:
                try:
                    value = float(lit.this)
                except ValueError:
                    value = str(lit.this)
            else:
                value = str(lit.this)

            param_name = f"p_{counter}"
            counter += 1
            bind_params[param_name] = value
            lit.replace(exp.Placeholder(this=param_name))

        return cloned.sql(dialect=target_dialect, pretty=True), bind_params

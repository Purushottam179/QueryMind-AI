# QUERYMIND AI — Security Architecture & Controls

QUERYMIND AI treats natural-language-to-SQL translation as untrusted code generation and applies defense-in-depth safeguards at the AST, connection, configuration, and presentation layers.

## 1. SQL Parsing, AST Hardening & Read-Only Validation

Every generated, user-edited, or optimized SQL string must pass `SQLValidationEngine.validate()` (`backend/sql_validation_engine.py`) powered by **SQLGlot** before any database execution is permitted:

1. **Single-Statement Read-Only Whitelist:** Only single `SELECT` (or `WITH ... SELECT` CTE) statements are permitted. Multi-statement queries separated by semicolons are rejected (`MULTIPLE_STATEMENTS_FORBIDDEN`).
2. **Destructive & Mutation Statement Rejection:** `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `TRUNCATE`, `MERGE`, `PRAGMA`, `ATTACH`, `DETACH`, `GRANT`, `REVOKE`, `VACUUM`, `ANALYZE`, `COPY`, and `REPLACE` are blocked at the AST level.
3. **Injection Pattern Guards:**
   - Detects always-true tautologies such as `WHERE ... OR 1 = 1` or `'a' = 'a'` (`SQL_INJECTION_TAUTOLOGY`).
   - Blocks system catalog tables (`sqlite_master`, `sqlite_schema`, `information_schema`, `pg_catalog`, `pg_tables`, `pg_user`, `sys`, `mysql`, `pragma_*`).
   - Blocks dangerous side-effect functions (`LOAD_EXTENSION`, `FTS3_TOKENIZER`, `WRITEFILE`, `READFILE`, `RANDOMBLOB`, `ZEROBLOB`, `SLEEP`, `PG_SLEEP`, `WAITFOR`, `XP_CMDSHELL`).
4. **Literal Parameterization:** User-provided literal predicates (`'New York'`, `300`, dates) are extracted into SQLAlchemy bound parameters (`:p_1`, `:p_2`, ...) inside `ValidationResult.parameterized_sql` and `bind_params`.
5. **Schema & Table Allowlist Enforcement:** All referenced tables and columns are cross-checked against the extracted schema snapshot and optional `APPROVED_TABLES` allowlist.
6. **Configurable Maximum Row Cap:** Enforces `LIMIT <= MAX_QUERY_ROWS` (default `1000`) automatically unless returning a single ungrouped aggregate row, and truncates safely in Python (`max_rows + 1` fetch check).

## 2. Database Connection & Execution Isolation

- **Read-Only Execution Connection:** `DatabaseConnectionManager.get_read_only_connection()` enforces `PRAGMA query_only = ON` on SQLite connections and rolls back any implicit connection transaction state cleanly.
- **Execution Gate:** `QueryExecutionEngine` refuses raw strings or invalid `ValidationResult` instances and raises `SQLValidationError`.
- **Query Timeout Protection:** SQLite progress handlers (`set_progress_handler`) abort long-running or recursive read workloads cleanly after `QUERY_TIMEOUT_SECONDS` (and `SET LOCAL statement_timeout` is used on PostgreSQL).

## 3. Bounded SQL Repair & Safe Optimization

- **Security Boundary Preserved During Repair:** SQL correction retries (`max_sql_repair_attempts`, default `2`) only run on correctable syntax or unknown schema identifier codes (`SQL_SYNTAX_ERROR`, `UNKNOWN_COLUMN`, `UNKNOWN_TABLE`, `UNKNOWN_TABLE_ALIAS`). Security violations bypass repair and fail immediately.
- **Non-Auto-Executing Optimization:** `SQLOptimizationEngine` never invokes `QueryExecutionEngine`. Any optimized SQL rewrite (and user edit) is passed back through `SQLValidationEngine` before execution is enabled, and advisory `CREATE INDEX` snippets are rendered read-only.

## 4. API Keys, Database Credentials & Secrets Hygiene

- **Git Exclusion:** [`.gitignore`](../.gitignore) excludes `.env`, `.env.*`, `.streamlit/secrets.toml`, `secrets.toml`, local `.db`/`.sqlite` files, `database/.uploads/`, keys, certificates, and logs.
- **Secret Loading Order:** `utils/config.py` loads configuration cleanly from OS environment variables, local `.env`, and Streamlit Cloud `st.secrets` (`LLM_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`), prioritizing OS environment overrides.
- **UI Password Masking:** Both the Settings LLM API key field and custom SQLAlchemy URL input use `type="password"` masking, and connection URLs displayed in Settings or errors are sanitized with `mask_database_url()`.
- **Log Redaction:** `SensitiveDataFilter` (`utils/logger.py`) redacts Groq (`gsk_*`), OpenAI (`sk-*`), `Bearer` tokens, and embedded database URL passwords from application logs.

# QUERYMIND AI — Project Architecture

QUERYMIND AI follows a clean, layered architecture separating presentation, conversational orchestration, domain engines, prompt builders, infrastructure services, and persistence.

## Modular Directory Structure

```text
text-to-sql/
├── app.py                              # Streamlit entrypoint, config bootstrap & page router
├── requirements.txt                    # Python dependencies for local & Streamlit Cloud deployment
├── pyproject.toml                      # Project metadata & pytest configuration
├── .env.example                        # Environment variable template (safe to commit)
├── .gitignore                          # Excludes .env, secrets.toml, local DBs, caches
├── .streamlit/
│   ├── config.toml                     # Dark navy & blue Streamlit theme configuration
│   └── secrets.toml.example            # Streamlit Cloud TOML secrets template
├── assets/
│   ├── logo.svg                        # Brand SVG mark
│   └── styles.css                      # SaaS dark-navy CSS styling
├── backend/
│   ├── __init__.py                     # Public backend package exports
│   ├── models.py                       # Pydantic v2 domain models & pipeline state contracts
│   ├── nlu_engine.py                   # 9-dimension pre-SQL Natural Language Understanding
│   ├── ambiguity_detector.py           # 0-100 ambiguity scoring & 4-band classification
│   ├── interpretation_detector.py      # Competing interpretation discovery & selection check
│   ├── clarification_engine.py         # Single-question multi-round Clarification Engine
│   ├── conversation_manager.py         # Session state, answer editing, corrections & resets
│   ├── sql_generation_engine.py        # Schema-grounded SQL generation & repair via LLM
│   ├── sql_validation_engine.py        # SQLGlot AST parser, sanitizer & parameterizer
│   ├── sql_optimization_engine.py      # AST + AI query optimization & index advisor
│   ├── query_execution_engine.py       # Read-only execution engine into Pandas DataFrames
│   ├── result_explanation_engine.py    # DataFrame-grounded natural-language insights
│   ├── visualization_engine.py         # Automated Plotly chart selection & building
│   └── pipeline.py                     # End-to-end TextToSQLPipeline orchestrator
├── database/
│   ├── __init__.py                     # Database package exports
│   ├── connection_manager.py           # SQLAlchemy engine lifecycle & read-only enforcement
│   ├── sample_data.py                  # 4-table retail SQLite schema & idempotent seeder
│   └── initializer.py                  # Startup initializer with read-only cloud temp fallback
├── services/
│   ├── __init__.py                     # Service package exports
│   ├── llm_service.py                  # Groq / OpenAI-compatible SDK wrapper & metrics
│   ├── schema_service.py               # SQLAlchemy schema, PK/FK & relationship extractor
│   └── query_history_service.py        # Bounded session query audit log & replay snapshots
├── prompts/
│   ├── base.py                         # Shared schema context & clarification formatters
│   ├── nlu_prompts.py                  # Pre-SQL NLU prompt templates
│   ├── interpretation_prompts.py       # Multiple-interpretation detection prompt templates
│   ├── clarification_prompts.py        # Ambiguity-aware single-question prompts
│   ├── sql_generation_prompts.py       # Dialect SQL generation & bounded repair prompts
│   ├── sql_optimization_prompts.py     # Performance & index optimization prompts
│   ├── result_explanation_prompts.py   # Result grounding & anti-hallucination prompts
│   └── visualization_prompts.py        # Visualization title & insight helpers
├── frontend/
│   ├── state.py                        # Streamlit session_state container & settings wiring
│   ├── styles.py                       # CSS/SVG asset loaders & status pill HTML builders
│   ├── sidebar.py                      # 6-page navigation sidebar & connection pills
│   ├── workspace.py                    # AI Query Assistant conversational workspace
│   ├── nlu_ui.py                       # Structured NLU inspection panels
│   ├── interpretation_ui.py            # Multiple interpretation selector cards
│   ├── clarification_ui.py             # Ambiguity score gauge & suggestion answer buttons
│   ├── conversation_ui.py              # Session context bar, answer editor & correction box
│   ├── optimization_ui.py              # Side-by-side Original vs Optimized SQL review panel
│   ├── results_ui.py                   # SQL preview, results table, Plotly tabs & trace UI
│   ├── explorer_ui.py                  # Database Explorer with DDL, previews & ER graph
│   ├── history_ui.py                   # Query History audit log, Copy SQL & Reopen Query
│   ├── dashboard_ui.py                 # Executive KPI overview page
│   ├── analytics_ui.py                 # Live retail analytics & telemetry charts
│   └── settings_ui.py                  # LLM API, DB connection & security policy controls
├── utils/
│   ├── config.py                       # Pydantic BaseSettings + .env + st.secrets loader
│   ├── exceptions.py                   # Typed application exception hierarchy
│   ├── helpers.py                      # JSON extraction, dialect normalization & URL masking
│   └── logger.py                       # Redacting logging filter for API keys & DB passwords
├── docs/
│   ├── ARCHITECTURE.md                 # Architecture specification (this document)
│   └── SECURITY.md                     # Security hardening & threat controls
└── tests/
    ├── conftest.py                     # Isolated temp DB & fake OpenAI client fixtures
    ├── benchmark_dataset.py            # 54-question evaluation dataset
    ├── evaluator.py                    # Ground-truth SQL & clarification evaluator
    └── test_*.py                       # 100 unit, integration, AppTest & benchmark tests
```

## Sample Retail Database Schema

On first launch, `database/initializer.py` creates and seeds the sample SQLite database (`retail_analytics.db`):

```mermaid
erDiagram
    customers ||--o{ orders : places
    orders ||--|{ order_items : contains
    products ||--o{ order_items : referenced_by

    customers {
        int customer_id PK
        text customer_name
        text email
        text city
        text registration_date
    }

    orders {
        int order_id PK
        int customer_id FK
        text order_date
        float amount
        text status
    }

    products {
        int product_id PK
        text product_name
        text category
        float price
        int stock_quantity
    }

    order_items {
        int item_id PK
        int order_id FK
        int product_id FK
        int quantity
        float unit_price
    }
```

## Architectural Contracts

- **Never Execute Unvalidated SQL:** `QueryExecutionEngine.execute()` accepts only a passing `ValidationResult` produced by `SQLValidationEngine`. Passing raw SQL strings or failing `ValidationResult` objects raises `SQLValidationError`.
- **Single-Question Iterative Clarification:** `ClarificationEngine` asks at most one question per round, prevents duplicate re-asking via normalized history matching, and resolves progressively with `AmbiguityDetector`.
- **Zero Silent Interpretation Guessing:** Whenever `InterpretationDetector` finds multiple materially different SQL interpretations (`selection_required=True`), `TextToSQLPipeline` pauses in `AWAITING_INTERPRETATION`.
- **Strict Separation of Optimization from Execution:** `SQLOptimizationEngine` never connects to `QueryExecutionEngine`; candidate optimized SQL is always validated through `SQLValidationEngine` before explicit user confirmation.

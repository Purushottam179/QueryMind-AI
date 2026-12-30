# QUERYMIND AI — Intelligent Text-to-SQL with Clarification Engine

<p align="left">
  <img src="assets/logo.svg" width="56" height="56" alt="QUERYMIND AI Logo"/>
</p>

**QUERYMIND AI** is an enterprise-ready AI-powered **Text-to-SQL** application built with Python, Streamlit, SQLAlchemy, SQLGlot, Pandas, and Plotly. Instead of blindly translating vague business questions into brittle SQL, QUERYMIND AI scores query ambiguity (`0–100`), detects competing interpretations, clarifies missing intent one question at a time, validates every SQL query against your database AST before execution, suggests safe SQL optimizations side-by-side, and generates grounded insights and interactive Plotly charts.

---

## Key Capabilities

- **Pre-SQL Natural Language Understanding (`backend/nlu_engine.py`)**: Extracts intent, tables, columns, aggregations, filters, sorting, temporal constraints, and missing criteria as structured JSON before SQL generation.
- **Intelligent Ambiguity Scoring (`backend/ambiguity_detector.py`)**: Calculates a transparent **0–100 ambiguity score** across 6 dimensions (*Missing Filters*, *Unclear Ranking Criteria*, *Ambiguous Date Ranges*, *Missing Aggregation Requirements*, *Unclear Entity References*, *Multiple Possible Interpretations*) and classifies queries into **Low (0–25)**, **Moderate (26–50)**, **High (51–75)**, and **Very high (76–100)** ambiguity bands.
- **Multiple Interpretation Detection (`backend/interpretation_detector.py`)**: Identifies valid competing interpretations (e.g., *"Show monthly customer performance"* → spending vs. order count vs. unique customers vs. AOV) and lets the user choose before generating SQL.
- **Single-Question Iterative Clarification (`backend/clarification_engine.py`, `backend/conversation_manager.py`)**: Asks one focused question at a time with clickable suggestion buttons, remembers answers across turns, prevents duplicate questions, and supports editing past answers or submitting natural-language corrections.
- **Dialect-Aware SQL Generation & Self-Repair (`backend/sql_generation_engine.py`)**: Produces schema-grounded SQL using PK/FK joins and column metadata, informs users when the schema cannot answer a request, and runs bounded repair on fixable syntax/identifier errors.
- **Strict SQLGlot Security Validation (`backend/sql_validation_engine.py`)**: Enforces read-only `SELECT` execution, rejects DDL/DML/multi-statements/injection patterns, parameterizes literals, validates schema identifiers & table allowlists, and applies row limits + query timeouts.
- **AI-Assisted SQL Optimization (`backend/sql_optimization_engine.py`)**: Reviews generated SQL for unnecessary joins, redundant filters, non-sargable conditions, expensive operations, index recommendations, and structural alternatives — showing Original vs. Optimized SQL side-by-side without auto-executing.
- **Grounded Explanations & Smart Plotly Visualizations (`backend/result_explanation_engine.py`, `backend/visualization_engine.py`)**: Computes DataFrame-verified extremes/trends and automatically renders interactive Line, Bar, Pie, Scatter, Area, Histogram, or KPI charts with CSV export.
- **6-Section SaaS Interface (`frontend/`)**: *Dashboard*, *AI Query Assistant*, *Database Explorer* (with DDL, live previews & Plotly ER graph), *Query History* (reopen runs & copy SQL), *Analytics*, and *Settings*.

---

## Project Architecture

```text
text-to-sql/
├── app.py                   # Thin Streamlit entrypoint & multi-page router
├── requirements.txt         # Runtime & test dependencies
├── pyproject.toml           # Project metadata & pytest configuration
├── .env.example             # Environment variables template (no secrets)
├── .streamlit/
│   ├── config.toml          # Dark navy & blue Streamlit UI theme
│   └── secrets.toml.example # Streamlit Cloud secrets template
├── backend/                 # NLU, Ambiguity, Interpretation, Clarification, SQL Gen/Opt/Val/Exec, Viz, Pipeline
├── prompts/                 # Structured JSON prompt builders for every AI stage
├── database/                # SQLAlchemy ConnectionManager, sample retail DB seeder & initializer
├── services/                # Groq/OpenAI LLM client, SQLAlchemy schema extractor, query history store
├── utils/                   # Pydantic settings (.env + st.secrets), redacting logger, URL masking & helpers
├── frontend/                # Modular Streamlit pages, workspace cards, sidebar & CSS loaders
├── assets/                  # Dark-navy styles.css & SVG brand logo
├── docs/                    # ARCHITECTURE.md & SECURITY.md
└── tests/                   # 100 unit, integration, Streamlit AppTest & benchmark tests
```

See the full component breakdown and entity-relationship diagram in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## System Workflow

```mermaid
flowchart LR
    U["User Natural Language Question"] --> NLU["Pre-SQL NLU Analysis"]
    NLU --> AMB["Ambiguity Score (0-100) + Interpretation Detector"]
    AMB -->|"Multiple Valid Meanings"| INT["User Selects Interpretation"]
    AMB -->|"High Ambiguity / Unresolved"| CLR["Clarification Card (1 Question / Turn)"]
    INT --> CLR
    CLR -->|"Answer Stored in Context"| AMB
    AMB -->|"Low Ambiguity / READY_FOR_SQL"| GEN["SQL Generation Engine"]
    GEN --> VAL["SQLGlot AST Security Validator"]
    VAL -->|"Fixable Syntax / Column Error (<=2x)"| GEN
    VAL -->|"Blocked (DDL/DML/Injection)"| ERR["Safe Rejection Message"]
    VAL -->|"Valid Read-Only SQL"| OPT["AI + AST SQL Optimizer (No Auto-Exec)"]
    OPT --> REV["Preview Original vs Optimized SQL"]
    REV -->|"User Approves Execution"| EXEC["Read-Only Execution (Pandas + Timeout)"]
    EXEC --> OUT["Grounded Explanation + Plotly Charts + History"]
```

---

## Installation (Local Setup)

### Prerequisites
- Python **3.10+** (`3.11`–`3.13` tested)
- A **Groq API key** (`console.groq.com`), **OpenAI API key**, or a local OpenAI-compatible server (e.g., Ollama / LM Studio)

### Exact Commands to Run Locally

#### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/querymind-ai.git
cd querymind-ai
```

#### 2. Create and activate a virtual environment
- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

#### 3. Install dependencies
```bash
pip install -r requirements.txt
```

#### 4. Configure environment variables securely
- **Windows (PowerShell):**
  ```powershell
  Copy-Item .env.example .env
  ```
- **macOS / Linux:**
  ```bash
  cp .env.example .env
  ```
Open `.env` and set your API key:
```dotenv
LLM_PROVIDER=groq
LLM_API_KEY=your_actual_api_key_here
LLM_MODEL=llama-3.3-70b-versatile
```
*(You can also configure or override credentials in-app under **Settings → AI & LLM Provider** without modifying files on disk.)*

#### 5. Run the Streamlit application
```bash
streamlit run app.py
```
On first launch, `database/initializer.py` automatically creates and seeds `database/retail_analytics.db` (`customers`, `orders`, `products`, `order_items`), and opens QUERYMIND AI at `http://localhost:8501`.

#### 6. Run the automated test suite & benchmark evaluation
```bash
pytest
```

---

## Deploying to Streamlit Community Cloud

QUERYMIND AI is pre-configured for **Streamlit Community Cloud** (`app.py`, `.streamlit/config.toml`, `requirements.txt`, `st.secrets` integration, and temp-directory fallback if the repository mount is read-only).

### Step-by-Step Deployment

1. **Push your code to GitHub** *(verify first via `git status` that `.env`, `.streamlit/secrets.toml`, and `database/*.db` are NOT tracked)*:
   ```bash
   git init
   git add .
   git commit -m "Initial QUERYMIND AI deployment commit"
   git branch -M main
   git remote add origin https://github.com/<your-username>/querymind-ai.git
   git push -u origin main
   ```
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app** (or **New app**) and fill in:
   - **Repository:** `<your-username>/querymind-ai`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Open **Advanced settings** before deploying:
   - **Python version:** `3.11` or `3.12` (or `3.13`)
   - **Secrets:** Paste the contents from [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example) and replace `your_groq_or_openai_api_key_here` with your live API key:
     ```toml
     LLM_PROVIDER = "groq"
     LLM_API_KEY = "gsk_your_real_api_key_here"
     LLM_BASE_URL = "https://api.groq.com/openai/v1"
     LLM_MODEL = "llama-3.3-70b-versatile"

     DATABASE_URL = "sqlite:///database/retail_analytics.db"
     AUTO_SEED_SAMPLE_DB = true
     MAX_QUERY_ROWS = 1000
     QUERY_TIMEOUT_SECONDS = 15
     ```
5. Click **Deploy!**. On container startup, `ensure_database_initialized()` automatically seeds `retail_analytics.db` (falling back cleanly to the OS temp directory if the mount is read-only).

---

## Sample Queries

Try these questions directly in **AI Query Assistant** to test every subsystem:

| Category | Sample Question | Expected System Behavior |
| :--- | :--- | :--- |
| **Clear SQL (Low Ambiguity `0–25`)** | `Count customers by city` | Proceeds straight to SQL validation/preview, computes counts per city, and renders a Bar chart |
| **Complex Analytical SQL** | `Show total completed revenue by product category` | Multi-table join (`orders` → `order_items` → `products`), `WHERE status = 'completed'`, Pie/Bar chart |
| **Multiple Interpretations** | `Show monthly customer performance` | Detects 4 distinct interpretations (*Customer spending*, *Order count*, *Unique customers*, *Average order value*) and asks you to select one |
| **Ranking Clarification (`High 51–75`)** | `Show top 5 customers` | Asks whether to rank by total spending, order count, or average order value with clickable options |
| **Multi-Round Clarification (`Very high 76–100`)** | `Show top customers` | Round 1 clarifies ranking metric; Round 2 clarifies display limit (`Top 5` / `Top 10`); combines full context |
| **Temporal Clarification** | `Show recent orders` | Detects vague timeframe `'recent'` and asks exact period (`Last 7 days`, `30 days`, `90 days`) |
| **Threshold Clarification** | `Find expensive products` | Clarifies top-N highest priced vs. price cutoff (`>$200`, `>$400`) |
| **Schema Gap Protection** | `List all customer phone numbers` | Refuses cleanly with a missing-schema explanation instead of inventing nonexistent columns |

---

## Screenshots

Run the application locally (`streamlit run app.py`) to explore all six interactive views. Store exported PNG screenshots under `assets/screenshots/` using the layout below:

| View | Path | Highlights Shown |
| :--- | :--- | :--- |
| **Executive Dashboard** | `assets/screenshots/01_dashboard.png` *(optional local capture)* | Live DB/LLM connection badges, table counts, quick action buttons |
| **AI Query Assistant — Ambiguity & Clarification** | `assets/screenshots/02_clarification.png` | `0–100` ambiguity gauge, explanation card, multiple interpretation selector & clickable answers |
| **AI Query Assistant — SQL Optimization & Results** | `assets/screenshots/03_optimization_results.png` | Side-by-side Original vs. Optimized SQL, index recommendations, grounded explanation & Plotly chart |
| **Database Explorer** | `assets/screenshots/04_database_explorer.png` | All tables overview grid, DDL structure, FK relationships diagram & validated CSV preview |
| **Query History** | `assets/screenshots/05_query_history.png` | Searchable audit log with timestamps, execution status pills, `Copy SQL` & `Reopen Query` |
| **Analytics & Settings** | `assets/screenshots/06_analytics_settings.png` | Live retail KPIs/trends, LLM presets, `.db` uploader & security guardrails |

---

## Security & Secret Management

- **Zero Secrets Committed:** `.gitignore` ignores `.env`, `.env.*`, `.streamlit/secrets.toml`, keys, and local SQLite files. Never commit real credentials or production `.db` exports.
- **Strict Read-Only Execution:** All generated, edited, and optimized SQL passes **SQLGlot AST** validation (`SELECT`-only, no `DROP`/`DELETE`/`INSERT`/`UPDATE`/`ALTER`/`CREATE`/`TRUNCATE`, no multi-statement payloads, injection tautology rejection, table allowlist enforcement, bound parameters, `PRAGMA query_only = ON`, row caps, and execution timeouts).
- **Credential Masking:** Settings inputs mask API keys and custom database URLs, and `SensitiveDataFilter` redacts credentials from logs.

Full security threat model and controls: [`docs/SECURITY.md`](docs/SECURITY.md).

---

## Evaluation & Test Report

QUERYMIND AI includes a **100-test pytest suite** covering unit tests, Streamlit UI `AppTest` checks, all 14 end-to-end failure/security scenarios, and a **54-question quantitative benchmark evaluation** (`tests/benchmark_dataset.py` + `tests/evaluator.py`) graded strictly from SQLite execution matches, canonical AST comparison, and actual runtime timings (ignoring LLM self-reported `.confidence`).

See the full generated benchmark results in [`TEST_REPORT.md`](TEST_REPORT.md).

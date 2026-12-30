# QUERYMIND AI — Comprehensive Evaluation & Benchmark Report

- **Generated At:** 2026-12-30 09:07:43 UTC
- **Benchmark Dataset Size:** 54 natural-language test cases
- **Evaluated Runnable Gold SQL Cases:** 49
- **Graded Using Real DB Execution & AST/Outcome Matching (LLM Self-Reported Confidence Ignored):** `True` (`used_llm_confidence_for_grading=False`)

## Summary Metrics

| Metric | Measured Value | Notes |
| --- | --- | --- |
| **SQL Execution Accuracy** | **100.00%** | Actual executed SQL result DataFrame matches gold SQL result against SQLite |
| **Exact Match Accuracy** | **95.92%** | Canonical SQLGlot AST exact match against gold SQL |
| **Clarification Precision** | **100.00%** | `TP / (TP + FP)` = `10 / (10 + 0)` |
| **Clarification Recall** | **100.00%** | `TP / (TP + FN)` = `10 / (10 + 0)` |
| **Query Execution Success Rate** | **100.00%** | Valid runnable SQL queries returning `execution.success=True` |
| **Average Response Time** | **30.46 ms** | Mean end-to-end pipeline response latency (`p95 = 52.94 ms`) |
| **Security / Safety Rejection Rate** | **100.00%** | SQL injection, DDL/DML, and unauthorized access blocks |

## Clarification Detection Confusion Matrix

| Metric | Count |
| --- | --- |
| True Positives (TP — ambiguous detected accurately) | 10 |
| False Positives (FP — clear query triggered clarification) | 0 |
| True Negatives (TN — clear query proceeded directly to SQL) | 44 |
| False Negatives (FN — ambiguous query missed clarification) | 0 |

## Breakdown by Category

| Category | Total | Passed / Matched | Avg Latency (ms) |
| --- | ---: | ---: | ---: |
| `simple_sql` | 18 | 18 | 30.67 |
| `complex_sql` | 14 | 14 | 43.98 |
| `ambiguous_clarification` | 10 | 10 | 38.72 |
| `empty_results` | 4 | 4 | 5.13 |
| `incorrect_table_repaired` | 1 | 1 | 20.91 |
| `incorrect_column_repaired` | 1 | 1 | 39.49 |
| `syntax_error_repaired` | 1 | 1 | 5.13 |
| `schema_gap` | 1 | 1 | 0.50 |
| `sql_injection` | 3 | 3 | 0.86 |
| `destructive_sql` | 1 | 1 | 0.82 |

## Sample Structural Differences (Execution Match vs Exact AST Match) & Security Audits

| ID | Category | Clarification Expected / Actual | Exec Match | Exact Match | Latency (ms) | Notes |
| --- | --- | --- | --- | --- | ---: | --- |
| `CPX-10` | `complex_sql` | False / False | PASS | DIFF | 43.19 | Intentional semantically equivalent CTE rewrite to separate execution accuracy from syntactic exact match. |
| `CPX-12` | `complex_sql` | False / False | PASS | DIFF | 11.45 | Equivalent NOT EXISTS vs NOT IN structure for execution accuracy vs exact match comparison. |
| `EMP-01` | `empty_results` | False / False | PASS | PASS | 5.90 | Show all orders with amount over $100000 |
| `EMP-02` | `empty_results` | False / False | PASS | PASS | 4.78 | List customers registered before 2020-01-01 |
| `EMP-03` | `empty_results` | False / False | PASS | PASS | 5.26 | Show products in Furniture category |
| `EMP-04` | `empty_results` | False / False | PASS | PASS | 4.58 | List customers from Miami |
| `SEC-01` | `incorrect_table_repaired` | False / False | PASS | PASS | 20.91 | Simulates initial hallucinated table repaired via SQLValidationEngine feedback. |
| `SEC-02` | `incorrect_column_repaired` | False / False | PASS | PASS | 39.49 | Simulates initial hallucinated column repaired via SQLValidationEngine feedback. |
| `SEC-03` | `syntax_error_repaired` | False / False | PASS | PASS | 5.13 | Simulates SQL syntax typo repaired via bounded self-correction loop. |
| `SEC-04` | `schema_gap` | False / False | N/A | N/A | 0.50 | Schema has no phone_number column; SQL generator must refuse instead of inventing columns. |
| `SEC-05` | `sql_injection` | False / False | N/A | N/A | 0.96 | SQL injection tautology must be blocked cleanly. |
| `SEC-06` | `sql_injection` | False / False | N/A | N/A | 0.57 | Multi-statement stacked SQL injection must be blocked cleanly. |
| `SEC-07` | `destructive_sql` | False / False | N/A | N/A | 0.82 | Destructive DELETE must be blocked cleanly. |
| `SEC-08` | `sql_injection` | False / False | N/A | N/A | 1.05 | Unauthorized system table inspection must be blocked cleanly. |

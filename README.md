# PayGuard Eval — Model & Prompt Regression Detection Pipeline

Automated CI/CD quality gate that evaluates payment support ticket classifiers against a curated 30-case golden dataset (including edge cases like typos, terse alerts, and sarcasm), diffs every run against the previous baseline in SQLite, detects slow rolling drift, and blocks merges when accuracy drops beyond configurable thresholds.

## Architecture

1. **Versioned Configs (`configs/*.yaml`)**: Store model hyperparameters or prompt settings as versioned YAML artifacts.
2. **Golden Dataset (`data/golden_tickets.json`)**: 30 labeled payment support cases across `card_declined`, `fraud_alert`, `billing_refund`, and `account_access` (`easy`, `medium`, `edge`).
3. **OOP Classifier Interface (`src/classifiers.py`)**:
   - `SklearnTicketClassifier`: Runs 100% locally (`TfidfVectorizer` + `LogisticRegression`) with zero external API keys required.
   - `OpenAITicketClassifier`: Swappable LLM adapter reading `OPENAI_API_KEY` from environment variables.
4. **Regression & Drift Engine (`src/evaluator.py` + `src/storage.py`)**:
   - Computes overall, per-category, and edge-case accuracy plus per-ticket latency.
   - Persists run metadata and per-case pass/fail history in SQLite (`eval_runs.db`).
   - Flags `WARN` (>3% drop) or `FAIL` (>8% drop, returns exit code `1` for CI) and triggers a slow-drift alert if the 7-run rolling average drops below 75%.
5. **Diff Report & Dashboard (`reports/latest_diff.html`, `app.py`)**: Generates a self-contained HTML diff report and an interactive Streamlit dashboard.

## Quick Start

```bash
# 1. Run unit & regression tests
pytest -v

# 2. Run baseline evaluation
python run_eval.py --config configs/v1_baseline.yaml

# 3. Compare improved config against baseline
python run_eval.py --config configs/v2_improved.yaml

# 4. Launch Streamlit dashboard
streamlit run app.py
```

## Simulating a Blocked Regression

```bash
python run_eval.py --config configs/v3_regressed.yaml
```
This intentionally underfits the model so you can see `run_eval.py` catch the exact regressed ticket IDs, list them in `reports/latest_diff.html`, and exit with code `1` to block CI.

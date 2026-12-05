import json
from pathlib import Path
import sqlite3
from typing import Dict, List, Optional, Tuple

from src.models import EvalRunSummary, PredictionResult


class EvalDatabase:
    """SQLite persistence for evaluation runs and per-case results."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    total_cases INTEGER NOT NULL,
                    passed_cases INTEGER NOT NULL,
                    overall_accuracy REAL NOT NULL,
                    edge_accuracy REAL NOT NULL,
                    avg_latency_ms REAL NOT NULL,
                    per_category_json TEXT NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS case_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    case_id TEXT NOT NULL,
                    predicted_category TEXT NOT NULL,
                    expected_category TEXT NOT NULL,
                    passed INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES eval_runs(id)
                )
                """
            )

    def save_run(self, summary: EvalRunSummary) -> int:
        status = summary.diff.status if summary.diff else "PASS"
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO eval_runs (
                    version_id, provider, model_name, timestamp,
                    total_cases, passed_cases, overall_accuracy,
                    edge_accuracy, avg_latency_ms, per_category_json, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    summary.version_id,
                    summary.provider,
                    summary.model_name,
                    summary.timestamp,
                    summary.total_cases,
                    summary.passed_cases,
                    summary.overall_accuracy,
                    summary.edge_accuracy,
                    summary.avg_latency_ms,
                    json.dumps(summary.per_category_accuracy),
                    status,
                ),
            )
            run_id = int(cursor.lastrowid)
            conn.executemany(
                """
                INSERT INTO case_results (
                    run_id, case_id, predicted_category, expected_category,
                    passed, confidence, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        r.case_id,
                        r.predicted_category,
                        r.expected_category,
                        1 if r.passed else 0,
                        r.confidence,
                        r.latency_ms,
                    )
                    for r in summary.results
                ],
            )
            return run_id

    def get_latest_run(self) -> Optional[Tuple[Dict, Dict[str, bool]]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM eval_runs ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            case_rows = conn.execute(
                "SELECT case_id, passed FROM case_results WHERE run_id = ?",
                (row["id"],),
            ).fetchall()
            case_map = {cr["case_id"]: bool(cr["passed"]) for cr in case_rows}
            return dict(row), case_map

    def get_recent_runs(self, limit: int = 20) -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_runs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_case_predictions(self, run_id: int) -> Dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT case_id, predicted_category FROM case_results WHERE run_id = ?",
                (run_id,),
            ).fetchall()
            return {r["case_id"]: r["predicted_category"] for r in rows}

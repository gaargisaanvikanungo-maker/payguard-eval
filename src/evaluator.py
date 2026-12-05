from datetime import datetime, timezone
import html
import json
from pathlib import Path
import time
from typing import Dict, List, Optional
import yaml

from src.classifiers import BaseTicketClassifier, build_classifier
from src.models import (
    EvalConfig,
    EvalRunSummary,
    PredictionResult,
    RegressionDiff,
    TicketCase,
)
from src.storage import EvalDatabase


def load_config(config_path: Path) -> EvalConfig:
    """Load and validate an EvalConfig from a YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return EvalConfig(**data)


def load_golden_dataset(dataset_path: Path) -> List[TicketCase]:
    """Load and validate the golden evaluation dataset."""
    with open(dataset_path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    return [TicketCase(**row) for row in rows]


def _compute_category_accuracy(results: List[PredictionResult]) -> Dict[str, float]:
    buckets: Dict[str, List[bool]] = {}
    for res in results:
        buckets.setdefault(res.expected_category, []).append(res.passed)
    return {
        cat: round(sum(flags) / len(flags), 4)
        for cat, flags in sorted(buckets.items())
    }


def _compute_diff(
    current_accuracy: float,
    results: List[PredictionResult],
    config: EvalConfig,
    db: EvalDatabase,
) -> RegressionDiff:
    previous = db.get_latest_run()
    if previous is None:
        return RegressionDiff(status="PASS")

    prev_run, prev_case_map = previous
    delta_pct = round((current_accuracy - prev_run["overall_accuracy"]) * 100.0, 2)

    regressed: List[PredictionResult] = []
    improved: List[PredictionResult] = []
    for res in results:
        prev_passed = prev_case_map.get(res.case_id)
        if prev_passed is True and not res.passed:
            regressed.append(res)
        elif prev_passed is False and res.passed:
            improved.append(res)

    status = "PASS"
    if delta_pct <= -config.critical_drop_pct:
        status = "FAIL"
    elif delta_pct <= -config.warning_drop_pct:
        status = "WARN"

    recent = db.get_recent_runs(limit=config.drift_window - 1)
    accuracies = [r["overall_accuracy"] for r in recent] + [current_accuracy]
    rolling_avg = sum(accuracies) / len(accuracies)
    drift_warning = (
        len(accuracies) >= config.drift_window
        and rolling_avg < config.drift_min_accuracy
    )
    drift_msg = (
        f"Slow drift detected: {len(accuracies)}-run avg accuracy "
        f"{rolling_avg:.2%} < {config.drift_min_accuracy:.2%}"
        if drift_warning
        else ""
    )

    return RegressionDiff(
        baseline_run_id=prev_run["id"],
        baseline_version=prev_run["version_id"],
        accuracy_delta_pct=delta_pct,
        regressed_cases=regressed,
        improved_cases=improved,
        status=status,
        drift_warning=drift_warning,
        drift_message=drift_msg,
    )


def evaluate_pipeline(
    config: EvalConfig,
    golden_path: Path,
    train_path: Path,
    db: EvalDatabase,
    classifier: Optional[BaseTicketClassifier] = None,
    save_to_db: bool = True,
) -> EvalRunSummary:
    """Run all golden cases, score predictions, detect regressions, and persist."""
    cases = load_golden_dataset(golden_path)
    model = classifier or build_classifier(config, train_path)

    results: List[PredictionResult] = []
    for case in cases:
        t0 = time.perf_counter()
        predicted, confidence = model.predict(case.text)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        results.append(
            PredictionResult(
                case_id=case.id,
                text=case.text,
                difficulty=case.difficulty,
                expected_category=case.expected_category,
                predicted_category=predicted,
                passed=(predicted == case.expected_category),
                confidence=confidence,
                latency_ms=latency_ms,
            )
        )

    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    overall_acc = round(passed_count / total, 4) if total else 0.0

    edge_results = [r for r in results if r.difficulty == "edge"]
    edge_acc = (
        round(sum(1 for r in edge_results if r.passed) / len(edge_results), 4)
        if edge_results
        else overall_acc
    )
    avg_latency = (
        round(sum(r.latency_ms for r in results) / total, 3) if total else 0.0
    )

    diff = _compute_diff(overall_acc, results, config, db)
    summary = EvalRunSummary(
        version_id=config.version_id,
        provider=config.provider,
        model_name=config.model_name,
        timestamp=datetime.now(timezone.utc).isoformat(),
        total_cases=total,
        passed_cases=passed_count,
        overall_accuracy=overall_acc,
        edge_accuracy=edge_acc,
        avg_latency_ms=avg_latency,
        per_category_accuracy=_compute_category_accuracy(results),
        results=results,
        diff=diff,
    )

    if save_to_db:
        summary.run_id = db.save_run(summary)
    return summary


def generate_html_report(summary: EvalRunSummary, output_path: Path) -> Path:
    """Write a self-contained HTML diff report for an evaluation run."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    diff = summary.diff or RegressionDiff()
    regressed_rows = "".join(
        f"<tr><td>{html.escape(r.case_id)}</td>"
        f"<td>{html.escape(r.difficulty)}</td>"
        f"<td>{html.escape(r.text)}</td>"
        f"<td>{html.escape(r.expected_category)}</td>"
        f"<td>{html.escape(r.predicted_category)}</td></tr>"
        for r in diff.regressed_cases
    )
    if not regressed_rows:
        regressed_rows = "<tr><td colspan='5'>No regressions detected.</td></tr>"

    cat_rows = "".join(
        f"<tr><td>{html.escape(cat)}</td><td>{acc:.1%}</td></tr>"
        for cat, acc in summary.per_category_accuracy.items()
    )

    content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>PayGuard Eval Report - {html.escape(summary.version_id)}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #1f2937; }}
    .badge {{ padding: 4px 10px; border-radius: 4px; color: #fff; font-weight: bold; }}
    .PASS {{ background: #16a34a; }}
    .WARN {{ background: #d97706; }}
    .FAIL {{ background: #dc2626; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 16px; }}
    th, td {{ border: 1px solid #d1d5db; padding: 8px; text-align: left; }}
    th {{ background: #f3f4f6; }}
  </style>
</head>
<body>
  <h1>PayGuard Eval Diff Report</h1>
  <p><strong>Version:</strong> {html.escape(summary.version_id)} ({html.escape(summary.model_name)})
     &nbsp; <span class="badge {html.escape(diff.status)}">{html.escape(diff.status)}</span></p>
  <p><strong>Timestamp:</strong> {html.escape(summary.timestamp)}</p>
  <ul>
    <li><strong>Overall Accuracy:</strong> {summary.overall_accuracy:.1%} ({summary.passed_cases}/{summary.total_cases})</li>
    <li><strong>Delta vs Baseline ({html.escape(diff.baseline_version or 'N/A')}):</strong> {diff.accuracy_delta_pct:+.2f}%</li>
    <li><strong>Edge-Case Accuracy:</strong> {summary.edge_accuracy:.1%}</li>
    <li><strong>Avg Latency:</strong> {summary.avg_latency_ms:.3f} ms</li>
  </ul>
  <h2>Per-Category Accuracy</h2>
  <table>
    <tr><th>Category</th><th>Accuracy</th></tr>
    {cat_rows}
  </table>
  <h2>Regressed Cases (Pass -> Fail)</h2>
  <table>
    <tr><th>ID</th><th>Difficulty</th><th>Ticket Text</th><th>Expected</th><th>Predicted</th></tr>
    {regressed_rows}
  </table>
</body>
</html>
"""
    output_path.write_text(content, encoding="utf-8")
    return output_path

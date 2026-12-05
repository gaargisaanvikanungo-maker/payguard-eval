import argparse
from pathlib import Path
import sys

from src.evaluator import evaluate_pipeline, generate_html_report, load_config
from src.storage import EvalDatabase

ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run PayGuard regression evaluation against the golden dataset."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "v1_baseline.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=ROOT / "eval_runs.db",
        help="Path to SQLite database.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "reports" / "latest_diff.html",
        help="Path to output HTML diff report.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    db = EvalDatabase(args.db)
    summary = evaluate_pipeline(
        config=config,
        golden_path=ROOT / "data" / "golden_tickets.json",
        train_path=ROOT / "data" / "train_tickets.json",
        db=db,
        save_to_db=True,
    )
    report_path = generate_html_report(summary, args.report)

    diff = summary.diff
    print(f"=== PayGuard Eval: {summary.version_id} ({summary.model_name}) ===")
    print(f"Accuracy       : {summary.overall_accuracy:.1%} ({summary.passed_cases}/{summary.total_cases})")
    print(f"Edge Accuracy  : {summary.edge_accuracy:.1%}")
    print(f"Avg Latency    : {summary.avg_latency_ms:.3f} ms")
    if diff and diff.baseline_version:
        print(f"Baseline       : {diff.baseline_version} (delta {diff.accuracy_delta_pct:+.2f}%)")
        print(f"Regressions    : {len(diff.regressed_cases)} | Improvements: {len(diff.improved_cases)}")
    if diff and diff.drift_warning:
        print(f"Drift Alert    : {diff.drift_message}")
    print(f"Gate Status    : {diff.status if diff else 'PASS'}")
    print(f"HTML Report    : {report_path}")

    if diff and diff.status == "FAIL":
        print("CI GATE BLOCKED: Critical accuracy regression detected!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

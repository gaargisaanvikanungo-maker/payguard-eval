from pathlib import Path
from typing import Tuple
import pytest

from src.classifiers import BaseTicketClassifier, OpenAITicketClassifier
from src.evaluator import (
    evaluate_pipeline,
    generate_html_report,
    load_config,
    load_golden_dataset,
)
from src.models import EvalConfig
from src.storage import EvalDatabase

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "data" / "golden_tickets.json"
TRAIN_PATH = ROOT / "data" / "train_tickets.json"


class AlwaysSameClassifier(BaseTicketClassifier):
    """Deterministic stub classifier used to test regression and drift logic."""

    def __init__(self, fixed_category: str) -> None:
        self.fixed_category = fixed_category

    def predict(self, text: str) -> Tuple[str, float]:
        return self.fixed_category, 0.99


def test_golden_dataset_and_configs_valid() -> None:
    cases = load_golden_dataset(GOLDEN_PATH)
    assert len(cases) == 30
    assert any(c.difficulty == "edge" for c in cases)

    v1 = load_config(ROOT / "configs" / "v1_baseline.yaml")
    v2 = load_config(ROOT / "configs" / "v2_improved.yaml")
    assert v1.version_id == "v1.0-baseline"
    assert v2.ngram_max == 2


def test_baseline_and_improved_pass_gate(tmp_path: Path) -> None:
    db = EvalDatabase(tmp_path / "test_eval.db")
    v1 = load_config(ROOT / "configs" / "v1_baseline.yaml")
    v2 = load_config(ROOT / "configs" / "v2_improved.yaml")

    s1 = evaluate_pipeline(v1, GOLDEN_PATH, TRAIN_PATH, db, save_to_db=True)
    assert s1.run_id == 1
    assert s1.overall_accuracy >= 0.70
    assert s1.diff is not None and s1.diff.status == "PASS"

    s2 = evaluate_pipeline(v2, GOLDEN_PATH, TRAIN_PATH, db, save_to_db=True)
    assert s2.run_id == 2
    assert s2.diff is not None
    assert s2.diff.status in ("PASS", "WARN")


def test_regression_gate_blocks_critical_drop(tmp_path: Path) -> None:
    db = EvalDatabase(tmp_path / "reg.db")
    cfg = load_config(ROOT / "configs" / "v1_baseline.yaml")

    baseline = evaluate_pipeline(cfg, GOLDEN_PATH, TRAIN_PATH, db, save_to_db=True)
    assert baseline.overall_accuracy >= 0.70

    # Simulate a broken model that predicts only one category (~25% accuracy)
    broken_model = AlwaysSameClassifier("card_declined")
    regressed = evaluate_pipeline(
        cfg,
        GOLDEN_PATH,
        TRAIN_PATH,
        db,
        classifier=broken_model,
        save_to_db=True,
    )
    assert regressed.diff is not None
    assert regressed.diff.status == "FAIL"
    assert regressed.diff.accuracy_delta_pct <= -cfg.critical_drop_pct
    assert len(regressed.diff.regressed_cases) > 0

    report = generate_html_report(regressed, tmp_path / "diff.html")
    html_text = report.read_text(encoding="utf-8")
    assert "FAIL" in html_text
    assert regressed.diff.regressed_cases[0].case_id in html_text


def test_slow_drift_detection(tmp_path: Path) -> None:
    db = EvalDatabase(tmp_path / "drift.db")
    cfg = EvalConfig(
        version_id="v-drift",
        drift_window=4,
        drift_min_accuracy=0.60,
        warning_drop_pct=50.0,
        critical_drop_pct=80.0,
    )
    weak_model = AlwaysSameClassifier("card_declined")

    last_summary = None
    for _ in range(4):
        last_summary = evaluate_pipeline(
            cfg,
            GOLDEN_PATH,
            TRAIN_PATH,
            db,
            classifier=weak_model,
            save_to_db=True,
        )

    assert last_summary is not None
    assert last_summary.diff is not None
    assert last_summary.diff.drift_warning is True
    assert "Slow drift detected" in last_summary.diff.drift_message


def test_openai_provider_requires_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = EvalConfig(version_id="v-llm", provider="openai", model_name="gpt-4o-mini")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAITicketClassifier(cfg)

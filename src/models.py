from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

TicketCategory = Literal[
    "card_declined",
    "fraud_alert",
    "billing_refund",
    "account_access",
]


class TicketCase(BaseModel):
    """Single golden evaluation test case with human-verified ground truth."""

    id: str
    text: str
    expected_category: TicketCategory
    difficulty: Literal["easy", "medium", "edge"] = "easy"
    notes: str = ""


class EvalConfig(BaseModel):
    """Versioned model/prompt configuration read from YAML."""

    version_id: str
    description: str = ""
    provider: Literal["sklearn", "openai"] = "sklearn"
    model_name: str = "tfidf-logreg"
    ngram_max: int = Field(default=1, ge=1, le=3)
    max_features: int = Field(default=500, ge=5)
    regularization_c: float = Field(default=1.0, gt=0)
    system_prompt: Optional[str] = None
    warning_drop_pct: float = Field(default=3.0, ge=0.0)
    critical_drop_pct: float = Field(default=8.0, ge=0.0)
    drift_window: int = Field(default=7, ge=2)
    drift_min_accuracy: float = Field(default=0.75, ge=0.0, le=1.0)


class PredictionResult(BaseModel):
    """Evaluation output for a single golden test case."""

    case_id: str
    text: str
    difficulty: str
    expected_category: str
    predicted_category: str
    passed: bool
    confidence: float
    latency_ms: float


class RegressionDiff(BaseModel):
    """Comparison between current eval run and baseline/previous run."""

    baseline_run_id: Optional[int] = None
    baseline_version: Optional[str] = None
    accuracy_delta_pct: float = 0.0
    regressed_cases: List[PredictionResult] = Field(default_factory=list)
    improved_cases: List[PredictionResult] = Field(default_factory=list)
    status: Literal["PASS", "WARN", "FAIL"] = "PASS"
    drift_warning: bool = False
    drift_message: str = ""


class EvalRunSummary(BaseModel):
    """Summary metrics for one evaluation run."""

    run_id: Optional[int] = None
    version_id: str
    provider: str
    model_name: str
    timestamp: str
    total_cases: int
    passed_cases: int
    overall_accuracy: float
    edge_accuracy: float
    avg_latency_ms: float
    per_category_accuracy: Dict[str, float]
    results: List[PredictionResult]
    diff: Optional[RegressionDiff] = None

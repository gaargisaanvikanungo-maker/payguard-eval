from pathlib import Path
import pandas as pd
import streamlit as st

from src.classifiers import build_classifier
from src.evaluator import evaluate_pipeline, load_config
from src.storage import EvalDatabase

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "eval_runs.db"
GOLDEN_PATH = ROOT / "data" / "golden_tickets.json"
TRAIN_PATH = ROOT / "data" / "train_tickets.json"
CONFIG_DIR = ROOT / "configs"

st.set_page_config(page_title="PayGuard Eval", layout="wide")
st.title("PayGuard Eval — Model & Prompt Regression Gate")

db = EvalDatabase(DB_PATH)
config_files = sorted(CONFIG_DIR.glob("*.yaml"))

col1, col2 = st.columns([2, 1])
with col1:
    selected_cfg = st.selectbox(
        "Select versioned config to evaluate",
        config_files,
        format_func=lambda p: p.name,
    )
with col2:
    st.write("")
    st.write("")
    run_btn = st.button("Run Evaluation & Compare", type="primary")

if run_btn and selected_cfg:
    cfg = load_config(selected_cfg)
    summary = evaluate_pipeline(cfg, GOLDEN_PATH, TRAIN_PATH, db, save_to_db=True)
    diff = summary.diff
    st.success(
        f"Run #{summary.run_id} ({summary.version_id}) finished — "
        f"Accuracy: {summary.overall_accuracy:.1%} | Gate: {diff.status}"
    )
    if diff.regressed_cases:
        st.error(f"{len(diff.regressed_cases)} regressions detected vs {diff.baseline_version}!")
        st.dataframe(
            pd.DataFrame([r.model_dump() for r in diff.regressed_cases])[
                ["case_id", "difficulty", "text", "expected_category", "predicted_category"]
            ],
            use_container_width=True,
        )

st.subheader("Evaluation Run History")
runs = db.get_recent_runs(limit=15)
if runs:
    df = pd.DataFrame(runs)[
        ["id", "version_id", "model_name", "overall_accuracy", "edge_accuracy", "avg_latency_ms", "status", "timestamp"]
    ]
    st.dataframe(df, use_container_width=True)
    st.line_chart(df.sort_values("id").set_index("id")["overall_accuracy"])
else:
    st.info("No runs recorded yet. Click 'Run Evaluation & Compare' above.")

st.subheader("Test a Live Payment Support Ticket")
sample_text = st.text_input(
    "Ticket text",
    value="I see an unauthorized 500 dollar charge on my card, please freeze it",
)
if sample_text and selected_cfg:
    cfg = load_config(selected_cfg)
    clf = build_classifier(cfg, TRAIN_PATH)
    pred, conf = clf.predict(sample_text)
    st.write(f"**Predicted Category:** `{pred}` &nbsp;|&nbsp; **Confidence:** `{conf:.1%}`")

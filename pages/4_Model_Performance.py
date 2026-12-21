"""Page 4 - Model comparison and final test results (read from the saved JSON files, nothing is retrained)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from src import config as cfg
from src import loaders

try:
    st.set_page_config(page_title="Model Performance", layout="wide")
except st.errors.StreamlitAPIException:
    pass

metrics = loaders.load_json(str(cfg.METRICS_PATH))
test = loaders.load_json(str(cfg.TEST_METRICS_PATH))

st.title("📈 Model Performance")
c1, c2 = st.columns(2)
c1.metric("Selected model", metrics["selected_model"])
c2.metric("Decision threshold", metrics["threshold"])
st.write("Chosen as the **simplest** model whose tuned ROC-AUC is within 0.005 of the best. "
         "The differences between the three models are small.")

st.subheader("1. Model comparison (5-fold cross-validation on the training data)")
rows = []
for name, r in metrics["models"].items():
    for version in ("default", "tuned"):
        m = r[version]
        rows.append({"model": name, "version": version, "accuracy": m["accuracy"], "precision": m["precision"],
                     "recall": m["recall"], "F1": m["f1"], "ROC-AUC": m["roc_auc"], "PR-AUC": m["pr_auc"],
                     "train time (s)": m["train_time_sec"]})
st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, width="stretch")

st.write("**Confusion matrices (cross-validation, tuned models, threshold 0.5)**")
tabs = st.tabs(list(metrics["models"]))
for tab, (name, r) in zip(tabs, metrics["models"].items()):
    with tab:
        (tn, fp), (fn, tp) = r["cv_confusion_matrix"]
        st.dataframe(pd.DataFrame([[tn, fp], [fn, tp]], index=["actually stayed", "actually churned"],
                                  columns=["predicted stays", "predicted churns"]))
        st.caption("Best parameters: " + str(r["best_params"]))

st.image(str(cfg.FIGURES_DIR / "model_01_default_vs_tuned.png"), width=500)

st.subheader("2. Final test result (evaluated once)")
st.caption(f"Test set: {test['n_customers']:,} customers, {test['n_churners']} churners. Never used for choosing anything.")
t = test["metrics"]
cols = st.columns(5)
for col, (label, key) in zip(cols, [("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"), ("Recall", "recall"),
                                    ("Precision", "precision"), ("Accuracy", "accuracy")]):
    col.metric(label, f"{t[key]:.3f}")
(tn, fp), (fn, tp) = test["confusion_matrix"]
st.write(f"Confusion matrix: {tp} churners found, {fn} missed, {fp} false alarms, {tn} correctly left alone.")
st.write(f"Always answering 'stays' would give {(1 - test['churn_rate']) * 100:.1f}% accuracy, so accuracy alone is a weak measure here.")
st.image(str(cfg.FIGURES_DIR / "eval_test_overview.png"))

st.warning(f"**Reliability:** the average score on the test set is {test['mean_score']} but only {test['churn_rate']} of "
           "customers really churned. The scores are **not calibrated probabilities**; use them to rank customers.")
st.subheader("3. Where the model fails")
st.write("It misses most churners on one-year and two-year contracts and in the 49-72 month tenure group (they look safe in the data), "
         "and it flags about half of the month-to-month customers who actually stayed. Details are in notebook 04.")

"""Page 2 - Enter one customer, get a churn risk score."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from src import config as cfg
from src import loaders
from src.validation import allowed_values, check_customer

try:
    st.set_page_config(page_title="Customer Prediction", layout="wide")
except st.errors.StreamlitAPIException:
    pass

train = loaders.load_train()
allowed = allowed_values(train)
pipe = loaders.load_pipeline()
threshold = loaders.load_json(str(cfg.METRICS_PATH))["threshold"]
default = {c: train[c].mode()[0] for c in cfg.CAT_COLS}          # most common value as the starting point
default.update({c: float(train[c].median()) for c in cfg.NUM_COLS})
default["TotalCharges"] = round(int(default["tenure"]) * default["MonthlyCharges"], 2)   # consistent starting values

st.title("🔮 Customer Prediction")
st.caption("Fill in the customer details. The result is a churn **risk score** (not a probability) used to rank customers.")


def pick(col, label=None):
    options = allowed[col]
    return st.selectbox(label or col, options, index=options.index(default[col]))


rec = {}
c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("Demographics")
    for col in ["gender", "SeniorCitizen", "Partner", "Dependents"]:
        rec[col] = pick(col)
with c2:
    st.subheader("Services")
    for col in ["PhoneService", "MultipleLines", "InternetService"] + cfg.ADDON_COLS:
        rec[col] = pick(col)
with c3:
    st.subheader("Account and billing")
    for col in ["Contract", "PaperlessBilling", "PaymentMethod"]:
        rec[col] = pick(col)
    rec["tenure"] = st.number_input("tenure (months)", int(allowed["tenure"][0]), int(allowed["tenure"][1]), value=int(default["tenure"]), step=1)
    rec["MonthlyCharges"] = st.number_input("MonthlyCharges ($)", *allowed["MonthlyCharges"], value=default["MonthlyCharges"])
    rec["TotalCharges"] = st.number_input("TotalCharges ($)", *allowed["TotalCharges"], value=default["TotalCharges"])

if st.button("Calculate risk score", type="primary"):
    errors, warnings = check_customer(rec, allowed)
    for e in errors:
        st.error(e)
    for w in warnings:
        st.warning(w)
    if not errors:
        row = pd.DataFrame([rec])[cfg.FEATURE_COLS]
        score = float(pipe.predict_proba(row)[0, 1])
        tier = loaders.risk_tier(score, threshold)
        st.session_state["customer"] = row                         # page 3 explains this customer
        st.metric("Churn risk score", f"{score:.2f}")
        st.progress(min(score, 1.0))
        message = {"Low": st.success, "Medium": st.warning, "High": st.error}[tier]
        message(f"**{tier} risk.** " + ("Flag for retention outreach." if score >= threshold else "Below the decision threshold."))
        st.caption(f"Tiers: Low < 0.30, Medium from 0.30 to the threshold ({threshold}), High at or above the threshold. "
                   "Open **Explainability** to see why.")

"""Page 3 - Why did the model give this score? (SHAP)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import shap
import streamlit as st

from src import config as cfg
from src import loaders

try:
    st.set_page_config(page_title="Explainability", layout="wide")
except st.errors.StreamlitAPIException:
    pass

st.title("🔍 Explainability")
st.info("SHAP shows how the **model** reached a score. It does not show what *causes* churn, and it does not prove that "
        "changing a feature would keep the customer.")

st.subheader("Global: what matters most overall")
g1, g2 = st.columns(2)
g1.image(str(cfg.FIGURES_DIR / "eval_shap_global_bar.png"))
g2.image(str(cfg.FIGURES_DIR / "eval_shap_beeswarm.png"))
st.caption("Billing columns (MonthlyCharges, TotalCharges) overlap with the service columns and with tenure, so read them "
           "together with those, not one by one.")

st.subheader("Local: this customer")
if "customer" in st.session_state:
    row = st.session_state["customer"]
    st.write("Customer from the **Customer Prediction** page.")
else:
    train = loaders.load_train()
    idx = st.selectbox("No customer entered yet. Pick a training customer:", list(range(20)), format_func=lambda i: f"customer #{i}")
    row = train[cfg.FEATURE_COLS].iloc[[idx]]

values = loaders.explain(row)
st.metric("Churn risk score", f"{loaders.load_pipeline().predict_proba(row)[0, 1]:.2f}")

def label(name, value):
    """Readable name: one-hot columns like 'Contract_Month-to-month' become 'Contract = Month-to-month'."""
    base, _, level = name.partition("_")
    if level and base in cfg.CAT_COLS:
        return f"{base} {'=' if value > 0.5 else '!='} {level}"
    return name

order = sorted(range(len(values.values[0])), key=lambda i: -abs(values.values[0][i]))[:3]
for i in order:
    effect = "raises" if values.values[0][i] > 0 else "lowers"
    st.write(f"- **{label(values.feature_names[i], values.data[0][i])}** {effect} the risk score")

shap.plots.waterfall(values[0], max_display=10, show=False)
st.pyplot(plt.gcf())
plt.close("all")
st.caption("Red bars push the score up, blue bars push it down (log-odds scale).")

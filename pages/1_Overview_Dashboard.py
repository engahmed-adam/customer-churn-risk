"""Page 1 - Overview dashboard: KPIs, charts, key patterns, sidebar filters (descriptive only)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import plotly.express as px
import pandas as pd
import streamlit as st

from src import config as cfg
from src import loaders

try:
    st.set_page_config(page_title="Overview", layout="wide")
except st.errors.StreamlitAPIException:
    pass

data = loaders.load_clean()          # all customers; used for description only, nothing is trained on it
data["tenure_group"] = pd.cut(data["tenure"], cfg.TENURE_BINS, labels=cfg.TENURE_LABELS)
data["Outcome"] = data["Churn"].map({0: "Stayed", 1: "Churned"})

# ---- sidebar filters
st.sidebar.header("Filters")
contracts = st.sidebar.multiselect("Contract", sorted(data["Contract"].unique()), default=sorted(data["Contract"].unique()))
internet = st.sidebar.multiselect("Internet service", sorted(data["InternetService"].unique()), default=sorted(data["InternetService"].unique()))
groups = st.sidebar.multiselect("Tenure group", cfg.TENURE_LABELS, default=cfg.TENURE_LABELS)
df = data[data["Contract"].isin(contracts) & data["InternetService"].isin(internet) & data["tenure_group"].isin(groups)]

st.title("📊 Overview Dashboard")
st.caption("'Churned' = the customer left in the last month. Patterns below are associations, not causes.")
if df.empty:
    st.warning("No customers match these filters. Select at least one value in each filter.")
    st.stop()

# ---- KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total customers", f"{len(df):,}")
k2.metric("Churn rate", f"{df['Churn'].mean() * 100:.1f}%")
k3.metric("Average tenure", f"{df['tenure'].mean():.1f} months")
k4.metric("Average monthly charges", f"${df['MonthlyCharges'].mean():.2f}")

# ---- charts
def churn_bar(col, title):
    g = df.groupby(col, observed=True)["Churn"].mean().mul(100).reset_index()
    fig = px.bar(g, x=col, y="Churn", text=g["Churn"].round(1), title=title, labels={"Churn": "churn rate (%)"})
    fig.update_traces(marker_color="#e4572e")
    return fig

c1, c2, c3 = st.columns(3)
c1.plotly_chart(churn_bar("Contract", "Churn rate by contract"), width="stretch")
c2.plotly_chart(churn_bar("InternetService", "Churn rate by internet service"), width="stretch")
c3.plotly_chart(churn_bar("PaymentMethod", "Churn rate by payment method"), width="stretch")

colors = {"Stayed": "#5b8db8", "Churned": "#e4572e"}
d1, d2 = st.columns(2)
d1.plotly_chart(px.histogram(df, x="tenure", color="Outcome", barmode="overlay", opacity=0.65,
                             color_discrete_map=colors, title="Tenure distribution"), width="stretch")
d2.plotly_chart(px.box(df, x="Outcome", y="MonthlyCharges", color="Outcome", color_discrete_map=colors,
                       title="Monthly charges: stayed vs churned"), width="stretch")

# ---- key patterns (computed from the filtered data)
st.subheader("Key patterns in the current selection")

def extremes(col):
    g = df.groupby(col, observed=True)["Churn"].agg(["mean", "size"])
    g = g[g["size"] >= 30]                          # ignore tiny groups
    if len(g) < 2:
        return None
    hi, lo = g["mean"].idxmax(), g["mean"].idxmin()
    return f"**{col}:** `{hi}` churns at **{g.loc[hi, 'mean'] * 100:.1f}%** vs **{g.loc[lo, 'mean'] * 100:.1f}%** for `{lo}`."

patterns = [extremes("Contract"), extremes("tenure_group"), extremes("InternetService"), extremes("PaymentMethod")]
patterns = [p for p in patterns if p]
if patterns:
    for p in patterns:
        st.markdown("- " + p)
else:
    st.info("Too few customers per group to show patterns. Widen the filters.")

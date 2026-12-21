"""Customer Churn Risk app - entry point. Run from the project root:  streamlit run app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from src import config as cfg
from src import loaders

st.set_page_config(page_title="Customer Churn Risk", page_icon="📉", layout="wide")


def home():
    st.title("📉 Customer Churn Risk")
    st.write("Estimate how likely a telecom customer is to leave, see **why**, and check **how good** the model is. "
             "Data: IBM Telco Customer Churn sample (Kaggle).")
    st.info("The app shows a **churn risk score** used to rank customers. It is **not a probability**, it does not say "
            "*when* a customer will leave, and it does not show that a retention offer will work.")
    metrics = loaders.load_json(str(cfg.METRICS_PATH))
    c1, c2 = st.columns(2)
    c1.metric("Selected model", metrics["selected_model"])
    c2.metric("Decision threshold", metrics["threshold"])
    st.write("**Pages:** Overview Dashboard · Customer Prediction · Explainability · Model Performance (use the sidebar).")


pages = [st.Page(home, title="Home", icon="🏠", default=True),
         st.Page("pages/1_Overview_Dashboard.py", title="Overview Dashboard", icon="📊"),
         st.Page("pages/2_Customer_Prediction.py", title="Customer Prediction", icon="🔮"),
         st.Page("pages/3_Explainability.py", title="Explainability", icon="🔍"),
         st.Page("pages/4_Model_Performance.py", title="Model Performance", icon="📈")]
st.navigation(pages).run()

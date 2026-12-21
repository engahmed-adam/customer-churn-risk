"""Small helpers used by the Streamlit app: load files once (cached), score, explain."""
import json

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src import config as cfg


@st.cache_resource
def load_pipeline():
    return joblib.load(cfg.PIPELINE_PATH)


@st.cache_data
def load_json(path):
    return json.loads(open(path, encoding="utf-8").read())


@st.cache_data
def load_train():
    return pd.read_csv(cfg.TRAIN_CSV)


@st.cache_data
def load_clean():
    return pd.read_csv(cfg.CLEAN_CSV)


def risk_tier(score, threshold):
    """Low / Medium / High with fixed, documented cut-offs: below 0.30, below the threshold, at or above it."""
    if score < 0.30:
        return "Low"
    return "Medium" if score < threshold else "High"


def _dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


@st.cache_resource
def load_explainer():
    """SHAP explainer built from 300 training customers (the same recipe as notebook 04)."""
    pipe = load_pipeline()
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    sample = load_train()[cfg.FEATURE_COLS].sample(300, random_state=cfg.RANDOM_STATE)
    background = _dense(prep.transform(sample))
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    return shap.Explainer(model, shap.maskers.Independent(background, max_samples=300), feature_names=names)


def explain(rows):
    """SHAP values for a DataFrame of raw customer rows."""
    prep = load_pipeline().named_steps["prep"]
    return load_explainer()(_dense(prep.transform(rows[cfg.FEATURE_COLS])))

"""Feature handling shared by the notebooks (and the saved pipeline).

The saved pipeline contains only standard scikit-learn objects, so joblib can load it anywhere.
"""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ADDON_COLS, CAT_COLS, NUM_COLS


def make_preprocessor():
    """Scale numbers, one-hot encode categories (unknown categories are ignored, not errors)."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])


def add_n_addons(df):
    """Optional extra feature (tested in notebook 03): number of internet add-on services."""
    df = df.copy()
    df["n_addons"] = (df[ADDON_COLS] == "Yes").sum(axis=1)
    return df

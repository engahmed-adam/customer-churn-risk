"""Check one customer record before it is scored. Returns (errors, warnings) as lists of text."""
import pandas as pd

from src import config as cfg


def allowed_values(train: pd.DataFrame) -> dict:
    """Allowed categories and numeric ranges, taken from the training data."""
    info = {c: sorted(train[c].unique().tolist()) for c in cfg.CAT_COLS}
    info.update({c: (float(train[c].min()), float(train[c].max())) for c in cfg.NUM_COLS})
    return info


def check_customer(rec: dict, allowed: dict):
    errors, warnings = [], []
    for col in cfg.FEATURE_COLS:                      # missing values
        if rec.get(col) is None or rec.get(col) == "":
            errors.append(f"{col} is missing.")
    if errors:
        return errors, warnings
    for col in cfg.NUM_COLS:                          # numeric ranges
        low, high = allowed[col]
        if not low <= rec[col] <= high:
            errors.append(f"{col} must be between {low:g} and {high:g} (got {rec[col]:g}).")
    for col in cfg.CAT_COLS:                          # unknown categories
        if rec[col] not in allowed[col]:
            errors.append(f"{col}: '{rec[col]}' is not a known value ({', '.join(allowed[col])}).")
    if errors:
        return errors, warnings
    # logical consistency
    if rec["PhoneService"] == "No" and rec["MultipleLines"] == "Yes":
        errors.append("MultipleLines cannot be 'Yes' when PhoneService is 'No'.")
    if rec["InternetService"] == "No":
        bad = [c for c in cfg.ADDON_COLS if rec[c] == "Yes"]
        if bad:
            errors.append("These services need internet, but InternetService is 'No': " + ", ".join(bad) + ".")
    # soft warning: TotalCharges should be about tenure x MonthlyCharges
    expected = rec["tenure"] * rec["MonthlyCharges"]
    if abs(rec["TotalCharges"] - expected) > 0.25 * max(expected, 1):
        warnings.append(f"TotalCharges ({rec['TotalCharges']:.0f}) is far from tenure x MonthlyCharges ({expected:.0f}). "
                        "This can happen if the price changed, but please check it.")
    return errors, warnings

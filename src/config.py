"""Shared settings: file paths and column lists. Everything imports from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# files
RAW_CSV = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CLEAN_CSV = ROOT / "data" / "processed" / "telco_clean.csv"
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
TEST_CSV = ROOT / "data" / "processed" / "test.csv"      # opened ONCE, in notebook 04
PIPELINE_PATH = ROOT / "models" / "churn_pipeline.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"          # training / cross-validation results only
TEST_METRICS_PATH = ROOT / "models" / "test_metrics.json"  # final one-time test results
FIGURES_DIR = ROOT / "reports" / "figures"

# settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "Churn"          # 1 = left in the last month
ID_COL = "customerID"     # identifier, never a feature

# columns (as they appear in train.csv)
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT_COLS = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
            "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
FEATURE_COLS = NUM_COLS + CAT_COLS
ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

# used by the dashboard
TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12 m", "13-24 m", "25-48 m", "49-72 m"]

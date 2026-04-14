"""
Central configuration for the Fraud Detection System.
All paths, hyperparameters, and constants live here.
"""
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR   = BASE_DIR / "logs"

RAW_DATA_PATH   = DATA_DIR / "PS_20174392719_1491204439457_log.csv"
PROCESSED_PATH  = DATA_DIR / "processed.parquet"
MODEL_PATH      = MODELS_DIR / "lgbm_fraud.pkl"
SCALER_PATH     = MODELS_DIR / "scaler.pkl"
ENCODER_PATH    = MODELS_DIR / "encoder.pkl"
METRICS_PATH    = MODELS_DIR / "metrics.json"

# ── Feature lists ─────────────────────────────────────────────────────────────
CATEGORICAL_FEATURES = ["type"]

NUMERIC_FEATURES = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "step",
]

ENGINEERED_FEATURES = [
    "balance_diff_orig",
    "balance_diff_dest",
    "error_balance_orig",
    "error_balance_dest",
    "amount_to_orig_ratio",
    "amount_to_dest_ratio",
    "orig_balance_zero",
    "dest_balance_zero",
    "is_transfer_or_cashout",
    "hour_of_day",
    "day_of_week",
]

TARGET = "isFraud"

ALL_FEATURES = NUMERIC_FEATURES + ENGINEERED_FEATURES  # encoder adds type_* columns

# ── Model hyperparameters ─────────────────────────────────────────────────────
LGBM_PARAMS = {
    "objective":        "binary",
    "metric":           ["binary_logloss", "auc"],
    "boosting_type":    "gbdt",
    "n_estimators":     1000,
    "learning_rate":    0.05,
    "num_leaves":       63,
    "max_depth":        -1,
    "min_child_samples": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq":     5,
    "reg_alpha":        0.1,
    "reg_lambda":       0.1,
    "random_state":     42,
    "n_jobs":           -1,
    "verbose":          -1,
}

EARLY_STOPPING_ROUNDS = 50
VALIDATION_SIZE       = 0.20
RANDOM_STATE          = 42

# ── Decision threshold (tuned for recall/precision trade-off) ─────────────────
DECISION_THRESHOLD = 0.5

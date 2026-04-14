"""
End-to-end training pipeline.

Run:
    python -m src.train
"""
import json
import logging
import pickle
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import (
    DECISION_THRESHOLD,
    EARLY_STOPPING_ROUNDS,
    LGBM_PARAMS,
    LOGS_DIR,
    MODEL_PATH,
    MODELS_DIR,
    PROCESSED_PATH,
    RANDOM_STATE,
)
from src.data_loader import load_raw_data
from src.evaluate import evaluate, find_best_threshold
from src.feature_engineering import engineer_features
from src.preprocessor import (
    build_feature_matrix,
    fit_scaler,
    save_feature_columns,
    split_data,
)

# ── Logging setup ─────────────────────────────────────────────────────────────
LOGS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "train.log", mode="w"),
    ],
)
logger = logging.getLogger(__name__)


def compute_scale_pos_weight(y_train: pd.Series) -> float:
    """LightGBM scale_pos_weight = n_negative / n_positive."""
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    ratio = n_neg / max(n_pos, 1)
    logger.info("scale_pos_weight = %.2f  (neg=%d, pos=%d)", ratio, n_neg, n_pos)
    return float(ratio)


def train() -> None:
    """Full training pipeline: load → engineer → split → train → evaluate → save."""

    # 1 ── Load ─────────────────────────────────────────────────────────────────
    df = load_raw_data()

    # 2 ── Feature engineering ──────────────────────────────────────────────────
    df = engineer_features(df)

    # 3 ── Build X, y ───────────────────────────────────────────────────────────
    X, y = build_feature_matrix(df)

    # 4 ── Train / validation split ─────────────────────────────────────────────
    X_train, X_val, y_train, y_val = split_data(X, y)

    # 5 ── Persist feature column order for inference ───────────────────────────
    save_feature_columns(list(X_train.columns))

    # 6 ── Class-imbalance handling via scale_pos_weight ───────────────────────
    params = LGBM_PARAMS.copy()
    params["scale_pos_weight"] = compute_scale_pos_weight(y_train)

    # 7 ── Train LightGBM with early stopping ───────────────────────────────────
    logger.info("Training LightGBM model …")
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(stopping_rounds=EARLY_STOPPING_ROUNDS, verbose=False),
            lgb.log_evaluation(period=100),
        ],
    )
    logger.info("Best iteration: %d", model.best_iteration_)

    # 8 ── Find optimal decision threshold ─────────────────────────────────────
    val_proba = model.predict_proba(X_val)[:, 1]
    best_threshold = find_best_threshold(y_val.values, val_proba, metric="f1")

    # 9 ── Evaluate ─────────────────────────────────────────────────────────────
    logger.info("Evaluating on validation set …")
    metrics = evaluate(y_val.values, val_proba, threshold=best_threshold)

    # Persist threshold alongside metrics
    metrics["best_threshold"] = best_threshold
    import json as _json
    from src.config import METRICS_PATH
    with open(METRICS_PATH, "w") as f:
        _json.dump(metrics, f, indent=2)

    # 10 ── Save model ──────────────────────────────────────────────────────────
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    logger.info("Model saved to %s", MODEL_PATH)

    # 11 ── Feature importance (top-20) ────────────────────────────────────────
    importance = pd.Series(
        model.feature_importances_,
        index=X_train.columns,
    ).sort_values(ascending=False)
    logger.info("Top-20 feature importances:\n%s", importance.head(20).to_string())
    importance.to_csv(MODELS_DIR / "feature_importance.csv")

    logger.info("Training pipeline complete ✓")


if __name__ == "__main__":
    train()

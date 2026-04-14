"""
Inference utilities used by both the FastAPI backend and Streamlit dashboard.
"""
import json
import logging
import pickle
from typing import Dict, Any

import numpy as np
import pandas as pd

from src.config import ENCODER_PATH, METRICS_PATH, MODEL_PATH
from src.feature_engineering import engineer_features

logger = logging.getLogger(__name__)

# ── Module-level singletons (lazy-loaded once per process) ────────────────────
_model        = None
_feature_cols = None
_threshold    = None


def _load_artifacts() -> None:
    """Load model and feature columns into module-level singletons."""
    global _model, _feature_cols, _threshold

    if _model is None:
        logger.info("Loading model from %s", MODEL_PATH)
        with open(MODEL_PATH, "rb") as f:
            _model = pickle.load(f)

    if _feature_cols is None:
        logger.info("Loading feature columns from %s", ENCODER_PATH)
        with open(ENCODER_PATH, "rb") as f:
            _feature_cols = pickle.load(f)

    if _threshold is None:
        try:
            with open(METRICS_PATH, "r") as f:
                metrics = json.load(f)
            _threshold = metrics.get("best_threshold", 0.5)
        except FileNotFoundError:
            _threshold = 0.5
        logger.info("Decision threshold: %.4f", _threshold)


def preprocess_single(transaction: Dict[str, Any]) -> pd.DataFrame:
    """
    Convert a raw transaction dict into a model-ready feature DataFrame.

    Parameters
    ----------
    transaction : dict
        Keys must match PaySim schema:
        step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig,
        nameDest, oldbalanceDest, newbalanceDest

    Returns
    -------
    pd.DataFrame : single row with all model features
    """
    _load_artifacts()

    df = pd.DataFrame([transaction])

    # Engineer features (same pipeline as training)
    df = engineer_features(df)

    # One-hot encode 'type'
    type_dummies = pd.get_dummies(df["type"], prefix="type", dtype=np.int8)
    df = pd.concat([df, type_dummies], axis=1)

    # Align columns to training feature set (fill missing with 0)
    df = df.reindex(columns=_feature_cols, fill_value=0).astype(np.float32)

    return df


def predict_transaction(transaction: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run inference on a single transaction.

    Returns
    -------
    dict with keys:
        - fraud_probability (float)
        - is_fraud (bool)
        - threshold (float)
        - risk_level (str)
    """
    _load_artifacts()

    X = preprocess_single(transaction)
    proba = float(_model.predict_proba(X)[0, 1])
    is_fraud = proba >= _threshold

    if proba < 0.3:
        risk_level = "LOW"
    elif proba < 0.6:
        risk_level = "MEDIUM"
    elif proba < 0.85:
        risk_level = "HIGH"
    else:
        risk_level = "CRITICAL"

    return {
        "fraud_probability": round(proba, 6),
        "is_fraud":          bool(is_fraud),
        "threshold":         _threshold,
        "risk_level":        risk_level,
    }


def get_loaded_threshold() -> float:
    _load_artifacts()
    return _threshold

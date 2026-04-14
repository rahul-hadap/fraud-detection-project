"""
Preprocessing pipeline: encoding, scaling, and train/validation splitting.
Fitted transformers are persisted to disk so the API can reuse them.
"""
import logging
import pickle
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    ENCODER_PATH,
    ENGINEERED_FEATURES,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    SCALER_PATH,
    TARGET,
    VALIDATION_SIZE,
)

logger = logging.getLogger(__name__)


def build_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Encode categoricals, return (X, y) where X has all model features.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe after feature engineering.

    Returns
    -------
    X : pd.DataFrame
    y : pd.Series
    """
    df = df.copy()

    # One-hot encode transaction type
    type_dummies = pd.get_dummies(df["type"], prefix="type", dtype=np.int8)
    df = pd.concat([df, type_dummies], axis=1)

    feature_cols = NUMERIC_FEATURES + ENGINEERED_FEATURES + list(type_dummies.columns)
    X = df[feature_cols].astype(np.float32)
    y = df[TARGET].astype(np.int8)

    logger.info("Feature matrix shape: %s | Fraud rate: %.4f%%",
                X.shape, y.mean() * 100)
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train / validation split."""
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    logger.info(
        "Split → train: %d | val: %d | train fraud: %.4f%% | val fraud: %.4f%%",
        len(X_train), len(X_val),
        y_train.mean() * 100,
        y_val.mean() * 100,
    )
    return X_train, X_val, y_train, y_val


def fit_scaler(X_train: pd.DataFrame) -> StandardScaler:
    """Fit StandardScaler on training data and save it."""
    scaler = StandardScaler()
    scaler.fit(X_train)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    logger.info("Scaler saved to %s", SCALER_PATH)
    return scaler


def load_scaler() -> StandardScaler:
    with open(SCALER_PATH, "rb") as f:
        return pickle.load(f)


def save_feature_columns(columns: list) -> None:
    """Persist the ordered feature column list for inference."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ENCODER_PATH, "wb") as f:
        pickle.dump(columns, f)
    logger.info("Feature columns saved to %s", ENCODER_PATH)


def load_feature_columns() -> list:
    with open(ENCODER_PATH, "rb") as f:
        return pickle.load(f)

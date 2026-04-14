"""
Data loading utilities.
Handles CSV ingestion and basic integrity checks.
"""
import logging
from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_PATH

logger = logging.getLogger(__name__)


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """
    Load the PaySim CSV dataset.

    Parameters
    ----------
    path : Path
        Location of the raw CSV file.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with original column names.
    """
    logger.info("Loading raw data from %s", path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Download it from https://www.kaggle.com/datasets/ealaxi/paysim1\n"
            "and place the CSV in the data/ directory."
        )

    df = pd.read_csv(path, low_memory=False)
    logger.info("Loaded %d rows × %d columns", len(df), len(df.columns))

    _validate_schema(df)
    return df


def _validate_schema(df: pd.DataFrame) -> None:
    """Raise if expected columns are missing."""
    required = {
        "step", "type", "amount",
        "nameOrig", "oldbalanceOrg", "newbalanceOrig",
        "nameDest", "oldbalanceDest", "newbalanceDest",
        "isFraud", "isFlaggedFraud",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    fraud_rate = df["isFraud"].mean() * 100
    logger.info(
        "Class distribution — Fraud: %.4f%% | Legit: %.4f%%",
        fraud_rate,
        100 - fraud_rate,
    )

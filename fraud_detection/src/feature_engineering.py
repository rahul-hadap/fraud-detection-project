"""
Feature engineering for the PaySim fraud detection dataset.
All transformations are deterministic (no fitted state needed).
"""
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Transaction types where fraud is most common
FRAUD_PRONE_TYPES = {"TRANSFER", "CASH_OUT"}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add domain-specific engineered features to the dataframe.

    Parameters
    ----------
    df : pd.DataFrame
        Raw or lightly cleaned dataframe with original PaySim columns.

    Returns
    -------
    pd.DataFrame
        Dataframe with additional feature columns appended.
    """
    df = df.copy()
    logger.info("Engineering features for %d rows …", len(df))

    # ── Balance-based features ────────────────────────────────────────────────
    # How much did the sender's balance change?
    df["balance_diff_orig"] = df["oldbalanceOrg"] - df["newbalanceOrig"]

    # How much did the receiver's balance change?
    df["balance_diff_dest"] = df["newbalanceDest"] - df["oldbalanceDest"]

    # Accounting error for sender (should be ~0 in legit transactions)
    df["error_balance_orig"] = (
        df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    )

    # Accounting error for receiver
    df["error_balance_dest"] = (
        df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    )

    # ── Ratio features ────────────────────────────────────────────────────────
    # Amount relative to sender's original balance
    df["amount_to_orig_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1e-9)

    # Amount relative to receiver's balance before transaction
    df["amount_to_dest_ratio"] = df["amount"] / (df["oldbalanceDest"] + 1e-9)

    # ── Zero-balance flags ────────────────────────────────────────────────────
    df["orig_balance_zero"] = (df["oldbalanceOrg"] == 0).astype(np.int8)
    df["dest_balance_zero"] = (df["oldbalanceDest"] == 0).astype(np.int8)

    # ── Transaction-type flag ─────────────────────────────────────────────────
    df["is_transfer_or_cashout"] = (
        df["type"].isin(FRAUD_PRONE_TYPES)
    ).astype(np.int8)

    # ── Time-based features ───────────────────────────────────────────────────
    # PaySim 'step' = 1 hour; derive hour-of-day and day-of-week
    df["hour_of_day"] = df["step"] % 24
    df["day_of_week"] = (df["step"] // 24) % 7

    logger.info("Feature engineering complete. Total columns: %d", len(df.columns))
    return df

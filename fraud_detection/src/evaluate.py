"""
Model evaluation utilities.
Computes and logs all required metrics; saves results to JSON.
"""
import json
import logging
from pathlib import Path
from typing import Dict, Any

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import METRICS_PATH, MODELS_DIR

logger = logging.getLogger(__name__)


def evaluate(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
    save_plots: bool = True,
) -> Dict[str, Any]:
    """
    Compute full suite of binary classification metrics.

    Parameters
    ----------
    y_true        : Ground-truth labels (0 / 1)
    y_pred_proba  : Predicted probabilities for class 1
    threshold     : Decision threshold
    save_plots    : Whether to save ROC / PR curve plots

    Returns
    -------
    dict with all metric values
    """
    y_pred = (y_pred_proba >= threshold).astype(int)

    precision  = precision_score(y_true, y_pred, zero_division=0)
    recall     = recall_score(y_true, y_pred, zero_division=0)
    f1         = f1_score(y_true, y_pred, zero_division=0)
    roc_auc    = roc_auc_score(y_true, y_pred_proba)
    pr_auc     = average_precision_score(y_true, y_pred_proba)
    cm         = confusion_matrix(y_true, y_pred).tolist()

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    metrics: Dict[str, Any] = {
        "threshold":  threshold,
        "precision":  round(precision, 6),
        "recall":     round(recall, 6),
        "f1_score":   round(f1, 6),
        "roc_auc":    round(roc_auc, 6),
        "pr_auc":     round(pr_auc, 6),
        "confusion_matrix": cm,
        "true_negatives":   int(tn),
        "false_positives":  int(fp),
        "false_negatives":  int(fn),
        "true_positives":   int(tp),
    }

    logger.info("─" * 60)
    logger.info("Evaluation Metrics")
    logger.info("─" * 60)
    for k, v in metrics.items():
        if k != "confusion_matrix":
            logger.info("  %-25s %s", k, v)
    logger.info("─" * 60)
    logger.info("\n%s", classification_report(y_true, y_pred,
                                              target_names=["Legit", "Fraud"]))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Metrics saved to %s", METRICS_PATH)

    if save_plots:
        _plot_roc_curve(y_true, y_pred_proba)
        _plot_pr_curve(y_true, y_pred_proba)
        _plot_confusion_matrix(cm)

    return metrics


def _plot_roc_curve(y_true: np.ndarray, y_prob: np.ndarray) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, lw=2, label=f"ROC-AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)
    logger.info("ROC curve saved.")


def _plot_pr_curve(y_true: np.ndarray, y_prob: np.ndarray) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, lw=2, label=f"PR-AUC = {pr_auc:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "pr_curve.png", dpi=150)
    plt.close(fig)
    logger.info("PR curve saved.")


def _plot_confusion_matrix(cm: list) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    labels = ["Legit", "Fraud"]
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]),
                    ha="center", va="center",
                    color="white" if cm[i][j] > cm[0][0] // 2 else "black",
                    fontsize=14)
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    logger.info("Confusion matrix saved.")


def find_best_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    metric: str = "f1",
) -> float:
    """
    Sweep thresholds to find the one that maximises the given metric.

    Parameters
    ----------
    metric : str
        'f1', 'precision', or 'recall'

    Returns
    -------
    float : best threshold
    """
    thresholds = np.linspace(0.01, 0.99, 200)
    best_thresh, best_score = 0.5, -1.0

    for t in thresholds:
        y_pred = (y_pred_proba >= t).astype(int)
        if metric == "f1":
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == "precision":
            score = precision_score(y_true, y_pred, zero_division=0)
        else:
            score = recall_score(y_true, y_pred, zero_division=0)

        if score > best_score:
            best_score = score
            best_thresh = t

    logger.info("Best threshold for %s=%.4f → threshold=%.4f",
                metric, best_score, best_thresh)
    return float(best_thresh)

"""Metric definitions shared by every model, so all numbers are computed one way."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def tune_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Return the probability cut-off that maximises hate-class F1 (predict hate
    when ``prob >= threshold``). Ties go to the higher, stricter threshold."""
    order = np.argsort(-prob, kind="stable")
    sorted_prob, sorted_y = prob[order], y_true[order]
    true_pos = np.cumsum(sorted_y)
    predicted_pos = np.arange(1, len(sorted_y) + 1)
    f1 = 2 * true_pos / (predicted_pos + sorted_y.sum())
    # A cut can only sit after the last of a run of equal probabilities.
    is_cut = np.append(sorted_prob[1:] != sorted_prob[:-1], True)
    best = np.flatnonzero(is_cut)[np.argmax(f1[is_cut])]
    return float(sorted_prob[best])


def binary_report(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, pred, labels=[0, 1], average=None, zero_division=0
    )
    return {
        "n": len(y_true),
        "n_hate": int(np.sum(y_true)),
        "macro_f1": float(np.mean(f1)),
        "hate_precision": float(precision[1]),
        "hate_recall": float(recall[1]),
        "hate_f1": float(f1[1]),
        "accuracy": float(np.mean(pred == y_true)),
        "confusion": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def sliced_reports(df: pd.DataFrame, threshold: float, by: str) -> dict[str, dict]:
    """Per-group reports for a frame with ``label`` and ``prob`` columns."""
    return {
        str(group): binary_report(part["label"].to_numpy(), part["prob"].to_numpy(), threshold)
        for group, part in df.groupby(by, sort=True)
    }

"""Metric definitions shared by every model, so all numbers are computed one way."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

# Macro-F1 differences smaller than this are noise on an 11,000-row validation split.
TIE_TOLERANCE = 0.002
# The one published description of tune_threshold; every report copies this text.
THRESHOLD_RULE = (
    "One global threshold per model, chosen on the validation split: the best macro-F1, and "
    f"among cut-offs within {TIE_TOLERANCE} of the best, the highest one (fewest normal "
    "comments flagged)."
)


def tune_threshold(
    y_true: np.ndarray, prob: np.ndarray, tie_tolerance: float = TIE_TOLERANCE
) -> float:
    """The rule for every model's decision threshold (predict hate when ``prob >= threshold``):
    the best macro-F1 on validation, and among cut-offs within ``tie_tolerance`` of the best,
    the highest one, so fewer normal comments are flagged when it costs nothing measurable."""
    order = np.argsort(-prob, kind="stable")
    sorted_prob, sorted_y = prob[order], y_true[order]
    n, n_hate = len(sorted_y), sorted_y.sum()
    predicted_pos = np.arange(1, n + 1)
    true_pos = np.cumsum(sorted_y)
    true_neg = (n - n_hate) - (predicted_pos - true_pos)
    hate_f1 = 2 * true_pos / (predicted_pos + n_hate)
    normal_f1 = 2 * true_neg / np.maximum((n - predicted_pos) + (n - n_hate), 1)
    macro = (hate_f1 + normal_f1) / 2
    # A cut can only sit after the last of a run of equal probabilities.
    cuts = np.flatnonzero(np.append(sorted_prob[1:] != sorted_prob[:-1], True))
    near_best = cuts[macro[cuts] >= macro[cuts].max() - tie_tolerance]
    return float(sorted_prob[near_best.min()])  # fewest predicted positives = highest cut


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


# Written down before any v3 training: the one number used for model choice, tuning and early
# stopping, so a large group cannot hide a weak one.
SELECTION_RULE = (
    "The plain average of macro-F1 over the language groups in the validation split (English, "
    "Hindi, Marathi, Bengali and, from v3 on, Hindi or Urdu in English letters), each at a 0.5 "
    "cut-off during training and at the model's own threshold afterwards."
)


def selection_score(
    y_true: np.ndarray, prob: np.ndarray, groups: np.ndarray, threshold: float = 0.5
) -> float:
    """Mean macro-F1 over groups (see SELECTION_RULE)."""
    scores = [
        binary_report(y_true[groups == g], prob[groups == g], threshold)["macro_f1"]
        for g in np.unique(groups)
    ]
    return float(np.mean(scores))

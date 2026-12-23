import numpy as np
import pandas as pd
import pytest
from indic_hate_ml.metrics import binary_report, sliced_reports, tune_threshold


def test_tune_threshold_maximises_hate_f1() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.35, 0.3, 0.8, 0.9])
    # Predicting hate at >= 0.3 gives TP=3, FP=1 (F1 0.857); >= 0.8 gives TP=2 (F1 0.8).
    assert tune_threshold(y, p) == pytest.approx(0.3)


def test_tune_threshold_prefers_the_higher_threshold_on_ties() -> None:
    y = np.array([1, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.7, 0.6])
    # >= 0.9: P=1 R=0.5 F1=0.667; >= 0.6: P=0.5 R=1 F1=0.667 (tie, keep the stricter one).
    assert tune_threshold(y, p) == pytest.approx(0.9)


def test_binary_report_matches_hand_computed_values() -> None:
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.7, 0.2, 0.6, 0.1, 0.1, 0.3, 0.2])
    report = binary_report(y, p, threshold=0.5)
    # TP=2 FN=1 FP=1 TN=4
    assert report["confusion"] == [[4, 1], [1, 2]]
    assert report["hate_precision"] == pytest.approx(2 / 3)
    assert report["hate_recall"] == pytest.approx(2 / 3)
    assert report["hate_f1"] == pytest.approx(2 / 3)
    assert report["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert report["accuracy"] == pytest.approx(6 / 8)
    assert report["n"] == 8
    assert report["n_hate"] == 3


def test_binary_report_handles_a_slice_without_positive_predictions() -> None:
    report = binary_report(np.array([0, 1]), np.array([0.1, 0.2]), threshold=0.5)
    assert report["hate_precision"] == 0.0
    assert report["hate_f1"] == 0.0


def test_sliced_reports_groups_by_column() -> None:
    df = pd.DataFrame(
        {
            "label": [1, 0, 1, 0],
            "prob": [0.9, 0.1, 0.4, 0.6],
            "language": ["en", "en", "hi", "hi"],
        }
    )
    reports = sliced_reports(df, threshold=0.5, by="language")
    assert reports["en"]["macro_f1"] == pytest.approx(1.0)
    assert reports["hi"]["macro_f1"] == pytest.approx(0.0)

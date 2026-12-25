import numpy as np
import pandas as pd
import pytest
from indic_hate_ml.metrics import binary_report, sliced_reports, tune_threshold


def _brute_force_macro_f1(y: np.ndarray, p: np.ndarray) -> dict[float, float]:
    return {t: binary_report(y, p, t)["macro_f1"] for t in np.unique(p)}


def test_tune_threshold_maximises_validation_macro_f1() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = np.clip(y * 0.3 + rng.random(400) * 0.7, 0, 1).round(3)
    scores = _brute_force_macro_f1(y, p)
    chosen = tune_threshold(y, p, tie_tolerance=0.0)
    assert scores[chosen] == pytest.approx(max(scores.values()))


def test_near_ties_go_to_the_higher_threshold() -> None:
    # Fewer normal comments flagged is preferred when macro-F1 is within the tolerance.
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    p = np.clip(y * 0.35 + rng.random(2000) * 0.65, 0, 1).round(4)
    scores = _brute_force_macro_f1(y, p)
    best = max(scores.values())
    chosen = tune_threshold(y, p, tie_tolerance=0.002)
    near = [t for t, f in scores.items() if f >= best - 0.002]
    assert chosen == pytest.approx(max(near))
    assert chosen >= tune_threshold(y, p, tie_tolerance=0.0)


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

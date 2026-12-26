import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")  # needs the train extra; skipped in CI
pytest.importorskip("transformers")

from indic_hate_ml.predict_saved import val_scores

# "en" is perfect and "hi" all wrong: macro-F1 over the rows is 0.75, the language average 0.5
VAL = pd.DataFrame({"label": [1, 0, 1, 0, 1, 0, 1, 0], "language": ["en"] * 6 + ["hi"] * 2})
PROB = np.array([0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.1, 0.9])


def test_a_run_is_compared_by_the_score_its_own_training_recorded() -> None:
    assert val_scores({"best_val_selection_at_0.5": 0.4}, VAL, PROB) == pytest.approx((0.5, 0.4))
    assert val_scores({"best_val_macro_f1_at_0.5": 0.7}, VAL, PROB) == pytest.approx((0.75, 0.7))

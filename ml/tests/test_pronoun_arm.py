import numpy as np
import pandas as pd
from indic_hate_ml.pronoun_arm import compare


def _runs(
    normal_flag: float, hate_flag: float, probe: pd.DataFrame, val: pd.DataFrame
) -> list[dict]:
    rng = np.random.default_rng(int(normal_flag * 100))
    out = []
    for _ in range(3):

        def probs(df):
            p = np.where(df["label"] == 1, hate_flag, normal_flag)
            return (rng.random(len(df)) < p).astype(float)

        out.append({"probe": probs(probe), "val": probs(val), "t": 0.5})
    return out


def test_fewer_normal_flags_without_losing_recall_passes_and_losing_recall_fails():
    probe = pd.DataFrame({"label": [0] * 150 + [1] * 150})
    val = pd.DataFrame({"label": [0] * 88 + [1] * 156})
    base = _runs(0.30, 0.90, probe, val)
    assert compare(base, _runs(0.05, 0.90, probe, val), probe, val)["passes_1_to_3"]
    assert not compare(base, _runs(0.05, 0.50, probe, val), probe, val)["passes_1_to_3"]

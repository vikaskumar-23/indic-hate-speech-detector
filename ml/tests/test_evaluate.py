from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from indic_hate_ml import evaluate, predictions
from indic_hate_ml.metrics import tune_threshold


def test_threshold_comes_from_validation_not_test(tmp_path: Path, monkeypatch) -> None:
    rng = np.random.default_rng(0)
    processed, preds = tmp_path / "processed", tmp_path / "preds"
    monkeypatch.setattr(predictions, "PROCESSED_DIR", processed)
    monkeypatch.setattr(predictions, "PREDICTIONS_DIR", preds)
    frames = {}
    for split in ("val", "test"):
        n = 400
        df = pd.DataFrame(
            {
                "id": [f"{split}{i}" for i in range(n)],
                "text": "t",
                "label": rng.integers(0, 2, n),
                "language": rng.choice(["en", "hi"], n),
                "source": "s",
                "script": "Latin",
                "near_dup": False,
            }
        )
        (processed / "v2").mkdir(parents=True, exist_ok=True)
        df.to_parquet(processed / "v2" / f"{split}.parquet")
        # Validation and test reward different cut-offs.
        shift = 0.3 if split == "val" else -0.3
        frames[split] = df[["id"]].assign(
            prob=np.clip(df["label"] * 0.4 + rng.random(n) * 0.6 + shift * (1 - df["label"]), 0, 1)
        )
    predictions.save_predictions("toy-v2", {"model": "toy", "data_version": "v2"}, frames)

    result, _ = evaluate.evaluate_run("toy-v2")

    val = pd.read_parquet(processed / "v2" / "val.parquet").merge(frames["val"], on="id")
    expected = tune_threshold(val["label"].to_numpy(), val["prob"].to_numpy())
    assert result["threshold"] == pytest.approx(expected, abs=1e-6)
    test = pd.read_parquet(processed / "v2" / "test.parquet").merge(frames["test"], on="id")
    assert result["threshold"] != pytest.approx(
        tune_threshold(test["label"].to_numpy(), test["prob"].to_numpy()), abs=1e-6
    )

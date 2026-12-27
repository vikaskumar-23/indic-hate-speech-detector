from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from indic_hate_ml import evaluate, predictions
from indic_hate_ml.metrics import tune_threshold
from indic_text import clean_text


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


def test_a_fold_run_without_test_predictions_is_skipped(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(predictions, "PREDICTIONS_DIR", tmp_path)
    scores = pd.DataFrame({"id": ["a"], "prob": [0.5]})
    predictions.save_predictions("full", {}, {"val": scores, "test": scores})
    predictions.save_predictions("oof-muril-v3-f0", {}, {"val": scores, "oof": scores})
    assert evaluate.runs_with_test_predictions() == ["full"]
    assert "oof-muril-v3-f0: skipped" in capsys.readouterr().out


def test_the_v3_test_files_are_cleaned_like_the_training_texts(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "data" / "v3").mkdir(parents=True)
    monkeypatch.setattr(predictions, "ML_DIR", tmp_path)
    pd.DataFrame({"id": ["a"], "text": ["@someone  so   nice https://x.co/1"]}).to_csv(
        tmp_path / "data" / "v3" / "everyday_test.csv", index=False
    )
    cleaned = predictions.load_test_file("everyday_test")["text"].tolist()
    assert cleaned == [clean_text("@someone  so   nice https://x.co/1")]
    assert cleaned != ["@someone  so   nice https://x.co/1"]

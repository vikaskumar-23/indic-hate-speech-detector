"""Re-score saved fine-tuned models without retraining.

    uv run python -m indic_hate_ml.predict_saved muril-v1 muril-v2 xlmr-v2

Rewrites each run's prediction files in split order, keeping its metadata, and fails
if the recomputed validation score does not reproduce the one the Trainer
recorded during training. Used to repair predictions saved before the ordering fix.
"""

import argparse
import json

import numpy as np
import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from indic_hate_ml.gpu_lock import gpu_lock
from indic_hate_ml.metrics import binary_report, selection_score
from indic_hate_ml.paths import MODELS_DIR, PREDICTIONS_DIR
from indic_hate_ml.predictions import eval_splits, save_predictions
from indic_hate_ml.train import check_against_trainer, split_probabilities


def val_scores(meta: dict, val: pd.DataFrame, prob: np.ndarray) -> tuple[float, float]:
    """(recomputed, recorded) validation score at 0.5, by the measure the run was selected with:
    macro-F1 over all rows for the first runs, the average over the languages since then."""
    labels = val["label"].to_numpy()
    if "best_val_selection_at_0.5" in meta:
        recomputed = selection_score(labels, prob, val["language"].to_numpy())
        return recomputed, meta["best_val_selection_at_0.5"]
    return binary_report(labels, prob, 0.5)["macro_f1"], meta["best_val_macro_f1_at_0.5"]


def rescore(run: str) -> None:
    meta = json.loads((PREDICTIONS_DIR / run / "meta.json").read_text("utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(MODELS_DIR / run)
    model = AutoModelForSequenceClassification.from_pretrained(MODELS_DIR / run, use_kernels=False)
    frames = eval_splits(meta["data_version"])
    max_len = meta["params"]["max_len"]
    with gpu_lock():
        model.to("cuda").eval()
        probs = {
            name: split_probabilities(model, tokenizer, df, max_len) for name, df in frames.items()
        }
    recomputed, recorded = val_scores(meta, frames["val"], probs["val"]["prob"].to_numpy())
    check_against_trainer(recomputed, recorded)
    save_predictions(run, meta, probs)
    print(f"{run}: validation score at 0.5 = {recomputed:.4f} (Trainer: {recorded:.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+")
    for run in parser.parse_args().runs:
        rescore(run)


if __name__ == "__main__":
    main()

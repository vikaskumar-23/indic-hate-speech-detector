"""Character n-gram TF-IDF + logistic regression baseline.

    uv run python -m indic_hate_ml.baseline_tfidf --data v2

Character n-grams need no tokenizer and work the same for every script. The
regularisation strength C is picked on validation macro-F1 at a 0.5 cut-off;
the decision threshold itself is tuned later in ``evaluate.py`` like every model.

The fitted vectorizer and model are saved as one scikit-learn pipeline in
``ml/artifacts/models/tfidf-<data>/`` with the validation threshold (decision 5), so the API can
serve the baseline before any transformer exists (rebuild guide, steps 05 and 06).
"""

import argparse
import json
import time

import joblib
import mlflow
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from indic_hate_ml.metrics import binary_report, tune_threshold
from indic_hate_ml.paths import MODELS_DIR
from indic_hate_ml.predictions import eval_splits, load_split, save_predictions
from indic_hate_ml.tracking import setup_mlflow

C_GRID = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def run(data: str) -> None:
    name = f"tfidf-{data}"
    frames = {"train": load_split(data, "train"), **eval_splits(data)}
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=2,
        max_features=500_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    started = time.monotonic()
    features = {"train": vectorizer.fit_transform(frames["train"]["text"])}
    features |= {s: vectorizer.transform(df["text"]) for s, df in frames.items() if s != "train"}
    y_train, y_val = frames["train"]["label"].to_numpy(), frames["val"]["label"].to_numpy()
    setup_mlflow()
    with mlflow.start_run(run_name=name) as active_run:
        mlflow.log_params(
            {"model": "tfidf_char_wb_2_5+logreg", "data_version": data, "c_grid": str(C_GRID)}
        )
        best_score, best_model = -1.0, None
        for c in C_GRID:
            model = LogisticRegression(C=c, max_iter=2000, solver="liblinear")
            model.fit(features["train"], y_train)
            score = binary_report(y_val, model.predict_proba(features["val"])[:, 1], 0.5)
            mlflow.log_metric("val_macro_f1_at_0.5", score["macro_f1"], step=int(c * 10))
            if score["macro_f1"] > best_score:
                best_score, best_model, best_c = score["macro_f1"], model, c
        probs = {
            split: frames[split][["id"]].assign(
                prob=best_model.predict_proba(features[split])[:, 1]
            )
            for split in frames
            if split != "train"
        }
        seconds = time.monotonic() - started
        mlflow.log_params({"best_c": best_c, "n_features": len(vectorizer.vocabulary_)})
        mlflow.log_metric("train_seconds", seconds)
        save_predictions(
            name,
            {
                "run": name,
                "kind": "tfidf",
                "model": "TF-IDF (char 2-5) + logistic regression",
                "data_version": data,
                "mlflow_run_id": active_run.info.run_id,
                "best_val_macro_f1_at_0.5": best_score,
                "train_seconds": round(seconds),
                "params": {"C": best_c, "n_features": len(vectorizer.vocabulary_)},
            },
            probs,
        )
    out = MODELS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(make_pipeline(vectorizer, best_model), out / "pipeline.joblib", compress=3)
    threshold = tune_threshold(y_val, probs["val"]["prob"].to_numpy())
    meta = {"version": name, "threshold": round(float(threshold), 6)}
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
    print(f"{name}: best C={best_c} val macro-F1 at 0.5 = {best_score:.4f}; saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", choices=["v1", "v2"], required=True)
    run(parser.parse_args().data)


if __name__ == "__main__":
    main()

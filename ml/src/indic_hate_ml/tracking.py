"""Local MLflow tracking (SQLite metadata + file artifacts under ``ml/mlruns``).

Browse runs with:
    uv run mlflow ui --backend-store-uri sqlite:///ml/mlruns/mlflow.db --port 5002
"""

import os

import mlflow

from indic_hate_ml.paths import MLRUNS_DIR

EXPERIMENT = "indic-hate-speech"


def setup_mlflow() -> None:
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{(MLRUNS_DIR / 'mlflow.db').as_posix()}"
    # The Transformers MLflow callback reads the URI from the environment.
    os.environ["MLFLOW_TRACKING_URI"] = uri
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(MLRUNS_DIR / "artifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)

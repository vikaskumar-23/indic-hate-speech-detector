"""The classifier behind the API. Until step 09 it is the TF-IDF baseline from step 04, loaded
from its saved scikit-learn pipeline. Step 09 puts MuRIL behind the same ``Classifier``
interface as an 8-bit ONNX model, and nothing that calls it changes.

The pipeline file is a pickle: load only a file you made yourself.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import joblib


class Classifier(Protocol):
    version: str
    threshold: float

    def predict_proba(self, texts: Sequence[str]) -> list[float]:
        """P(hate) for each already-cleaned text, in the order given."""
        ...


class TfidfClassifier:
    def __init__(self, model_dir: Path) -> None:
        meta = json.loads((model_dir / "model_meta.json").read_text("utf-8"))
        self.version: str = meta["version"]
        self.threshold: float = meta["threshold"]
        self.pipeline = joblib.load(model_dir / "pipeline.joblib")

    def predict_proba(self, texts: Sequence[str]) -> list[float]:
        return self.pipeline.predict_proba(list(texts))[:, 1].tolist()

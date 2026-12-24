from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from app import model as model_module
from app.model import OnnxClassifier

REPO = Path(__file__).resolve().parents[2]
BUNDLE = REPO / "ml" / "artifacts" / "serving"


@dataclass
class FakeEncoding:
    ids: list[int]
    attention_mask: list[int] = field(default_factory=lambda: [1])
    type_ids: list[int] = field(default_factory=lambda: [0])


class FakeTokenizer:
    def encode_batch(self, texts: list[str]) -> list[FakeEncoding]:
        return [FakeEncoding(ids=[len(text)]) for text in texts]


class FakeSession:
    def run(self, _outputs: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        length = feeds["input_ids"][:, 0].astype(float)
        return [np.stack([np.zeros_like(length), length / 10], axis=1)]


def test_predict_proba_returns_results_in_input_order(monkeypatch) -> None:
    monkeypatch.setattr(model_module, "BATCH_SIZE", 2)
    classifier = OnnxClassifier.__new__(OnnxClassifier)
    classifier.tokenizer, classifier.session = FakeTokenizer(), FakeSession()
    classifier.input_names = {"input_ids", "attention_mask"}
    texts = ["aaaaa", "a", "aaa", "aaaaaaa", "aa"]
    probs = classifier.predict_proba(texts)
    expected = [1 / (1 + np.exp(-len(t) / 10)) for t in texts]
    assert probs == pytest.approx(expected, rel=1e-5)


@pytest.mark.skipif(not (BUNDLE / "model.onnx").exists(), reason="serving bundle not built")
def test_serving_bundle_matches_export_time_probabilities() -> None:
    import json

    import pandas as pd

    meta = json.loads((BUNDLE / "model_meta.json").read_text())
    run = meta["version"].split("-int8-")[0]
    parity = (
        Path(__file__).resolve().parents[2] / "ml/artifacts/onnx" / run / "parity_probs.parquet"
    )
    test = pd.read_parquet(
        Path(__file__).resolve().parents[2] / "ml/data/processed/v2/test.parquet"
    )
    expected = pd.read_parquet(parity).set_index("id")["onnx_int8"]
    sample = test.head(200)
    probs = OnnxClassifier(BUNDLE).predict_proba(sample["text"].tolist())
    assert probs == pytest.approx(expected.loc[sample["id"]].to_numpy(), abs=1e-4)


@pytest.mark.skipif(not (BUNDLE / "model.onnx").exists(), reason="serving bundle not built")
def test_a_comments_score_does_not_depend_on_its_batch() -> None:
    import pandas as pd

    texts = pd.read_parquet(REPO / "ml/data/processed/v2/test.parquet")["text"].head(64).tolist()
    classifier = OnnxClassifier(BUNDLE)
    batched = classifier.predict_proba(texts)
    alone = [classifier.predict_proba([text])[0] for text in texts]
    assert batched == pytest.approx(alone, abs=1e-4)

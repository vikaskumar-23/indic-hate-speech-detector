import json
from pathlib import Path

import joblib
from app.model import TfidfClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def _saved_model(tmp_path: Path) -> Path:
    texts = [
        "i hate you",
        "you are vermin",
        "hate hate hate",
        "nice day",
        "great match",
        "lovely song",
    ]
    pipeline = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)), LogisticRegression()
    )
    pipeline.fit(texts, [1, 1, 1, 0, 0, 0])
    joblib.dump(pipeline, tmp_path / "pipeline.joblib")
    (tmp_path / "model_meta.json").write_text(
        json.dumps({"version": "tfidf-test", "threshold": 0.55})
    )
    return tmp_path


def test_tfidf_classifier_reads_its_version_and_threshold(tmp_path: Path) -> None:
    model = TfidfClassifier(_saved_model(tmp_path))
    assert (model.version, model.threshold) == ("tfidf-test", 0.55)


def test_tfidf_classifier_keeps_the_order_of_its_input(tmp_path: Path) -> None:
    model = TfidfClassifier(_saved_model(tmp_path))
    texts = ["nice day", "i hate you", "lovely song", "you are vermin"]
    probs = model.predict_proba(texts)
    assert len(probs) == len(texts)
    assert probs[1] > probs[0]
    assert probs[3] > probs[2]

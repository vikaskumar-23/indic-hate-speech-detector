"""Turning raw comments into predictions, used by the predict and examples routes."""

import threading
from collections.abc import Sequence

from indic_text import clean_text, detect_script, has_letters

from app.errors import ApiError
from app.model import Classifier
from app.schemas import Prediction

# Two concurrent inferences, each on ONNX_THREADS threads, keep a 2-vCPU host responsive.
INFERENCE_SLOTS = 2
SLOT_WAIT_SECONDS = 30.0
_slots = threading.BoundedSemaphore(INFERENCE_SLOTS)


def _predict(texts: list[str], classifier: Classifier) -> list[float]:
    if not _slots.acquire(timeout=SLOT_WAIT_SECONDS):
        raise ApiError("SERVER_BUSY")
    try:
        return classifier.predict_proba(texts)
    finally:
        _slots.release()


def classify(texts: Sequence[str], classifier: Classifier) -> list[Prediction]:
    """Clean with the same function used in training, score, then apply the
    validation-tuned threshold. Text with no letters is not scored at all."""
    cleaned = [clean_text(text) for text in texts]
    judge = [i for i, clean in enumerate(cleaned) if has_letters(clean)]
    scores = _predict([cleaned[i] for i in judge], classifier) if judge else []
    probs: list[float | None] = [None] * len(texts)
    for i, prob in zip(judge, scores, strict=True):
        probs[i] = prob
    results = []
    for text, clean, prob in zip(texts, cleaned, probs, strict=True):
        if prob is None:
            results.append(
                Prediction(
                    text=text,
                    label="no_text",
                    confidence=None,
                    hate_probability=None,
                    script=detect_script(clean),
                )
            )
            continue
        is_hate = prob >= classifier.threshold
        results.append(
            Prediction(
                text=text,
                label="hate" if is_hate else "not_hate",
                confidence=round(prob if is_hate else 1 - prob, 4),
                hate_probability=round(prob, 4),
                script=detect_script(clean),
            )
        )
    return results

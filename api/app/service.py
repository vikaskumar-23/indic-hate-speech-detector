"""Turning raw comments into predictions, shared by the predict and YouTube routes."""

import threading
import time
from collections import Counter
from collections.abc import Sequence

from indic_text import clean_text, detect_script, has_letters

from app.errors import ApiError
from app.model import Classifier
from app.schemas import Prediction, ScanSummary, YouTubeResponse
from app.youtube import VideoComments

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


def scan_response(
    video: VideoComments,
    classifier: Classifier,
    fetch_ms: int,
    time_budget_s: float = float("inf"),
    chunk_size: int = 100,
) -> YouTubeResponse:
    """Score in chunks and stop at the time budget, answering with the comments scored so far."""
    started = time.perf_counter()
    predictions: list[Prediction] = []
    comments = video.comments
    for start in range(0, len(comments), chunk_size):
        if time.perf_counter() - started > time_budget_s:
            break
        predictions += classify(comments[start : start + chunk_size], classifier)
    stopped_early = len(predictions) < len(comments)
    inference_ms = round((time.perf_counter() - started) * 1000)
    hate_count = sum(p.label == "hate" for p in predictions)
    total = len(predictions)
    no_text = sum(p.label == "no_text" for p in predictions)
    scored = total - no_text
    return YouTubeResponse(
        video_id=video.video_id,
        title=video.title,
        summary=ScanSummary(
            total=total,
            no_text_count=no_text,
            hate_count=hate_count,
            hate_pct=round(100 * hate_count / scored, 1) if scored else 0.0,
            by_script=dict(Counter(p.script for p in predictions)),
            fetch_ms=fetch_ms,
            inference_ms=inference_ms,
        ),
        comments=predictions,
        model_version=classifier.version,
        threshold=classifier.threshold,
        stopped_early=stopped_early,
    )

"""Turning raw comments into predictions, shared by the predict and YouTube routes."""

import threading
import time
from collections import Counter, deque
from collections.abc import Sequence

from indic_text import clean_text, detect_script, has_letters

from app.errors import ApiError
from app.model import LATIN_THRESHOLDS, Classifier
from app.schemas import Prediction, ScanSummary, YouTubeResponse
from app.youtube import VideoComments

# Two concurrent inferences, each on ONNX_THREADS threads, keep a 2-vCPU host responsive.
INFERENCE_SLOTS = 2
SLOT_WAIT_SECONDS = 30.0
# A slot is held for one batch, so this sets how long a text check waits behind running scans.
# Live on 1 vCPU, 100 comments took 21 s as one batch; as batches of 10 the longest took 4 s.
SLOT_BATCH = 10


class FairSlots:
    """A semaphore that serves waiters in the order they came. With threading.Semaphore a scan that
    frees its slot takes it back at once, and everybody else waits until the whole scan is done."""

    def __init__(self, slots: int) -> None:
        self._free = slots
        self._queue: deque[object] = deque()
        self._changed = threading.Condition()

    def acquire(self, timeout: float | None = None) -> bool:
        ticket = object()
        with self._changed:
            self._queue.append(ticket)
            try:
                got = self._changed.wait_for(
                    lambda: self._free > 0 and self._queue[0] is ticket, timeout
                )
                self._free -= got
                return got
            finally:
                self._queue.remove(ticket)
                self._changed.notify_all()

    def release(self) -> None:
        with self._changed:
            self._free += 1
            self._changed.notify_all()


_slots = FairSlots(INFERENCE_SLOTS)


def _predict(texts: list[str], classifier: Classifier, deadline: float) -> list[float]:
    # Shortest first, so a batch pads less; the scores go back in input order.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    probs = [0.0] * len(texts)
    for start in range(0, len(texts), SLOT_BATCH):
        batch = order[start : start + SLOT_BATCH]
        left = deadline - time.perf_counter()
        if left <= 0 or not _slots.acquire(timeout=min(SLOT_WAIT_SECONDS, left)):
            raise ApiError("SERVER_BUSY")
        try:
            scores = classifier.predict_proba([texts[i] for i in batch])
        finally:
            _slots.release()
        for i, score in zip(batch, scores, strict=True):
            probs[i] = score
    return probs


def classify(
    texts: Sequence[str], classifier: Classifier, deadline: float = float("inf")
) -> list[Prediction]:
    """Clean with the same function used in training, score, then apply the
    validation-tuned cut-off for its script. Text with no letters is not scored at all.
    Raises SERVER_BUSY when no slot frees up in time or `deadline` (perf_counter) passes."""
    cleaned = [clean_text(text) for text in texts]
    judge = [i for i, clean in enumerate(cleaned) if has_letters(clean)]
    scores = _predict([cleaned[i] for i in judge], classifier, deadline) if judge else []
    probs: list[float | None] = [None] * len(texts)
    for i, prob in zip(judge, scores, strict=True):
        probs[i] = prob
    results = []
    latin_threshold = LATIN_THRESHOLDS.get(classifier.version, classifier.threshold)
    for text, clean, prob in zip(texts, cleaned, probs, strict=True):
        script = detect_script(clean)
        if prob is None:
            results.append(
                Prediction(
                    text=text,
                    label="no_text",
                    confidence=None,
                    hate_probability=None,
                    threshold=None,
                    script=script,
                )
            )
            continue
        threshold = latin_threshold if script == "Latin" else classifier.threshold
        is_hate = prob >= threshold
        results.append(
            Prediction(
                text=text,
                label="hate" if is_hate else "not_hate",
                confidence=round(prob if is_hate else 1 - prob, 4),
                hate_probability=round(prob, 4),
                threshold=threshold,
                script=script,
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
    """Score in chunks and stop at the time budget, or when the server is too busy to go on,
    answering with the chunks scored so far."""
    started = time.perf_counter()
    predictions: list[Prediction] = []
    comments = video.comments
    for start in range(0, len(comments), chunk_size):
        try:
            predictions += classify(
                comments[start : start + chunk_size], classifier, started + time_budget_s
            )
        except ApiError:
            if not predictions:
                raise
            break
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

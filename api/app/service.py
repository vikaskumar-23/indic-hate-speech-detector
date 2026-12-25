"""Turning raw comments into predictions, used by the predict and examples routes."""

import threading
from collections import deque
from collections.abc import Sequence

from indic_text import clean_text, detect_script, has_letters

from app.errors import ApiError
from app.model import Classifier
from app.schemas import Prediction

# Two concurrent inferences, each on ONNX_THREADS threads, keep a 2-vCPU host responsive.
INFERENCE_SLOTS = 2
SLOT_WAIT_SECONDS = 30.0
# A slot is held for one batch, so this sets how long a request waits behind the others.
SLOT_BATCH = 10


class FairSlots:
    """A semaphore that serves waiters in the order they came. With threading.Semaphore a
    request that frees its slot takes it back at once for its next batch, and everybody else
    waits until the whole request is done."""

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


def _predict(texts: list[str], classifier: Classifier) -> list[float]:
    # Shortest first, so a batch pads less; the scores go back in input order.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    probs = [0.0] * len(texts)
    for start in range(0, len(texts), SLOT_BATCH):
        batch = order[start : start + SLOT_BATCH]
        if not _slots.acquire(timeout=SLOT_WAIT_SECONDS):
            raise ApiError("SERVER_BUSY")
        try:
            scores = classifier.predict_proba([texts[i] for i in batch])
        finally:
            _slots.release()
        for i, score in zip(batch, scores, strict=True):
            probs[i] = score
    return probs


def classify(texts: Sequence[str], classifier: Classifier) -> list[Prediction]:
    """Clean with the same function used in training, score, then apply the
    validation-tuned threshold. Text with no letters is not scored at all.
    Raises SERVER_BUSY when no slot frees up in time."""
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
                    threshold=None,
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
                threshold=classifier.threshold,
                script=detect_script(clean),
            )
        )
    return results

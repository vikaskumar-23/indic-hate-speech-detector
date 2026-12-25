"""Requests share two inference slots: nobody waits for somebody else's whole list."""

import threading
import time

from app import service
from app.service import classify

from tests.support import StubClassifier


class Recorder(StubClassifier):
    """Notes whose comments are scored, in the order in which the batches start."""

    def __init__(self) -> None:
        self.log: list[str] = []

    def predict_proba(self, texts):
        self.log.append(texts[0].split()[0])
        time.sleep(0.03)
        return super().predict_proba(texts)


def test_a_text_check_waits_for_one_batch_not_for_a_whole_list() -> None:
    model = Recorder()
    lists = [[f"{owner} comment"] * 100 for owner in ("first", "second")]
    others = [threading.Thread(target=classify, args=(texts, model)) for texts in lists]
    for other in others:
        other.start()
    while len(model.log) < 2:
        time.sleep(0.001)
    before = len(model.log)
    classify(["text check"], model)
    waited_for = model.log.index("text") - before
    for other in others:
        other.join()
    assert waited_for <= 2, model.log


def test_a_slot_goes_to_whoever_asked_first() -> None:
    slots, order = service.FairSlots(1), []

    def wait_in_line(name: str) -> None:
        assert slots.acquire(5)
        order.append(name)
        slots.release()

    slots.acquire()
    waiters = [threading.Thread(target=wait_in_line, args=(name,)) for name in ("a", "b", "c")]
    for place, waiter in enumerate(waiters, start=1):
        waiter.start()
        while len(slots._queue) < place:
            time.sleep(0.001)
    slots.release()
    assert slots.acquire(5)  # asks again at once, like a long list does, and goes to the back
    order.append("again")
    for waiter in waiters:
        waiter.join()
    assert order == ["a", "b", "c", "again"]


def test_a_waiter_that_gives_up_does_not_block_the_line() -> None:
    slots = service.FairSlots(1)
    slots.acquire()
    assert slots.acquire(0.01) is False
    slots.release()
    assert slots.acquire(0.01) is True


def test_answers_keep_the_order_of_the_texts() -> None:
    # Batches are scored shortest first.
    texts = [("hate " if i % 3 == 0 else "fine ") * (30 - i) for i in range(30)]
    labels = [p.label for p in classify(texts, StubClassifier())]
    assert labels == ["hate" if i % 3 == 0 else "not_hate" for i in range(30)]

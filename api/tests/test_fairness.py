"""Requests share two inference slots: nobody waits for a whole scan, and nothing scored is lost."""

import threading
import time

import pytest
from app import service
from app.errors import ApiError
from app.service import classify, scan_response
from app.youtube import VideoComments

from tests.support import StubClassifier


class Recorder(StubClassifier):
    """Notes whose comments are scored, in the order in which the batches start."""

    def __init__(self) -> None:
        self.log: list[str] = []

    def predict_proba(self, texts):
        self.log.append(texts[0].split()[0])
        time.sleep(0.03)
        return super().predict_proba(texts)


def video(owner: str, comments: int = 100) -> VideoComments:
    return VideoComments("dQw4w9WgXcQ", "title", [f"{owner} comment"] * comments)


def start_scans(model: Recorder, *owners: str) -> list[threading.Thread]:
    threads = [
        threading.Thread(target=scan_response, args=(video(owner, 500), model, 0))
        for owner in owners
    ]
    for thread in threads:
        thread.start()
    return threads


class LimitedSlots:
    """Slots that are free `times` times, then stay busy."""

    def __init__(self, times: int) -> None:
        self.left = times

    def acquire(self, timeout: float | None = None) -> bool:
        self.left -= 1
        return self.left >= 0

    def release(self) -> None:
        pass


def test_a_text_check_waits_for_one_batch_not_for_a_whole_scan() -> None:
    model = Recorder()
    scans = start_scans(model, "first", "second")
    while len(model.log) < 2:
        time.sleep(0.001)
    before = len(model.log)
    classify(["text check"], model)
    waited_for = model.log.index("text") - before
    for scan in scans:
        scan.join()
    assert waited_for <= 2, model.log


def test_a_third_scan_gets_its_turn_while_two_others_run() -> None:
    model = Recorder()
    scans = start_scans(model, "first", "second")
    while len(model.log) < 2:
        time.sleep(0.001)
    scans += start_scans(model, "third")
    for scan in scans:
        scan.join()
    others_done = max(i for i, owner in enumerate(model.log) if owner != "third")
    assert model.log[:others_done].count("third") >= 5, model.log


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
    assert slots.acquire(5)  # asks again at once, like a scan does, and goes to the back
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


def test_a_busy_server_does_not_throw_away_what_a_scan_has_scored(monkeypatch) -> None:
    monkeypatch.setattr(service, "_slots", LimitedSlots(15))
    result = scan_response(video("scan", 300), StubClassifier(), 0)
    assert result.stopped_early is True
    assert result.summary.total == 100  # the first whole chunk; the second was cut off


def test_a_scan_that_scored_nothing_says_the_server_is_busy(monkeypatch) -> None:
    monkeypatch.setattr(service, "_slots", LimitedSlots(0))
    with pytest.raises(ApiError) as caught:
        scan_response(video("scan"), StubClassifier(), 0)
    assert caught.value.code == "SERVER_BUSY"


def test_answers_keep_the_order_of_the_texts() -> None:
    # Batches are scored shortest first.
    texts = [("hate " if i % 3 == 0 else "fine ") * (30 - i) for i in range(30)]
    labels = [p.label for p in classify(texts, StubClassifier())]
    assert labels == ["hate" if i % 3 == 0 else "not_hate" for i in range(30)]

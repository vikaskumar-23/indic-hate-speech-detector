import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest
from app.main import create_app, get_classifier
from app.model import LATIN_THRESHOLDS
from fastapi.testclient import TestClient

from tests.support import StubClassifier


def test_health_reports_missing_model(make_client: Callable[..., TestClient]) -> None:
    response = make_client().get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "degraded", "model_version": None}


def test_predict_returns_label_confidence_and_script(
    make_client: Callable[..., TestClient],
) -> None:
    texts = ["I hate you all", "तुम बहुत अच्छे हो", "আমি তোমাকে ভালোবাসি"]
    response = make_client().post("/api/predict", json={"texts": texts})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "stub-1"
    assert body["threshold"] == 0.4
    assert [r["label"] for r in body["results"]] == ["hate", "not_hate", "not_hate"]
    assert [r["script"] for r in body["results"]] == ["Latin", "Devanagari", "Bengali"]
    assert body["results"][0]["confidence"] == 0.9
    assert body["results"][1]["confidence"] == 0.9
    assert body["results"][1]["hate_probability"] == 0.1
    assert body["results"][0]["text"] == "I hate you all"


def test_predict_cleans_text_before_scoring(make_client: Callable[..., TestClient]) -> None:
    # The stub sees cleaned text: the URL holding the word "hate" is removed first.
    response = make_client().post("/api/predict", json={"texts": ["look https://x.co/hate"]})
    assert response.json()["results"][0]["label"] == "not_hate"


def test_predict_accepts_empty_emoji_only_and_very_long_text(
    make_client: Callable[..., TestClient],
) -> None:
    texts = ["", "😂😂😂", "hate " * 1000]
    response = make_client().post("/api/predict", json={"texts": texts})
    assert response.status_code == 200
    scripts = [r["script"] for r in response.json()["results"]]
    assert scripts == ["Other", "Other", "Latin"]


def test_text_with_nothing_to_judge_is_not_scored(settings) -> None:
    seen: list[str] = []

    class Spy(StubClassifier):
        def predict_proba(self, texts):
            seen.extend(texts)
            return super().predict_proba(texts)

    app = create_app(settings)
    app.dependency_overrides[get_classifier] = Spy
    texts = ["", "   ", "😂😂😂", "12345 !!", "https://example.com/hate", "@someone", "hate"]
    with TestClient(app) as client:
        results = client.post("/api/predict", json={"texts": texts}).json()["results"]
    assert [r["label"] for r in results] == ["no_text"] * 6 + ["hate"]
    assert all(r["hate_probability"] is None and r["confidence"] is None for r in results[:6])
    assert seen == ["hate"]  # the model only sees text it can judge


def test_predict_rejects_more_than_100_texts(make_client: Callable[..., TestClient]) -> None:
    response = make_client().post("/api/predict", json={"texts": ["a"] * 101})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_REQUEST"


def test_predict_rejects_an_empty_list(make_client: Callable[..., TestClient]) -> None:
    response = make_client().post("/api/predict", json={"texts": []})
    assert response.status_code == 422


def test_model_card_returns_committed_reports(make_client: Callable[..., TestClient]) -> None:
    response = make_client().get("/api/model-card")
    assert response.status_code == 200
    body = response.json()
    assert body["metrics"] == {"primary_model": "muril-v2"}
    assert body["parity"] is None


def test_examples_are_our_own_comments_scored_once_by_the_model(settings) -> None:
    from app.examples import EXAMPLE_COMMENTS

    calls: list[int] = []

    class Counting(StubClassifier):
        def predict_proba(self, texts):
            calls.append(len(texts))
            return super().predict_proba(texts)

    app = create_app(settings)
    app.dependency_overrides[get_classifier] = Counting
    with TestClient(app) as client:
        first = client.get("/api/examples").json()
        second = client.get("/api/examples").json()
    assert [r["text"] for r in first["results"]] == list(EXAMPLE_COMMENTS)
    assert first == second
    assert sum(calls) == len(EXAMPLE_COMMENTS)  # scored once, then reused
    assert first["note"].startswith("Example comments written for this demo")


def test_predict_without_a_model_returns_503(settings) -> None:
    from app.main import create_app

    with TestClient(create_app(settings)) as client:
        response = client.post("/api/predict", json={"texts": ["hello"]})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "MODEL_UNAVAILABLE"


def test_web_app_routes(settings, tmp_path) -> None:
    from app.main import create_app

    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<div id=root></div>")
    (dist / "favicon.svg").write_text("<svg/>")
    app = create_app(settings.model_copy(update={"web_dist_dir": dist}))
    with TestClient(app) as client:
        assert client.get("/model-card").text == "<div id=root></div>"
        assert client.get("/favicon.svg").text == "<svg/>"
        assert client.get("/..%2f..%2fetc%2fpasswd").text == "<div id=root></div>"
        assert client.get("/%00").status_code == 200
        missing = client.get("/api/nope")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "NOT_FOUND"


def test_page_is_revalidated_but_hashed_assets_are_cached_for_good(settings, tmp_path) -> None:
    # A cached index.html after a deploy points at asset files that no longer exist (a blank page).
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<div id=root></div>")
    (dist / "assets" / "index-abc123.js").write_text("console.log(1)")
    app = create_app(settings.model_copy(update={"web_dist_dir": dist}))
    with TestClient(app) as client:
        for path in ("/", "/model-card"):
            assert client.get(path).headers["cache-control"] == "no-cache"
        asset = client.get("/assets/index-abc123.js")
        assert asset.headers["cache-control"] == "public, max-age=31536000, immutable"


def test_a_browser_with_an_old_copy_gets_the_new_page(settings, tmp_path) -> None:
    # The host gives every file the same old date, and a new build has the same size (only the
    # hash in the script's name changes), so neither may be used to answer "not modified".
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    index = dist / "index.html"
    index.write_text('<script src="/assets/index-old111.js"></script>')
    app = create_app(settings.model_copy(update={"web_dist_dir": dist}))
    os.utime(index, (1540000000, 1540000000))
    with TestClient(app) as client:
        old = client.get("/")
        index.write_text('<script src="/assets/index-new222.js"></script>')
        os.utime(index, (1540000000, 1540000000))
        held = {"If-Modified-Since": "Sat, 20 Oct 2018 01:46:40 GMT"}
        if "etag" in old.headers:
            held["If-None-Match"] = old.headers["etag"]
        new = client.get("/", headers=held)
    assert "last-modified" not in old.headers  # browsers guess a long lifetime from an old date
    assert new.status_code == 200
    assert "index-new222.js" in new.text
    assert new.headers.get("etag") is None or new.headers["etag"] != old.headers.get("etag")


def test_a_script_of_an_older_build_reloads_the_page(settings, tmp_path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<div id=root></div>")
    app = create_app(settings.model_copy(update={"web_dist_dir": dist}))
    with TestClient(app) as client:
        script = client.get("/assets/index-old111.js")
        assert script.status_code == 200
        assert script.headers["content-type"].startswith("text/javascript")
        assert script.headers["cache-control"] == "no-store"
        assert "location.reload()" in script.text
        assert client.get("/assets/index-old111.css").status_code == 404


def test_a_link_checker_that_sends_head_gets_the_page(settings, tmp_path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<div id=root></div>")
    app = create_app(settings.model_copy(update={"web_dist_dir": dist}))
    with TestClient(app) as client:
        for path in ("/", "/model-card"):
            answer = client.head(path)
            assert answer.status_code == 200, path
            assert answer.content == b""
        assert client.head("/api/nope").status_code == 404
        health = client.head("/health")  # the API's own answer, not the page
        assert health.status_code == 200
        assert health.headers["content-type"] == "application/json"


def test_every_answer_has_the_security_headers(settings, tmp_path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<div id=root></div>")
    app = create_app(settings.model_copy(update={"web_dist_dir": dist}))
    with TestClient(app) as client:
        for path in ("/", "/api/models", "/api/nope"):
            headers = client.get(path).headers
            assert headers["x-content-type-options"] == "nosniff"
            assert headers["x-frame-options"] == "DENY"
            assert headers["content-security-policy"] == "frame-ancestors 'none'"
            assert headers["referrer-policy"] == "strict-origin-when-cross-origin"


def test_predict_reports_busy_when_inference_slots_are_taken(
    make_client: Callable[..., TestClient], monkeypatch
) -> None:
    from app import service

    monkeypatch.setattr(service, "SLOT_WAIT_SECONDS", 0.01)
    for _ in range(service.INFERENCE_SLOTS):
        service._slots.acquire()
    try:
        response = make_client().post("/api/predict", json={"texts": ["hello"]})
    finally:
        for _ in range(service.INFERENCE_SLOTS):
            service._slots.release()
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "SERVER_BUSY"


def test_only_xlmr_flags_english_letters_from_a_lower_cut_off(
    settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.service.LATIN_THRESHOLDS", {"tuned": 0.3})  # equal is flagged

    class Fixed(StubClassifier):
        def __init__(self, version: str) -> None:
            self.version = version

        def predict_proba(self, texts):
            return [0.3 for _ in texts]

    texts = ["get out of this country", "इस देश से निकल जाओ", "এই দেশ থেকে চলে যাও", "😂"]
    answers = {}
    for version in ("tuned", "other"):
        app = create_app(settings)
        app.dependency_overrides[get_classifier] = lambda version=version: Fixed(version)
        with TestClient(app) as client:
            results = client.post("/api/predict", json={"texts": texts}).json()["results"]
        answers[version] = [(r["label"], r["threshold"]) for r in results]
    rest = [("not_hate", 0.4), ("not_hate", 0.4), ("no_text", None)]
    assert answers["tuned"] == [("hate", 0.3), *rest]
    assert answers["other"] == [("not_hate", 0.4), *rest]


def test_the_served_cut_off_is_the_one_in_the_report() -> None:
    report = json.loads(
        (Path(__file__).parents[2] / "ml/reports/v3/latin_cutoff.json").read_text("utf-8")
    )
    served = report["finalists"]["xlmr"]
    assert {served["version"]: served["latin_threshold"]} == LATIN_THRESHOLDS


def test_a_new_export_without_its_cut_off_is_reported(caplog) -> None:
    from app.model import warn_if_cut_off_is_lost

    served = next(iter(LATIN_THRESHOLDS))
    warn_if_cut_off_is_lost(served)
    warn_if_cut_off_is_lost("muril-v2-int8-38e951f0")  # never had one
    assert not caplog.records
    warn_if_cut_off_is_lost(served.rsplit("-", 1)[0] + "-00000000")
    assert "has no cut-off for English letters" in caplog.text

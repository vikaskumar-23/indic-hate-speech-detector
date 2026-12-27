from collections.abc import Callable

import httpx
import pytest
from app.config import Settings
from app.errors import ApiError
from app.main import create_app, get_classifier, get_youtube
from app.scan_limits import ScanBudget
from app.youtube import extract_video_id
from fastapi.testclient import TestClient

from tests.support import StubClassifier, comment_page, fixture_json, youtube_client

VIDEO = "dQw4w9WgXcQ"


@pytest.mark.parametrize(
    "url",
    [
        f"https://www.youtube.com/watch?v={VIDEO}",
        f"https://youtube.com/watch?v={VIDEO}&t=42s&list=PL123",
        f"https://m.youtube.com/watch?v={VIDEO}",
        f"https://music.youtube.com/watch?v={VIDEO}",
        f"https://youtu.be/{VIDEO}?si=abc",
        f"https://www.youtube.com/shorts/{VIDEO}",
        f"https://www.youtube.com/embed/{VIDEO}",
        f"https://www.youtube.com/live/{VIDEO}?feature=share",
        f"www.youtube.com/watch?v={VIDEO}",
        f"  {VIDEO}  ",
    ],
)
def test_extract_video_id_accepts_common_link_forms(url: str) -> None:
    assert extract_video_id(url) == VIDEO


@pytest.mark.parametrize(
    "url",
    [
        "",
        "not a link",
        "https://vimeo.com/123456",
        "https://www.youtube.com/watch?v=short",
        "https://www.youtube.com/channel/UCuAXFkgsw1L7xaCfnd5JJOw",
        f"https://evil.example/watch?v={VIDEO}",
        f"https://youtube.com.evil.example/watch?v={VIDEO}",
        "http://[x",
        "https://[::1]x/",
    ],
)
def test_extract_video_id_rejects_other_links(url: str) -> None:
    with pytest.raises(ApiError) as caught:
        extract_video_id(url)
    assert caught.value.code == "INVALID_URL"


def _paged_handler(pages: list[dict], seen: list[httpx.Request]) -> Callable:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/videos"):
            return httpx.Response(200, json=fixture_json("video.json"))
        token = request.url.params.get("pageToken")
        return httpx.Response(200, json=pages[int(token) if token else 0])

    return handler


def test_fetch_follows_pages_and_stops_at_the_limit() -> None:
    pages = [
        comment_page([f"comment {i}" for i in range(100)], next_token="1"),
        comment_page([f"comment {i}" for i in range(100, 200)], next_token="2"),
        comment_page([f"comment {i}" for i in range(200, 300)], next_token="3"),
    ]
    seen: list[httpx.Request] = []
    result = youtube_client(_paged_handler(pages, seen)).fetch(VIDEO, max_comments=250)
    assert result.title == "Fixture video title"
    assert len(result.comments) == 250
    assert result.comments[-1] == "comment 249"
    thread_requests = [r for r in seen if r.url.path.endswith("/commentThreads")]
    assert [r.url.params["maxResults"] for r in thread_requests] == ["100", "100", "50"]
    assert all(r.url.params["textFormat"] == "plainText" for r in thread_requests)


def test_fetch_stops_when_there_are_no_more_pages() -> None:
    seen: list[httpx.Request] = []
    result = youtube_client(_paged_handler([comment_page(["only one"])], seen)).fetch(VIDEO, 500)
    assert result.comments == ["only one"]


@pytest.mark.parametrize(
    ("status", "fixture", "code"),
    [
        (403, "error_comments_disabled.json", "COMMENTS_DISABLED"),
        (403, "error_quota.json", "QUOTA_EXCEEDED"),
        (404, "error_video_not_found.json", "VIDEO_NOT_FOUND"),
        (400, "error_bad_key.json", "YOUTUBE_NOT_CONFIGURED"),
    ],
)
def test_fetch_maps_youtube_errors(status: int, fixture: str, code: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/videos"):
            return httpx.Response(200, json=fixture_json("video.json"))
        return httpx.Response(status, json=fixture_json(fixture))

    with pytest.raises(ApiError) as caught:
        youtube_client(handler).fetch(VIDEO, 100)
    assert caught.value.code == code


def test_fetch_reports_a_missing_video() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=fixture_json("video_missing.json"))

    with pytest.raises(ApiError) as caught:
        youtube_client(handler).fetch(VIDEO, 100)
    assert caught.value.code == "VIDEO_NOT_FOUND"


def test_fetch_maps_timeouts_and_garbage_responses() -> None:
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    def garbage(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="<html>oops</html>")

    for handler, code in ((timeout, "UPSTREAM_TIMEOUT"), (garbage, "UPSTREAM_ERROR")):
        with pytest.raises(ApiError) as caught:
            youtube_client(handler).fetch(VIDEO, 100)
        assert caught.value.code == code


def test_fetch_without_api_key_is_not_configured() -> None:
    with pytest.raises(ApiError) as caught:
        youtube_client(lambda r: httpx.Response(200), api_key="").fetch(VIDEO, 100)
    assert caught.value.code == "YOUTUBE_NOT_CONFIGURED"


def test_scan_endpoint_builds_summary(make_client: Callable[..., TestClient]) -> None:
    texts = ["I hate this", "बहुत बढ़िया", "great video", "hate hate", "অসাধারণ"]
    client = make_client(_paged_handler([comment_page(texts)], []))
    response = client.post("/api/youtube", json={"url": f"https://youtu.be/{VIDEO}"})
    assert response.status_code == 200
    body = response.json()
    assert body["video_id"] == VIDEO
    assert body["title"] == "Fixture video title"
    summary = body["summary"]
    assert summary["total"] == 5
    assert summary["hate_count"] == 2
    assert summary["hate_pct"] == 40.0
    assert summary["by_script"] == {"Latin": 3, "Devanagari": 1, "Bengali": 1}
    assert [c["label"] for c in body["comments"]][:2] == ["hate", "not_hate"]


def test_scan_skips_comments_with_nothing_to_judge(make_client: Callable[..., TestClient]) -> None:
    texts = ["I hate this", "great video", "😂😂", "https://example.com/hate"]
    client = make_client(_paged_handler([comment_page(texts)], []))
    body = client.post("/api/youtube", json={"url": VIDEO}).json()
    summary = body["summary"]
    assert summary["total"] == 4
    assert summary["no_text_count"] == 2
    assert summary["hate_count"] == 1
    assert summary["hate_pct"] == 50.0  # share of the comments that were scored
    assert [c["label"] for c in body["comments"]] == ["hate", "not_hate", "no_text", "no_text"]


def test_scan_of_a_video_without_comments(make_client: Callable[..., TestClient]) -> None:
    client = make_client(_paged_handler([comment_page([])], []))
    body = client.post("/api/youtube", json={"url": VIDEO}).json()
    assert body["summary"]["total"] == 0
    assert body["summary"]["hate_pct"] == 0.0
    assert body["comments"] == []


def test_scan_rejects_bad_links_and_limits(make_client: Callable[..., TestClient]) -> None:
    client = make_client(_paged_handler([comment_page([])], []))
    bad_link = client.post("/api/youtube", json={"url": "https://vimeo.com/1"})
    assert bad_link.status_code == 400
    assert bad_link.json()["error"]["code"] == "INVALID_URL"
    too_many = client.post("/api/youtube", json={"url": VIDEO, "max_comments": 501})
    assert too_many.status_code == 422


def test_repeated_scans_are_served_from_cache(make_client: Callable[..., TestClient]) -> None:
    seen: list[httpx.Request] = []
    client = make_client(_paged_handler([comment_page(["hello"])], seen))
    first = client.post("/api/youtube", json={"url": VIDEO}).json()
    second = client.post("/api/youtube", json={"url": VIDEO}).json()
    assert first["cached"] is False
    assert second["cached"] is True
    assert len(seen) == 2


def test_fetch_stops_on_a_repeating_page_token() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/videos"):
            return httpx.Response(200, json=fixture_json("video.json"))
        return httpx.Response(200, json=comment_page([], next_token="same"))

    result = youtube_client(handler).fetch(VIDEO, max_comments=500)
    assert result.comments == []
    assert len([r for r in seen if r.url.path.endswith("/commentThreads")]) == 1


def test_fetch_maps_non_json_success_to_upstream_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>captive portal</html>")

    with pytest.raises(ApiError) as caught:
        youtube_client(handler).fetch(VIDEO, 100)
    assert caught.value.code == "UPSTREAM_ERROR"


def test_api_key_is_sent_as_a_header_not_in_the_url() -> None:
    seen: list[httpx.Request] = []
    youtube_client(_paged_handler([comment_page(["hi"])], seen)).fetch(VIDEO, 100)
    assert all(r.headers["X-Goog-Api-Key"] == "test-key" for r in seen)
    assert all("key" not in r.url.params for r in seen)


def test_scans_are_rate_limited_per_client(make_client: Callable[..., TestClient]) -> None:
    client = make_client(_paged_handler([comment_page(["hello"])], []))
    statuses = [
        client.post("/api/youtube", json={"url": VIDEO, "max_comments": n}).status_code
        for n in range(1, 13)
    ]
    assert statuses[:10] == [200] * 10
    assert statuses[10:] == [429, 429]
    assert client.post("/api/youtube", json={"url": VIDEO, "max_comments": 1}).status_code == 200


def test_fetch_parses_a_recorded_live_response() -> None:
    # Recorded from the live API on 2026-12-23; author fields removed and texts replaced.
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/videos"):
            return httpx.Response(200, json=fixture_json("video.json"))
        page = fixture_json("comment_threads_recorded.json")
        if request.url.params.get("pageToken"):
            page.pop("nextPageToken")
        return httpx.Response(200, json=page)

    result = youtube_client(handler).fetch(VIDEO, max_comments=500)
    assert result.comments[:3] == [f"recorded comment {i} (text replaced)" for i in range(3)]
    assert len(result.comments) == 6


def _client(settings: Settings, handler: Callable, classifier=StubClassifier) -> TestClient:
    app = create_app(settings)
    app.dependency_overrides[get_classifier] = classifier
    app.dependency_overrides[get_youtube] = lambda: youtube_client(handler)
    return TestClient(app)


def test_daily_cap_counts_the_comments_that_were_scored(settings: Settings) -> None:
    # Inference CPU time grows with the number of comments, so the daily cap is in comments.
    settings.comments_per_day = 600
    pages = [comment_page([f"comment {i}" for i in range(100)] + ["12345"])]
    with _client(settings, _paged_handler(pages, [])) as client:
        first = client.post("/api/youtube", json={"url": VIDEO, "max_comments": 500})
        second = client.post("/api/youtube", json={"url": VIDEO, "max_comments": 499})
        third = client.post("/api/youtube", json={"url": VIDEO, "max_comments": 401})
        fourth = client.post("/api/youtube", json={"url": VIDEO, "max_comments": 400})
    assert [r.status_code for r in (first, second, third, fourth)] == [200, 200, 429, 200]
    assert third.json()["error"]["code"] == "QUOTA_EXCEEDED"
    assert "400" in third.json()["error"]["message"]  # says how many are left today


def test_failed_scans_do_not_use_up_the_daily_cap(settings: Settings) -> None:
    settings.comments_per_day = 1500
    missing = lambda _: httpx.Response(200, json=fixture_json("video_missing.json"))  # noqa: E731
    with _client(settings, missing) as client:
        codes = [
            client.post("/api/youtube", json={"url": VIDEO}).json()["error"]["code"]
            for _ in range(5)
        ]
    assert codes == ["VIDEO_NOT_FOUND"] * 5


def test_a_refund_after_midnight_does_not_raise_the_new_days_cap() -> None:
    from datetime import timedelta

    budget = ScanBudget(per_client=10, window_seconds=600, comments_per_day=500)
    day = budget.spend("a", 500)
    budget._day -= timedelta(days=1)  # the scan started yesterday
    budget.spend("b", 100)
    budget.refund(day - timedelta(days=1), 500)
    with pytest.raises(ApiError):
        budget.spend("c", 401)


def test_visitors_whose_window_has_passed_are_forgotten(monkeypatch) -> None:
    now = [0.0]
    monkeypatch.setattr("app.scan_limits.time.monotonic", lambda: now[0])
    budget = ScanBudget(per_client=10, window_seconds=600, comments_per_day=100_000)
    for i in range(10_000):
        budget.spend(f"visitor {i}", 1)
    now[0] = 601.0
    budget.spend("new", 1)
    assert list(budget._recent) == ["new"]


def test_the_time_budget_covers_the_whole_request(settings: Settings) -> None:
    # The host counts its 300 s from the request, so waiting for a model must count too.
    import time as clock

    class SlowToLoad(StubClassifier):
        def __enter__(self):
            clock.sleep(0.2)
            return self

    settings.scan_time_budget_seconds = 0.1
    handler = _paged_handler([comment_page(["hello"])], [])
    with _client(settings, handler, SlowToLoad) as client:
        response = client.post("/api/youtube", json={"url": VIDEO})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "SERVER_BUSY"


def test_scan_stops_scoring_before_the_time_budget_runs_out(settings: Settings) -> None:
    # A visitor must get an answer before the host's request time limit, never a timeout.
    import time as clock

    class Slow(StubClassifier):
        def predict_proba(self, texts):
            clock.sleep(0.05)
            return super().predict_proba(texts)

    settings.scan_time_budget_seconds = 0.12
    settings.scan_chunk_size = 10
    app = create_app(settings)
    app.dependency_overrides[get_classifier] = Slow
    texts = [f"comment {i}" for i in range(100)]
    app.dependency_overrides[get_youtube] = lambda: youtube_client(
        _paged_handler([comment_page(texts)], [])
    )
    with TestClient(app) as client:
        body = client.post("/api/youtube", json={"url": VIDEO, "max_comments": 100}).json()
    assert body["stopped_early"] is True
    assert 0 < body["summary"]["total"] < 100
    assert len(body["comments"]) == body["summary"]["total"]


def test_calls_to_youtube_count_for_the_day_also_when_the_scan_fails(settings: Settings) -> None:
    settings.youtube_units_per_day = 8
    asked = []

    def missing(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return httpx.Response(200, json=fixture_json("video_missing.json"))

    with _client(settings, missing) as client:
        codes = [
            client.post("/api/youtube", json={"url": VIDEO, "max_comments": 500}).json()["error"][
                "code"
            ]
            for _ in range(5)
        ]
    # a 500-comment scan may cost 6 units; each of these used 1 and got the other 5 back
    assert codes == ["VIDEO_NOT_FOUND"] * 3 + ["QUOTA_EXCEEDED"] * 2
    assert len(asked) == 3


def test_a_missing_key_uses_no_units(settings: Settings) -> None:
    settings.youtube_units_per_day = 6
    app = create_app(settings)
    app.dependency_overrides[get_classifier] = StubClassifier
    with TestClient(app) as client:
        body = {"url": VIDEO, "max_comments": 500}
        codes = [client.post("/api/youtube", json=body).json()["error"]["code"] for _ in range(3)]
    assert codes == ["YOUTUBE_NOT_CONFIGURED"] * 3

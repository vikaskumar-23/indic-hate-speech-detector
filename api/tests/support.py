"""Helpers shared by the API tests: fixtures loading, fake YouTube pages, stub model."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import httpx
from app.youtube import YouTubeClient

FIXTURES = Path(__file__).parent / "fixtures"


def fixture_json(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text("utf-8"))


def comment_page(texts: Sequence[str], next_token: str | None = None) -> dict:
    """A commentThreads.list response page in the documented format."""
    page: dict = {
        "kind": "youtube#commentThreadListResponse",
        "pageInfo": {"totalResults": len(texts), "resultsPerPage": 100},
        "items": [
            {
                "kind": "youtube#commentThread",
                "id": f"thread{i}",
                "snippet": {
                    "videoId": "dQw4w9WgXcQ",
                    "topLevelComment": {
                        "kind": "youtube#comment",
                        "id": f"comment{i}",
                        "snippet": {"textDisplay": text, "textOriginal": text, "likeCount": 0},
                    },
                    "totalReplyCount": 0,
                },
            }
            for i, text in enumerate(texts)
        ],
    }
    if next_token:
        page["nextPageToken"] = next_token
    return page


class StubClassifier:
    """Scores a text as hateful when it contains the word "hate"."""

    version = "stub-1"
    threshold = 0.4

    def predict_proba(self, texts: Sequence[str]) -> list[float]:
        return [0.9 if "hate" in text.lower() else 0.1 for text in texts]

    def __enter__(self):  # a route takes its model with `with`, like registry.using(...)
        return self

    def __exit__(self, *exc) -> None:
        pass


Handler = Callable[[httpx.Request], httpx.Response]


def youtube_client(handler: Handler, api_key: str = "test-key") -> YouTubeClient:
    return YouTubeClient(api_key, httpx.Client(transport=httpx.MockTransport(handler)))

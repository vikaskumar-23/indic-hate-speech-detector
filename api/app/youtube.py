"""YouTube Data API v3 client: video title plus up to 500 top-level comments.

Each ``commentThreads.list`` page of up to 100 comments costs one quota unit,
so a full 500-comment scan costs about six units including the title lookup.
"""

import math
import re
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

import httpx

from app.errors import ApiError

API_BASE = "https://www.googleapis.com/youtube/v3"
PAGE_SIZE = 100
TIMEOUT_SECONDS = 10.0
_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_HOSTS = {"youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com"}
_PATH_PREFIXES = {"shorts", "embed", "live", "v"}
_QUOTA_REASONS = {"quotaExceeded", "dailyLimitExceeded", "rateLimitExceeded"}


def extract_video_id(url: str) -> str:
    """Return the 11-character video id from a YouTube link (or a bare id)."""
    url = url.strip()
    if _VIDEO_ID.fullmatch(url):
        return url
    try:
        parsed = urlparse(url if "://" in url else f"https://{url}")
        host = (parsed.hostname or "").removeprefix("www.")
    except ValueError as exc:  # malformed brackets or ports
        raise ApiError("INVALID_URL") from exc
    candidate = None
    if host == "youtu.be":
        candidate = parsed.path.strip("/").split("/")[0]
    elif host in _HOSTS:
        parts = parsed.path.strip("/").split("/")
        if parts == ["watch"]:
            candidate = parse_qs(parsed.query).get("v", [""])[0]
        elif len(parts) >= 2 and parts[0] in _PATH_PREFIXES:
            candidate = parts[1]
    if candidate and _VIDEO_ID.fullmatch(candidate):
        return candidate
    raise ApiError("INVALID_URL")


@dataclass(frozen=True)
class VideoComments:
    video_id: str
    title: str
    comments: list[str]


def _error_from(response: httpx.Response) -> ApiError:
    try:
        error = response.json()["error"]
        reasons = {e.get("reason") for e in error.get("errors", [])}
        message = str(error.get("message", ""))
    except (ValueError, KeyError, TypeError, AttributeError):
        return ApiError("UPSTREAM_ERROR")
    if "commentsDisabled" in reasons:
        return ApiError("COMMENTS_DISABLED")
    if reasons & _QUOTA_REASONS:
        return ApiError("QUOTA_EXCEEDED")
    if "videoNotFound" in reasons or response.status_code == 404:
        return ApiError("VIDEO_NOT_FOUND")
    if "API key" in message or "keyInvalid" in reasons:
        return ApiError("YOUTUBE_NOT_CONFIGURED")
    return ApiError("UPSTREAM_ERROR")


class YouTubeClient:
    def __init__(self, api_key: str, http: httpx.Client) -> None:
        self.api_key = api_key
        self.http = http
        self.calls = 0  # each one costs a unit of the daily quota, also when it fails

    def _get(self, resource: str, params: dict[str, str | int]) -> dict:
        self.calls += 1
        try:
            response = self.http.get(
                f"{API_BASE}/{resource}",
                params=params,
                # A header keeps the key out of URLs that HTTP clients and proxies log.
                headers={"X-Goog-Api-Key": self.api_key},
                timeout=TIMEOUT_SECONDS,
            )
        except httpx.TimeoutException as exc:
            raise ApiError("UPSTREAM_TIMEOUT") from exc
        except httpx.HTTPError as exc:
            raise ApiError("UPSTREAM_ERROR") from exc
        if response.status_code != 200:
            raise _error_from(response)
        try:
            body = response.json()
        except ValueError as exc:
            raise ApiError("UPSTREAM_ERROR") from exc
        if not isinstance(body, dict):
            raise ApiError("UPSTREAM_ERROR")
        return body

    def fetch(self, video_id: str, max_comments: int) -> VideoComments:
        if not self.api_key:
            raise ApiError("YOUTUBE_NOT_CONFIGURED")
        try:
            return self._fetch(video_id, max_comments)
        except (KeyError, IndexError, TypeError) as exc:  # response shape changed
            raise ApiError("UPSTREAM_ERROR") from exc

    def _fetch(self, video_id: str, max_comments: int) -> VideoComments:
        videos = self._get("videos", {"part": "snippet", "id": video_id})
        if not videos.get("items"):
            raise ApiError("VIDEO_NOT_FOUND")
        title = videos["items"][0]["snippet"]["title"]
        comments: list[str] = []
        page_token = None
        # Bounded even if YouTube keeps returning a page token.
        for _ in range(math.ceil(max_comments / PAGE_SIZE)):
            params: dict[str, str | int] = {
                "part": "snippet",
                "videoId": video_id,
                "maxResults": min(PAGE_SIZE, max_comments - len(comments)),
                "order": "relevance",
                "textFormat": "plainText",
            }
            if page_token:
                params["pageToken"] = page_token
            page = self._get("commentThreads", params)
            items = page.get("items", [])
            comments += [
                item["snippet"]["topLevelComment"]["snippet"]["textDisplay"] for item in items
            ]
            page_token = page.get("nextPageToken")
            if not page_token or not items or len(comments) >= max_comments:
                break
        return VideoComments(video_id, title, comments[:max_comments])

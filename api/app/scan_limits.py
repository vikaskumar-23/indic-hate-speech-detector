"""Protects the YouTube API quota (10,000 units a day; a 500-comment scan costs
about six) and the host's CPU time: recent scans are cached, uncached scans are
capped per client, and the API calls and the comments scanned are capped per day."""

import math
import threading
import time
from collections import deque
from datetime import UTC, date, datetime

from app.errors import ApiError
from app.schemas import YouTubeResponse
from app.youtube import PAGE_SIZE

CACHE_MAX_ENTRIES = 256


class ScanCache:
    """Keeps recent scan results so repeated scans of a video cost no quota."""

    def __init__(self, ttl_seconds: int) -> None:
        self.ttl = ttl_seconds
        self._items: dict[tuple, tuple[float, YouTubeResponse]] = {}
        self._lock = threading.Lock()

    def get(self, key: tuple) -> YouTubeResponse | None:
        with self._lock:
            hit = self._items.get(key)
            return hit[1] if hit and hit[0] > time.monotonic() else None

    def put(self, key: tuple, value: YouTubeResponse) -> None:
        now = time.monotonic()
        with self._lock:
            self._items = {k: v for k, v in self._items.items() if v[0] > now}
            if len(self._items) >= CACHE_MAX_ENTRIES:
                self._items.pop(next(iter(self._items)))
            self._items[key] = (now + self.ttl, value)


class ScanBudget:
    """Sliding-window limit on scans per client plus daily caps on comments and on YouTube API
    units for the whole server.

    shortcut: in-memory, so limits reset when the process restarts and are not shared
    between instances (serverless hosts may run several); move to Redis or a platform
    rate limit if the app needs a hard guarantee. The day here is UTC; YouTube's starts at
    midnight Pacific time.
    """

    def __init__(
        self,
        per_client: int,
        window_seconds: int,
        comments_per_day: int,
        units_per_day: float = math.inf,
    ) -> None:
        self.per_client = per_client
        self.window = window_seconds
        self.per_day = comments_per_day
        self.units_per_day = units_per_day
        self._recent: dict[str, deque[float]] = {}
        self._day = datetime.now(UTC).date()
        self._used_today = 0
        self._units_today = 0
        self._lock = threading.Lock()

    def spend(self, client: str, comments: int) -> date:
        """Reserve one uncached scan of up to `comments` comments, or raise if a limit is
        reached. Returns the day it counts for; `refund` gives back what was not used."""
        now = time.monotonic()
        units = self.units(comments)
        with self._lock:
            today = datetime.now(UTC).date()
            if today != self._day:
                self._day, self._used_today, self._units_today = today, 0, 0
            left = self.per_day - self._used_today
            if comments > left:
                raise ApiError(
                    "QUOTA_EXCEEDED",
                    f"This demo's daily scanning budget has {max(left, 0)} comments left. "
                    "Scan fewer comments or try again tomorrow; single comments can still "
                    "be checked.",
                )
            if self._units_today + units > self.units_per_day:
                raise ApiError("QUOTA_EXCEEDED")
            recent = self._recent.setdefault(client, deque())
            while recent and recent[0] <= now - self.window:
                recent.popleft()
            if len(recent) >= self.per_client:
                raise ApiError("RATE_LIMITED")
            recent.append(now)
            self._used_today += comments
            self._units_today += units
            if len(self._recent) > 10_000:
                oldest = now - self.window
                self._recent = {k: v for k, v in self._recent.items() if v[-1] > oldest}
            return today

    @staticmethod
    def units(comments: int) -> int:
        """The most API units a scan can cost: one for the video, one per page of comments."""
        return 1 + math.ceil(comments / PAGE_SIZE)

    def refund(self, day: date, comments: int, units: int = 0) -> None:
        with self._lock:
            if day == self._day:  # a new day started from zero, so there is nothing to give back
                self._used_today -= comments
                self._units_today -= units

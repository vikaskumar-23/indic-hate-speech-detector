"""Protects the YouTube API quota (10,000 units a day; a 500-comment scan costs
about six): recent scans are cached, and uncached scans are capped per client and
per day."""

import threading
import time
from collections import deque
from datetime import UTC, datetime

from app.errors import ApiError
from app.schemas import YouTubeResponse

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
    """Sliding-window limit per client plus a daily cap for the whole server.

    shortcut: in-memory, so limits reset when the container restarts and are not
    shared between replicas; move to Redis if the app ever runs more than one.
    """

    def __init__(self, per_client: int, window_seconds: int, per_day: int) -> None:
        self.per_client = per_client
        self.window = window_seconds
        self.per_day = per_day
        self._recent: dict[str, deque[float]] = {}
        self._day = datetime.now(UTC).date()
        self._used_today = 0
        self._lock = threading.Lock()

    def spend(self, client: str) -> None:
        """Record one uncached scan, or raise if a limit is reached."""
        now = time.monotonic()
        with self._lock:
            today = datetime.now(UTC).date()
            if today != self._day:
                self._day, self._used_today = today, 0
            if self._used_today >= self.per_day:
                raise ApiError(
                    "QUOTA_EXCEEDED",
                    "The daily scan limit for this demo is used up. Try again tomorrow; "
                    "single comments can still be checked.",
                )
            recent = self._recent.setdefault(client, deque())
            while recent and recent[0] <= now - self.window:
                recent.popleft()
            if len(recent) >= self.per_client:
                raise ApiError("RATE_LIMITED")
            recent.append(now)
            self._used_today += 1
            if len(self._recent) > 10_000:
                self._recent = {k: v for k, v in self._recent.items() if v}

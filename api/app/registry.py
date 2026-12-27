"""The models a visitor can choose between, and the one or few that are loaded.

Each entry is a serving bundle in a local folder, or a Hub repo at a pinned revision that is
downloaded into a cache folder the first time it is chosen. At most `max_loaded` models stay in
memory; on Vercel that is one, because /tmp (where downloads go) is limited and one 8-bit model is
250 to 290 MB, so choosing another model replaces the loaded one and deletes its download.

A model is replaced only when no request is using it (`using` counts them): otherwise a running
scan would keep the old model in memory next to the new one, and two models (about 0.95 and
1.23 GB at the peak of a 500-comment scan) do not fit in a 2 GB function.

One request at a time downloads and loads a model, after the model it replaces is freed. The lock
is not held meanwhile, so requests for a model that is loaded go ahead. Every other request waits
up to `wait_seconds` and then answers MODEL_BUSY.
"""

import logging
import shutil
import threading
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from app.errors import ApiError
from app.model import Classifier

logger = logging.getLogger("indic_hate_api")


@dataclass(frozen=True)
class ModelEntry:
    id: str
    label: str
    version: str
    dir: Path | None = None
    repo: str = ""
    revision: str = ""


class ModelRegistry:
    def __init__(
        self,
        entries: list[ModelEntry],
        load: Callable[[Path], Classifier],
        fetch: Callable[[str, str, Path], None] | None = None,
        cache_dir: Path | None = None,
        max_loaded: int = 1,
        wait_seconds: float = 30.0,
    ) -> None:
        if not entries:
            raise ValueError("at least one model is needed")
        self.entries = {e.id: e for e in entries}
        self.default = entries[0].id
        self._load, self._fetch, self._cache = load, fetch, cache_dir
        self._max = max_loaded
        self._loaded: OrderedDict[str, Classifier] = OrderedDict()
        self._lock = threading.Condition()  # notified when a request stops using or loading a model
        self._loading = False
        self._users: Counter[str] = Counter()
        self._wait = wait_seconds

    def _folder(self, entry: ModelEntry) -> Path:
        if entry.dir is not None:
            return entry.dir
        if self._fetch is None or self._cache is None:
            raise ApiError("MODEL_UNAVAILABLE")
        target = self._cache / entry.id
        if not target.exists():
            # The folder gets its real name only when the download is complete: a process can be
            # killed half-way, and the next one on the same disk must not use what is left.
            partial = target.with_name(f"{entry.id}.partial")
            for left in self._cache.glob("*"):  # from a killed process; /tmp has no room for both
                if left.name not in self._loaded:
                    shutil.rmtree(left, ignore_errors=True)
            try:
                self._fetch(entry.repo, entry.revision, partial)
            except BaseException as error:
                shutil.rmtree(partial, ignore_errors=True)
                if not isinstance(error, Exception):
                    raise
                logger.exception("could not download %s", entry.id)
                raise ApiError(
                    "MODEL_UNAVAILABLE", "The model could not be downloaded. Try again in a moment."
                ) from error
            partial.rename(target)
        return target

    def get(self, model_id: str | None) -> Classifier:
        """Load (if needed) and return a model without holding it, e.g. at start-up."""
        with self.using(model_id) as classifier:
            return classifier

    @contextmanager
    def using(self, model_id: str | None) -> Iterator[Classifier]:
        """The chosen model, counted as in use until the block ends (also when it raises)."""
        model_id = model_id or self.default
        classifier = self._acquire(model_id)
        try:
            yield classifier
        finally:
            with self._lock:
                self._users[model_id] -= 1
                self._lock.notify_all()

    def _acquire(self, model_id: str) -> Classifier:
        entry = self.entries.get(model_id)
        if entry is None:
            raise ApiError("UNKNOWN_MODEL")
        with self._lock:

            def ready() -> bool:  # loaded already, or free to load: nothing else is loading
                evict = list(self._loaded)[: max(0, len(self._loaded) - self._max + 1)]
                idle = not self._loading and not any(self._users[m] for m in evict)
                return model_id in self._loaded or idle

            if not self._lock.wait_for(ready, timeout=self._wait):
                raise ApiError("MODEL_BUSY")
            if model_id in self._loaded:
                self._loaded.move_to_end(model_id)
                self._users[model_id] += 1
                return self._loaded[model_id]
            while len(self._loaded) >= self._max:
                old = next(iter(self._loaded))
                del self._loaded[old]  # not popitem: a name for the model would keep it in memory
                if self._cache is not None and self.entries[old].dir is None:
                    shutil.rmtree(self._cache / old, ignore_errors=True)
            self._loading = True
        try:
            folder = self._folder(entry)
            try:
                classifier = self._load(folder)
            except BaseException:
                if entry.dir is None:  # a broken download is fetched again next time
                    shutil.rmtree(folder, ignore_errors=True)
                raise
            with self._lock:
                self._loaded[model_id] = classifier
                self._users[model_id] += 1
            return classifier
        finally:
            with self._lock:
                self._loading = False
                self._lock.notify_all()

    def describe(self) -> list[dict]:
        return [
            {
                "id": e.id,
                "label": e.label,
                "version": e.version,
                "default": e.id == self.default,
                "loaded": e.id in self._loaded,
            }
            for e in self.entries.values()
        ]

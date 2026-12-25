"""The models a visitor can choose between, and the one or few that are loaded.

Each entry is a serving bundle in a local folder, or a Hub repo at a pinned revision that is
downloaded into a cache folder the first time it is chosen. At most `max_loaded` models stay in
memory; on Vercel that is one, because /tmp (where downloads go) is limited and one 8-bit model is
250 to 290 MB, so choosing another model replaces the loaded one and deletes its download.
"""

import shutil
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.errors import ApiError
from app.model import Classifier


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
    ) -> None:
        if not entries:
            raise ValueError("at least one model is needed")
        self.entries = {e.id: e for e in entries}
        self.default = entries[0].id
        self._load, self._fetch, self._cache = load, fetch, cache_dir
        self._max = max_loaded
        self._loaded: OrderedDict[str, Classifier] = OrderedDict()
        self._lock = threading.Lock()

    def _folder(self, entry: ModelEntry) -> Path:
        if entry.dir is not None:
            return entry.dir
        if self._fetch is None or self._cache is None:
            raise ApiError("MODEL_UNAVAILABLE")
        target = self._cache / entry.id
        if not target.exists():
            try:
                self._fetch(entry.repo, entry.revision, target)
            except BaseException:
                # fetch creates the folder first: a half download must not look like a finished one
                shutil.rmtree(target, ignore_errors=True)
                raise
        return target

    def get(self, model_id: str | None) -> Classifier:
        model_id = model_id or self.default
        entry = self.entries.get(model_id)
        if entry is None:
            raise ApiError("UNKNOWN_MODEL")
        with self._lock:
            if model_id in self._loaded:
                self._loaded.move_to_end(model_id)
                return self._loaded[model_id]
            while len(self._loaded) >= self._max:
                old, _ = self._loaded.popitem(last=False)
                if self._cache is not None and self.entries[old].dir is None:
                    shutil.rmtree(self._cache / old, ignore_errors=True)
            folder = self._folder(entry)
            try:
                classifier = self._load(folder)
            except BaseException:
                if entry.dir is None:  # a broken download is fetched again next time
                    shutil.rmtree(folder, ignore_errors=True)
                raise
            self._loaded[model_id] = classifier
            return classifier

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

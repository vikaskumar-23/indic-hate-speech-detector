"""Cooperative lock for the single GPU shared by several projects on this machine.

``mkdir`` is atomic, so whoever creates the lock directory owns the GPU until it
is removed. Set ``GPU_LOCK_DIR`` to override the default location. A lock left
behind by a crash (power loss, killed process) must be removed by hand after
checking that the pid in ``owner.txt`` is no longer running.
"""

import os
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from indic_hate_ml.paths import REPO_DIR

DEFAULT_LOCK_DIR = Path(os.environ.get("GPU_LOCK_DIR", REPO_DIR.parent / ".gpu.lock.d"))
OWNER = "indic-hate-speech-detector"


@contextmanager
def gpu_lock(
    lock_dir: Path = DEFAULT_LOCK_DIR, owner: str = OWNER, poll_seconds: float = 120
) -> Iterator[None]:
    while True:
        try:
            lock_dir.mkdir()
            break
        except FileExistsError:
            try:
                who = (lock_dir / "owner.txt").read_text().strip()
            except OSError:  # released, or not written yet, between mkdir and read
                who = "unknown"
            print(f"GPU busy ({who}); retrying in {poll_seconds:.0f}s", flush=True)
            time.sleep(poll_seconds)
    started = datetime.now().isoformat(timespec="seconds")
    (lock_dir / "owner.txt").write_text(f"{owner} since {started} pid {os.getpid()}\n")
    try:
        yield
    finally:
        shutil.rmtree(lock_dir, ignore_errors=True)

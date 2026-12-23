import threading
import time
from pathlib import Path

from indic_hate_ml.gpu_lock import gpu_lock


def test_lock_writes_owner_and_is_removed_after_use(tmp_path: Path) -> None:
    lock_dir = tmp_path / ".gpu.lock.d"
    with gpu_lock(lock_dir=lock_dir, owner="test-project"):
        assert "test-project" in (lock_dir / "owner.txt").read_text()
    assert not lock_dir.exists()


def test_lock_is_released_when_the_job_fails(tmp_path: Path) -> None:
    lock_dir = tmp_path / ".gpu.lock.d"
    try:
        with gpu_lock(lock_dir=lock_dir):
            raise RuntimeError("training crashed")
    except RuntimeError:
        pass
    assert not lock_dir.exists()


def test_lock_waits_for_the_current_holder(tmp_path: Path) -> None:
    lock_dir = tmp_path / ".gpu.lock.d"
    lock_dir.mkdir()
    (lock_dir / "owner.txt").write_text("other-project")
    threading.Timer(0.2, lambda: (lock_dir / "owner.txt").unlink() or lock_dir.rmdir()).start()
    start = time.monotonic()
    with gpu_lock(lock_dir=lock_dir, poll_seconds=0.05):
        assert time.monotonic() - start >= 0.2

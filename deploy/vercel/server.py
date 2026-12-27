"""Vercel entrypoint: the FastAPI app from api/, with paths next to this file.

The model is too large to bundle (see build.py), so a cold start downloads it from the Hub at
the pinned revision into /tmp, the only writable folder. A local `./model` (LOCAL_MODEL_DIR at
build time) is used instead when present.

With a MODELS environment variable (a JSON list of {id, label, version, repo, revision}), visitors
can choose between models: the first is the default and is downloaded at a cold start, the others
the first time someone chooses them, one at a time (see api/app/registry.py).
"""

import ctypes
import gc
import os
import time
from pathlib import Path

from app.config import Settings
from app.main import create_app
from fetch_model import fetch

HERE = Path(__file__).resolve().parent
paths = {"reports_dir": HERE / "reports", "web_dist_dir": HERE / "web_dist"}
model_dir = HERE / "model"


def logged_fetch(repo: str, revision: str, target: Path) -> None:
    """Download a model; log the time and the function's memory (limit 2 GB).

    The old model is freed by now, but the C allocator keeps freed memory for later, so without
    the trim the memory in use grows with every switch.
    """
    import resource  # Linux only, like the function

    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    held = int(Path("/proc/self/statm").read_text().split()[1]) * resource.getpagesize() / 2**20
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KB on Linux
    started = time.perf_counter()
    fetch(repo, revision, target)
    seconds = time.perf_counter() - started
    memory = f"{held:.0f} MB in use before it, peak {peak:.0f} MB"
    print(f"{target.stem} downloaded in {seconds:.1f} s; {memory}", flush=True)


if os.environ.get("MODELS"):
    app = create_app(Settings(**paths), fetch=logged_fetch)
elif not (model_dir / "model.onnx").exists():
    model_dir = Path("/tmp/model")
    # The last file fetched, so a download cut off half-way is not taken for a complete model.
    if not (model_dir / "model_meta.json").exists():
        started = time.perf_counter()
        fetch(os.environ["MODEL_REPO"], os.environ["MODEL_REVISION"], model_dir)
        print(f"model downloaded in {time.perf_counter() - started:.1f} s", flush=True)

if not os.environ.get("MODELS"):
    app = create_app(Settings(model_dir=model_dir, **paths))

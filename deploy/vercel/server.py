"""Vercel entrypoint: the FastAPI app from api/, with paths next to this file.

The model is too large to bundle (see build.py), so a cold start downloads it from the Hub at
the pinned revision into /tmp, the only writable folder. A local `./model` (LOCAL_MODEL_DIR at
build time) is used instead when present.

With a MODELS environment variable (a JSON list of {id, label, version, repo, revision}), visitors
can choose between models: the first is the default and is downloaded at a cold start, the others
the first time someone chooses them, one at a time (see api/app/registry.py).
"""

import os
import time
from pathlib import Path

from app.config import Settings
from app.main import create_app
from fetch_model import fetch

HERE = Path(__file__).resolve().parent
paths = {"reports_dir": HERE / "reports", "web_dist_dir": HERE / "web_dist"}
model_dir = HERE / "model"
if os.environ.get("MODELS"):
    app = create_app(Settings(**paths), fetch=fetch)
elif not (model_dir / "model.onnx").exists():
    model_dir = Path("/tmp/model")
    if not (model_dir / "model.onnx").exists():
        started = time.perf_counter()
        fetch(os.environ["MODEL_REPO"], os.environ["MODEL_REVISION"], model_dir)
        print(f"model downloaded in {time.perf_counter() - started:.1f} s", flush=True)

if not os.environ.get("MODELS"):
    app = create_app(Settings(model_dir=model_dir, **paths))

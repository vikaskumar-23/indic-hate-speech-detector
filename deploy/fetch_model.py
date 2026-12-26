"""Download the serving bundle from the Hugging Face Hub.

The Vercel function (deploy/vercel/server.py) calls ``fetch`` at a cold start; ``main`` is the
same download for the Docker image kept for reference (deploy/space). Reads MODEL_REPO and
MODEL_REVISION (a commit id, so a new model is never mixed with an old one) and, for a private
repo, a token. With MODEL_REPO empty ``main`` does nothing, so CI can build without the model.
"""

import os
import shutil
import sys
import urllib.request
from pathlib import Path

FILES = ("model.onnx", "tokenizer.json", "model_meta.json")


def _download(request: urllib.request.Request, out: Path) -> None:
    # A connection that closes early looks like the end of the file, so compare the sizes.
    with urllib.request.urlopen(request, timeout=60) as response, out.open("wb") as file:
        shutil.copyfileobj(response, file, 1 << 20)
        announced = response.headers.get("Content-Length")
    size = out.stat().st_size
    if announced is not None and size != int(announced):
        raise OSError(f"{out.stem}: got {size} of {announced} bytes")


def fetch(repo: str, revision: str, target: Path, token: str = "") -> None:
    """Download the bundle files into `target`. Each file is streamed to a temporary name and
    renamed when complete, so an interrupted download never leaves a truncated model. A download
    that fails is tried once more."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    target.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        request = urllib.request.Request(
            f"https://huggingface.co/{repo}/resolve/{revision}/{name}", headers=headers
        )
        partial = target / f"{name}.partial"
        try:
            _download(request, partial)
        except OSError as error:  # also URLError and timeouts
            print(f"trying {name} again: {error}", flush=True)
            _download(request, partial)
        partial.replace(target / name)
        print(f"fetched {name} ({(target / name).stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    repo = os.environ.get("MODEL_REPO", "").strip()
    revision = os.environ.get("MODEL_REVISION", "").strip() or "main"
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "/app/model")
    if not repo:
        print("MODEL_REPO is empty; building without a model.")
        return
    token_file = Path("/run/secrets/HF_TOKEN")
    token = token_file.read_text().strip() if token_file.exists() else ""
    fetch(repo, revision, target, token)


if __name__ == "__main__":
    main()

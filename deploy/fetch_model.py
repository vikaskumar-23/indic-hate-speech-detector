"""Download the serving bundle from the Hugging Face Hub during the Docker build.

Reads MODEL_REPO and MODEL_REVISION (a commit id, so a new model always busts the
Docker layer cache) from the environment and, if present, a token from the
HF_TOKEN build secret (needed only for a private model repo). With MODEL_REPO
empty it does nothing, so CI can build the image without the model.
"""

import os
import shutil
import sys
import urllib.request
from pathlib import Path

FILES = ("model.onnx", "tokenizer.json", "model_meta.json")


def fetch(repo: str, revision: str, target: Path, token: str = "") -> None:
    """Download the bundle files into `target`. Each file is streamed to a temporary name and
    renamed when complete, so an interrupted download never leaves a truncated model."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    target.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        request = urllib.request.Request(
            f"https://huggingface.co/{repo}/resolve/{revision}/{name}", headers=headers
        )
        partial = target / f"{name}.partial"
        with urllib.request.urlopen(request, timeout=600) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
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

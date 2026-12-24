"""Vercel build step: put the API code, reports, model and built web app next to server.py.

Runs after Vercel installs pyproject.toml's dependencies. The model comes from the Hub at
the commit pinned in MODEL_REVISION (deploy/fetch_model.py). Set LOCAL_MODEL_DIR to copy a
local serving bundle instead, to assemble and measure the bundle without downloading.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REPORTS = ("metrics.json", "parity.json", "data/split_report_v2.json", "data/hindi_audit.json")
MODEL_FILES = ("model.onnx", "tokenizer.json", "model_meta.json")


def replace_tree(src: Path, dst: Path) -> None:
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "tests"))


def main() -> None:
    replace_tree(REPO / "api" / "app", HERE / "app")
    replace_tree(REPO / "packages" / "indic-text" / "src" / "indic_text", HERE / "indic_text")
    shutil.rmtree(HERE / "reports", ignore_errors=True)
    for name in REPORTS:
        (HERE / "reports" / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / "ml" / "reports" / name, HERE / "reports" / name)

    npm = shutil.which("npm") or "npm"
    subprocess.run([npm, "ci"], cwd=REPO / "web", check=True)
    subprocess.run([npm, "run", "build"], cwd=REPO / "web", check=True)
    replace_tree(REPO / "web" / "dist", HERE / "web_dist")

    model = HERE / "model"
    if local := os.environ.get("LOCAL_MODEL_DIR"):
        model.mkdir(exist_ok=True)
        for name in MODEL_FILES:
            shutil.copy2(Path(local) / name, model / name)
    else:
        subprocess.run(
            [sys.executable, str(REPO / "deploy" / "fetch_model.py"), str(model)], check=True
        )
        if not (model / "model.onnx").exists():
            raise SystemExit("MODEL_REPO is not set, so the deployment would have no model.")


if __name__ == "__main__":
    main()

"""Vercel build step: put the API code, reports, model fetcher and built web app next to
server.py.

Runs after Vercel installs pyproject.toml's dependencies. The model is NOT bundled. With it, the
first deploy failed: "Total bundle size (302.93 MB) exceeds the maximum function size (225 MB)
even after optimizing dependencies" (LAMBDA_SIZE_EXCEEDED, build log of 24 Dec 2026). The model
alone is 250 MB, so server.py downloads it from the Hub (pinned MODEL_REVISION) into /tmp at a
cold start. Set LOCAL_MODEL_DIR to copy a local serving bundle into ./model for local runs.
"""

import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REPORTS = (
    "metrics.json",
    "parity.json",
    "threshold_sensitivity.json",
    "data/split_report_v2.json",
    "data/hindi_audit.json",
    "v3/golive_check.json",
    "v3/golive_nohx.json",
    "v3/latin_cutoff.json",
)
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

    shutil.copy2(REPO / "deploy" / "fetch_model.py", HERE / "fetch_model.py")
    if local := os.environ.get("LOCAL_MODEL_DIR"):
        model = HERE / "model"
        model.mkdir(exist_ok=True)
        for name in MODEL_FILES:
            shutil.copy2(Path(local) / name, model / name)
    elif not os.environ.get("MODEL_REPO"):
        raise SystemExit("MODEL_REPO is not set, so the deployment would have no model.")


if __name__ == "__main__":
    main()

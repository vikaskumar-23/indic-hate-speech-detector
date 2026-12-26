"""Publish the serving bundle to the Hugging Face Hub and deploy the Docker Space.

    uv run python scripts/deploy_hf.py --secrets-file ../.secrets.env [--model-only]

Needs HF_TOKEN (write access) and, for the YouTube scanner, YOUTUBE_API_KEY, read
from the environment or the secrets file. Secret values are never printed.

--model-only uploads the model and prints the MODEL_REPO / MODEL_REVISION pair that the
Vercel build pins (deploy/vercel). Hugging Face now asks for a paid plan to run Docker
Spaces, so the Space part is kept for reference (decision 13 in docs/decisions.md).
A new model repo is created private; downloading it without a token needs it public.
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from huggingface_hub import HfApi
from publish_bundle import CONSTRAINT_TERMS

REPO = Path(__file__).resolve().parents[1]
MODEL_REPO_NAME = "indic-hate-speech-muril-onnx"
SPACE_NAME = "indic-hate-speech-detector"
SERVING_FILES = ("model.onnx", "tokenizer.json", "model_meta.json")
SPACE_PATHS = (
    "Dockerfile",
    ".dockerignore",
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    "packages/indic-text",
    "api/pyproject.toml",
    "api/app",
    "ml/pyproject.toml",
    "ml/reports",
    "deploy/fetch_model.py",
    "web",
)
SKIP_PARTS = {"tests"}


def load_secrets(path: Path | None) -> dict[str, str]:
    values = {k: os.environ.get(k, "") for k in ("HF_TOKEN", "YOUTUBE_API_KEY")}
    if path and path.exists():
        for line in path.read_text("utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() in values and not values[key.strip()]:
                values[key.strip()] = value.strip()
    return values


def model_card(user: str) -> str:
    metrics = json.loads((REPO / "ml/reports/metrics.json").read_text("utf-8"))
    parity = json.loads((REPO / "ml/reports/parity.json").read_text("utf-8"))
    primary = metrics["models"][metrics["primary_model"]]
    test = primary["test"]
    rows = "\n".join(
        f"| {name} | {test['by_language'][code]['macro_f1']:.3f} |"
        for code, name in metrics["languages"].items()
    )
    int8 = parity["variants"]["onnx_int8"]
    agreement = parity["agreement"]["onnx_int8_vs_pytorch"]["label_agreement_pct"]
    return f"""---
license: cc-by-nc-sa-4.0
language: [en, hi, mr, bn]
pipeline_tag: text-classification
base_model: google/muril-base-cased
tags: [hate-speech, offensive-language, indic, onnx, 8-bit]
---

# MuRIL hate/offensive speech classifier (8-bit ONNX)

`google/muril-base-cased` fine-tuned to label comments in English, Hindi, Marathi and Bengali as
hateful or offensive (1) or not (0), exported to ONNX with 8-bit weights for CPU serving.
The project's web app (FastAPI + ONNX Runtime on CPU) used it as the default model until
26 December 2026. The default is now
[XLM-R v3](https://huggingface.co/{user}/indic-hate-speech-xlmr-v3-onnx), and this model stays in
the site's model chooser.

Test set: {metrics["test_set"]["rows"]:,} held-out comments. The 8-bit model's decision
threshold is {parity["thresholds"]["onnx_int8"]:.3f}, tuned on validation data
(`model_meta.json`).

| Language | Test macro-F1 (PyTorch) |
|---|---|
{rows}
| **Overall** | **{test["overall"]["macro_f1"]:.3f}** |

This 8-bit ONNX file: {int8["size_mb"]:.0f} MB, test macro-F1 {int8["test_macro_f1"]:.3f},
label agreement with PyTorch {agreement:.2f}%.
Full numbers are in `metrics.json` and `parity.json`.

**Intended use:** helping human moderators prioritise review. Not for automatic bans.
**Licence:** CC BY-NC-SA 4.0, chosen by this project because several training datasets are
non-commercial or share-alike. For research and non-commercial use only.

{CONSTRAINT_TERMS}

**Known weak spots:** English is the weakest language (see the table); Hindi, Marathi and Bengali
typed in Latin letters are barely in the test set, so that weakness is not measured; sarcasm,
reclaimed words and dialects. The positive class merges what the source datasets call hate,
offensive, abusive and profane.

**Label checks.** The author, with friends, checked all 14,992 English comments (training,
validation and test). No training label was changed because of that check. In the original Hindi
data, an AI first pass judged 80 of 200 sampled labels wrong (40%); the author then checked 50 of
those rows, with that pass's label preselected, and agreed with all 50. The Hindi training data was
rebuilt from other sources before this model was trained.
"""


def stage_space(target: Path) -> None:
    """Copy only git-tracked serving files, so local files such as .env never reach the Space."""
    tracked = subprocess.run(
        ["git", "ls-files", "--", *SPACE_PATHS],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    for relative in tracked:
        if SKIP_PARTS & set(Path(relative).parts):
            continue
        (target / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / relative, target / relative)
    shutil.copy2(REPO / "deploy/space/README.md", target / "README.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--secrets-file", type=Path)
    parser.add_argument(
        "--model-only",
        action="store_true",
        help="upload the model and print the revision to pin (MODEL_REVISION); no Space",
    )
    args = parser.parse_args()
    secrets = load_secrets(args.secrets_file)
    if not secrets["HF_TOKEN"]:
        raise SystemExit("HF_TOKEN is empty; add a write token before deploying.")
    api = HfApi(token=secrets["HF_TOKEN"])
    user = api.whoami()["name"]

    model_repo = f"{user}/{MODEL_REPO_NAME}"
    # Visibility of an existing repo is left as it is (decision 11 in docs/decisions.md).
    api.create_repo(model_repo, repo_type="model", private=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        for name in SERVING_FILES:
            shutil.copy2(REPO / "ml/artifacts/serving" / name, staging / name)
        for name in ("metrics.json", "parity.json"):
            shutil.copy2(REPO / "ml/reports" / name, staging / name)
        (staging / "README.md").write_text(model_card(user), "utf-8")
        commit = api.upload_folder(
            repo_id=model_repo, folder_path=staging, commit_message="Upload model"
        )
    print(f"model: https://huggingface.co/{model_repo} (revision {commit.oid[:8]})")
    if args.model_only:
        print(f"MODEL_REPO={model_repo}\nMODEL_REVISION={commit.oid}")
        return

    space_repo = f"{user}/{SPACE_NAME}"
    api.create_repo(space_repo, repo_type="space", space_sdk="docker", private=False, exist_ok=True)
    api.add_space_variable(space_repo, "MODEL_REPO", model_repo)
    api.add_space_variable(space_repo, "MODEL_REVISION", commit.oid)
    if secrets["YOUTUBE_API_KEY"]:
        api.add_space_secret(space_repo, "YOUTUBE_API_KEY", secrets["YOUTUBE_API_KEY"])
    else:
        print("YOUTUBE_API_KEY is empty; the YouTube tab will report that it is not configured.")
    with tempfile.TemporaryDirectory() as tmp:
        stage_space(Path(tmp))
        api.upload_folder(
            repo_id=space_repo,
            repo_type="space",
            folder_path=tmp,
            commit_message="Deploy serving code",
            delete_patterns=["api/**", "web/**", "packages/**", "ml/**", "deploy/**"],
        )
    print(f"space: https://huggingface.co/spaces/{space_repo}")
    print(f"app:   https://{user.lower()}-{SPACE_NAME}.hf.space")


if __name__ == "__main__":
    main()

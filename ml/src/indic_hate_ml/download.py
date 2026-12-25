"""Fetch the public Hindi sources (pinned revisions) and verify every raw file.

    uv run python -m indic_hate_ml.download

The four original CSVs cannot be downloaded from one place; copy them into
``ml/data/raw/`` first (see ``ml/data/raw/SOURCES.md``). This script checks
their checksums so a different copy is caught before training.
"""

import hashlib
import sys
import urllib.request
from dataclasses import dataclass

from indic_hate_ml.paths import RAW_DIR

_LLAMALENS = (
    "https://huggingface.co/datasets/QCRI/LlamaLens-Hindi/resolve/"
    "f5a1ded673989957ad50f2fbd487ec15b7a2736b/Hindi-Hostility-Detection-CONSTRAINT-2021"
)
_MACD = "https://raw.githubusercontent.com/ShareChatAI/MACD/41cba9bd44a70fabeb93fdaf1e75d80876b89666/dataset"
_HATECHECKHIN = "https://raw.githubusercontent.com/hate-alert/hatecheckhin/41e3571824e856ddd3689b2d343ca1c203a6fd0a"
# Data version v3 (romanised Hindi/Urdu and English).
_RUHSOLD = "https://raw.githubusercontent.com/haroonshakeel/roman_urdu_hate_speech/f2f66aa38f59c71254fae57649ada9aeb5d9d1bd"
_HATECHECK = "https://raw.githubusercontent.com/paul-rottger/hatecheck-data/3490854f969111a32c55c05f0d9788b471337fa9"
_HATEXPLAIN = "https://raw.githubusercontent.com/hate-alert/HateXplain/01d742279dac941981f53806154481c0e15ee686/Data"
_RUT = (
    "https://huggingface.co/datasets/hafiz-hassaan-saeed/Roman-Urdu-Toxic-Corpus/resolve/"
    "87561e5d70cce3f4018111ac6fcf5655cf8c68fb"
)


@dataclass(frozen=True)
class RawFile:
    path: str
    sha256: str
    url: str | None = None


RAW_FILES = (
    RawFile("english.csv", "5ffa3b32da703d7d07735a46c0fade33189e97395148a4ee9e61a65762999244"),
    RawFile("hindi.csv", "77c84cfa80fb774a377b73a9ae5f9c8fd52890705d95aecaaef9d05ab5dac3d0"),
    RawFile("marathi.csv", "d1e7294783324368b470be5bb2b5d29ca24667b7a5478ede510208e0192901e6"),
    RawFile("bangla.csv", "9b14cb70f160596a2b893d1f05fc9b935ebe7ba31912b77466aa0ccab8413c24"),
    RawFile(
        "constraint2021/train.json",
        "793141a2d65d5c5ad06a19bd223ea2edd3de8d8ee2421bce3aada494303363ec",
        f"{_LLAMALENS}/train.json",
    ),
    RawFile(
        "constraint2021/dev.json",
        "07a0e7353c74148248a8c23341b2eb2981272aeb9c6b1f55b5c4a7e9fc653c16",
        f"{_LLAMALENS}/dev.json",
    ),
    RawFile(
        "constraint2021/test.json",
        "e33926e947b58fbb5750fdfde69a6db850a1d72cc9df1783ae483faaf194c2c1",
        f"{_LLAMALENS}/test.json",
    ),
    RawFile(
        "macd/hindi_train.csv",
        "0e06191c664d58da337a8142fbfe097263317751d222c887dadb9423945230cd",
        f"{_MACD}/hindi_train.csv",
    ),
    RawFile(
        "macd/hindi_val.csv",
        "a0d21a4c3319817932d0770ed1fa26bb0adb7b26d2f3d807a567ac4126bc290a",
        f"{_MACD}/hindi_val.csv",
    ),
    RawFile(
        "macd/hindi_test.csv",
        "12e80612bd1891960de9e77b3bb5730a6aa8831a295e6ae615f816f67338dd38",
        f"{_MACD}/hindi_test.csv",
    ),
    RawFile(
        "hatecheckhin/monolingual_functionalities.csv",
        "0e36b4fa33b146ac4e6f251cf2a714efc6776d903a3d9842936d2594d4c0a78c",
        f"{_HATECHECKHIN}/monolingual_functionalities.csv",
    ),
    RawFile(
        "ruhsold/task_1_train.tsv",
        "6236116609a80aaf6b9c7fab8f8d236b148d4638c6255a178c0d79d7766aa3b4",
        f"{_RUHSOLD}/task_1_train.tsv",
    ),
    RawFile(
        "ruhsold/task_1_validation.tsv",
        "eff8a097b0d8974bec2158b8e0512b43537cbf796c828ca64fd3841fc8dee0cb",
        f"{_RUHSOLD}/task_1_validation.tsv",
    ),
    RawFile(
        "ruhsold/task_1_test.tsv",
        "c08a90dd63e35a0eb3737c90f7bc09917b2832e56ffab8b37fff89499a419fe2",
        f"{_RUHSOLD}/task_1_test.tsv",
    ),
    RawFile(
        "hatecheck/test_suite_cases.csv",
        "ecf0dc1e93fccc90b6f880e632b19e635c0f0a68b3157915a9e20b6938f121cf",
        f"{_HATECHECK}/test_suite_cases.csv",
    ),
    RawFile(
        "hatexplain/dataset.json",
        "63bb3340fee0ec469b09690d04cb68f7c187787dd8b83807f071892c084967fb",
        f"{_HATEXPLAIN}/dataset.json",
    ),
    RawFile(
        "rut/RUT.parquet",
        "921aba2d95511917887f0246f718b0371cd7912378ac0fb83110bfac6744e675",
        f"{_RUT}/RUT.parquet",
    ),
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_and_verify() -> list[str]:
    """Download missing remote files, then return a list of problems (empty = all good)."""
    problems = []
    for raw in RAW_FILES:
        target = RAW_DIR / raw.path
        if not target.exists() and raw.url:
            with urllib.request.urlopen(raw.url, timeout=300) as response:
                data = response.read()
            if _sha256(data) != raw.sha256:
                problems.append(f"{raw.path}: downloaded file has an unexpected checksum")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if not target.exists():
            problems.append(f"{raw.path}: missing, copy it into {RAW_DIR}")
        elif _sha256(target.read_bytes()) != raw.sha256:
            problems.append(f"{raw.path}: checksum differs from the documented file")
    return problems


def main() -> None:
    problems = fetch_and_verify()
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        sys.exit(1)
    print(f"All {len(RAW_FILES)} raw files present and verified in {RAW_DIR}")


if __name__ == "__main__":
    main()

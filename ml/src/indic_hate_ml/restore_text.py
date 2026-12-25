"""Keep other people's comment text out of git: label files without text, and a restore step.

    uv run python -m indic_hate_ml.restore_text          # labels/ + downloads -> v3/*.csv
    uv run python -m indic_hate_ml.restore_text --strip  # v3/*.csv -> labels/ (after a rebuild)

The review, test and doubtful files mix rows from public datasets (MACD, CONSTRAINT-2021,
Mody et al., HateXplain, Roman Urdu Toxic, RUHSOLD, HateCheck, HateCheckHIn) with our own
synthetic rows. Git keeps only ml/data/v3/labels/<name>.csv: the same columns minus ``text``.
The full files, with the text, are rebuilt in ml/data/v3/ (ignored by git) from the processed v3
splits, the synthetic CSV and the raw downloads, matched by row id. Every reader keeps using the
full files.
"""

import argparse

import pandas as pd

from indic_hate_ml.paths import PROCESSED_DIR
from indic_hate_ml.review_set import V3_DIR, _english, _hindi, _romanised, _row_id
from indic_hate_ml.synthetic import OUT as SYNTHETIC_CSV

LABELS_DIR = V3_DIR / "labels"
FILES = (
    "doubtful_all.csv",
    "doubtful_batch_1.csv",
    "everyday_test.csv",
    "romanised_test.csv",
    "review_batch.csv",
    "review_answers_labels-1.csv",
    "review_answers_doubtful-1.csv",
)


def text_by_id() -> dict[str, str]:
    texts: dict[str, str] = {}
    for split in ("train", "val", "test"):
        df = pd.read_parquet(PROCESSED_DIR / "v3" / f"{split}.parquet", columns=["id", "text"])
        texts.update(zip(df["id"], df["text"], strict=True))
    synthetic = pd.read_csv(SYNTHETIC_CSV)
    texts.update(zip(synthetic["id"], synthetic["text"], strict=True))
    # The probe and romanised test ids are hashes of the raw text (review_set._row_id).
    for pool in (_english(), _hindi(), _romanised()):
        for text in pool["text"]:
            texts[_row_id("eday", text)] = text
            texts[_row_id("rom", text)] = text
    return texts


def restore() -> None:
    texts = text_by_id()
    for name in FILES:
        labels = pd.read_csv(LABELS_DIR / name, dtype=str, keep_default_na=False)
        missing = sorted(set(labels["id"]) - texts.keys())
        if missing:
            raise SystemExit(f"{name}: {len(missing)} ids not found, e.g. {missing[:3]}")
        labels.insert(1, "text", labels["id"].map(texts))
        labels.to_csv(V3_DIR / name, index=False)
        print(f"restored {name}: {len(labels)} rows")


def strip() -> None:
    LABELS_DIR.mkdir(exist_ok=True)
    for name in FILES:
        full = pd.read_csv(V3_DIR / name, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        full.drop(columns="text").to_csv(LABELS_DIR / name, index=False)
        print(f"wrote labels/{name}: {len(full)} rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--strip", action="store_true", help="write labels/ from the full files")
    args = parser.parse_args()
    strip() if args.strip else restore()


if __name__ == "__main__":
    main()

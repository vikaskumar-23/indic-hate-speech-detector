"""Build data version v3 (or v3s, with the author-checked synthetic rows) on top of v2.

    uv run python -m indic_hate_ml.prepare_v3 [--with-synthetic ml/data/v3/review_answers.csv]

v2's rows are copied unchanged, in their v2 splits, so every v2 test row stays a test row and v2
and v3 models are scored on the same frozen test files. New rows:
- Roman Urdu Toxic and HateXplain, cleaned, deduplicated and split by the same hash rule; any row
  that matches a v2 row or a row of the held-out test sets (RUHSOLD, HateCheck, HateCheckHIn, the
  v3 test files) is dropped, so nothing leaks into training;
- romanised copies of ROMANISED_COPIES Hindi rows from v2's train and validation splits, each in
  its original's split (never test), with varied spellings;
- with --with-synthetic, the synthetic rows with the author's labels, training split only.
Validation then has a "rom" group of its own (Roman Urdu validation rows and romanised copies).
"""

import argparse
import hashlib
import json
import random

import pandas as pd
from indic_text import clean_text, detect_script, match_key

from indic_hate_ml.paths import ML_DIR, PROCESSED_DIR, RAW_DIR, REPORTS_DIR
from indic_hate_ml.prepare_data import SPLITS, build_splits
from indic_hate_ml.review_set import V3_DIR, _english, _hindi, _romanised
from indic_hate_ml.romanise import romanise
from indic_hate_ml.sources import (
    ROMANISED_COPIES,
    VERSION_DESCRIPTIONS,
    load_hatexplain,
    load_rut,
    load_synthetic,
)
from indic_hate_ml.synthetic import OUT as SYNTHETIC_CSV

COLUMNS = ["id", "text", "label", "language", "source", "script", "near_dup"]
SEED = 2026


def held_out_keys() -> set[str]:
    """Every row of the sources kept for testing, plus the frozen v3 test files."""
    keys = set()
    for frame in (_english(), _hindi(), _romanised()):
        keys |= {match_key(clean_text(t)) for t in frame["text"]}
    for name in ("everyday_test.csv", "romanised_test.csv"):
        keys |= {match_key(clean_text(t)) for t in pd.read_csv(V3_DIR / name)["text"]}
    return keys


def _key(text: str) -> str:
    return match_key(text)


def romanised_copies(v2: pd.DataFrame, taken: set[str], n: int, seed: int = SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    hindi = v2[(v2["language"] == "hi") & v2["split"].isin(["train", "val"])]
    picked = hindi.sample(min(n, len(hindi)), random_state=seed)
    rows = []
    for _, row in picked.iterrows():
        text = clean_text(romanise(row["text"], rng))
        key = match_key(text)
        if not key or key in taken or detect_script(text) != "Latin":
            continue
        taken.add(key)
        rows.append(
            {
                "id": hashlib.sha1(("rom:" + key).encode()).hexdigest()[:12],
                "text": text,
                "label": row["label"],
                "language": "rom",
                "source": "romanised_copy",
                "script": "Latin",
                "near_dup": False,
                "split": row["split"],
            }
        )
    return pd.DataFrame(rows)


def prepare(with_synthetic: str | None = None) -> dict:
    version = "v3s" if with_synthetic else "v3"
    v2 = pd.concat(
        [
            pd.read_parquet(PROCESSED_DIR / "v2" / f"{split}.parquet").assign(split=split)
            for split in SPLITS
        ],
        ignore_index=True,
    )
    v2_keys = {_key(t) for t in v2["text"]}
    blocked = v2_keys | held_out_keys()

    extra = pd.concat([load_rut(RAW_DIR, blocked), load_hatexplain(RAW_DIR)], ignore_index=True)
    if with_synthetic:
        extra = pd.concat(
            [extra, load_synthetic(SYNTHETIC_CSV, ML_DIR.parent / with_synthetic)],
            ignore_index=True,
        )
    new, build_report = build_splits(extra)
    dropped_overlap = int(new["key"].isin(blocked).sum())
    new = new[~new["key"].isin(blocked)]
    new.loc[new["source"] == "synthetic", "split"] = "train"  # synthetic rows train only

    taken = blocked | set(new["key"])
    copies = romanised_copies(v2, taken, ROMANISED_COPIES)
    df = pd.concat([v2, new[[*COLUMNS, "split"]], copies], ignore_index=True)

    out_dir = PROCESSED_DIR / version
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        df.loc[df["split"] == split, COLUMNS].to_parquet(out_dir / f"{split}.parquet", index=False)
    counts = df.groupby(["split", "language", "label"]).size()
    report = {
        "version": version,
        "description": VERSION_DESCRIPTIONS[version],
        "built_on": "v2 rows unchanged, in their v2 splits",
        "new_rows_dropped_as_v2_or_test_duplicates": dropped_overlap,
        "new_source_duplicates": build_report["duplicates"],
        "rows_by_source_and_split": df.groupby(["source", "split"])
        .size()
        .unstack(fill_value=0)
        .astype(int)
        .to_dict(orient="index"),
        "rows": {
            split: {
                lang: {str(label): int(counts.get((split, lang, label), 0)) for label in (0, 1)}
                for lang in sorted(df["language"].unique())
            }
            for split in SPLITS
        },
        "romanised_short_rows_train": int(
            (
                (df["split"] == "train")
                & (df["language"] == "rom")
                & (df["text"].str.split().str.len() <= 5)
            ).sum()
        ),
    }
    path = REPORTS_DIR / "data" / f"split_report_{version}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--with-synthetic", help="the review page's exported answers CSV")
    report = prepare(parser.parse_args().with_synthetic)
    print(json.dumps({k: report[k] for k in ("rows_by_source_and_split", "rows")}, indent=1))


if __name__ == "__main__":
    main()

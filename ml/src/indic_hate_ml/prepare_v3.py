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


def synthetic_rows(answers_csv: str) -> pd.DataFrame:
    """The synthetic rows as training rows (label rule in sources.load_synthetic)."""
    df = load_synthetic(SYNTHETIC_CSV, ML_DIR.parent / answers_csv)
    text = df["raw"].map(clean_text)
    return pd.DataFrame(
        {
            "id": text.map(lambda t: hashlib.sha1(("syn:" + t).encode()).hexdigest()[:12]),
            "text": text,
            "label": df["label"],
            "language": df["language"],
            "source": "synthetic",
            "script": text.map(detect_script),
            "near_dup": False,
        }
    )


def _with_weights(df: pd.DataFrame) -> pd.DataFrame:
    """Rows without a weight (everything but the copies) count once."""
    if "weight" not in df:
        return df.assign(weight=1.0)
    return df.assign(weight=df["weight"].fillna(1.0))


def all_romanised(train: pd.DataFrame, taken: set[str], seed: int = SEED) -> pd.DataFrame:
    """Every Hindi training row in 2 or 3 spellings. The spellings of one comment share a total
    weight of one, so a comment counts about once however many copies it has."""
    rng = random.Random(seed)
    rows = []
    for _, row in train[train["language"] == "hi"].iterrows():
        spellings = {}
        for _ in range(rng.choice((2, 3))):
            text = clean_text(romanise(row["text"], rng))
            key = match_key(text)
            if key and key not in taken and detect_script(text) == "Latin":
                spellings[key] = text
        taken |= set(spellings)
        for key, text in spellings.items():
            rows.append(
                {
                    "id": hashlib.sha1(("rom:" + key).encode()).hexdigest()[:12],
                    "text": text,
                    "label": row["label"],
                    "language": "rom",
                    "source": "romanised_copy",
                    "script": "Latin",
                    "near_dup": False,
                    "weight": 1 / len(spellings),
                }
            )
    return pd.DataFrame(rows)


def clean_train(train: pd.DataFrame, labels_dir=V3_DIR / "labels") -> pd.DataFrame:
    """The v3-clean rule (written before its scores existed): the author's label on the 100
    reviewed training rows, their "unsure" rows dropped, and every other doubtful row (both
    models' out-of-fold scores confidently against the label, doubtful.py) dropped."""
    answers = pd.read_csv(labels_dir / "review_answers_doubtful-1.csv", encoding="utf-8-sig")
    doubtful = set(pd.read_csv(labels_dir / "doubtful_all.csv", usecols=["id"])["id"])
    decided = answers[answers["reviewer_label"].isin(["hateful", "normal"])]
    unsure = set(answers.loc[answers["reviewer_label"] == "unsure", "id"])
    train = train[~train["id"].isin((doubtful - set(decided["id"])) | unsure)].copy()
    new = decided.set_index("id")["reviewer_label"].map({"hateful": 1, "normal": 0}).to_dict()
    hit = train["id"].isin(new)
    train.loc[hit, "label"] = train.loc[hit, "id"].map(new).astype(train["label"].dtype)
    return train


def build_arm(arm: str, extra_train: pd.DataFrame | None = None, clean: bool = False) -> dict:
    """An arm differs from v3 only in its training rows; validation and test are v3's files.
    With clean=True the v3 training rows are cleaned first (clean_train) and the result is
    written as v3-clean, so romanised copies inherit the corrected labels."""
    v3 = {split: pd.read_parquet(PROCESSED_DIR / "v3" / f"{split}.parquet") for split in SPLITS}
    taken = {match_key(t) for split in SPLITS for t in v3[split]["text"]}
    train = clean_train(v3["train"]) if clean else v3["train"]
    if arm in ("v3-rom", "v3-both"):
        train = pd.concat(
            [train[train["source"] != "romanised_copy"], all_romanised(train, taken)],
            ignore_index=True,
        )
    if arm == "v3-syn2":  # v3-syn plus the pronoun additions (pronoun_arm.py)
        from indic_hate_ml.pronoun_arm import training_rows

        extra_train = pd.concat([extra_train, training_rows()], ignore_index=True)
    if arm in (
        "v3-nohx",
        "v3-syn-nohx",
    ):  # tests whether HateXplain's label definition pulls old English away
        train = train[train["source"] != "hatexplain"]
    if extra_train is not None:
        keys = extra_train["text"].map(match_key)
        train = pd.concat([train, extra_train[~keys.isin(taken)]], ignore_index=True)
    name = "v3-clean" if clean else arm
    out_dir = PROCESSED_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    _with_weights(train)[[*COLUMNS, "weight"]].to_parquet(out_dir / "train.parquet", index=False)
    for split in ("val", "test"):
        v3[split].to_parquet(out_dir / f"{split}.parquet", index=False)
    summary = {
        "arm": name,
        "built_on": arm if clean else "v3",
        "train_rows": len(train),
        "train_rows_by_source": train["source"].value_counts().astype(int).to_dict(),
        "effective_weight_by_source": _with_weights(train)
        .groupby("source")["weight"]
        .sum()
        .round(1)
        .to_dict(),
        "validation_and_test": "identical to v3",
    }
    path = REPORTS_DIR / "data" / f"split_report_{name}.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--with-synthetic", help="the review page's exported answers CSV")
    parser.add_argument(
        "--arm",
        choices=["v3-rom", "v3-syn", "v3-syn2", "v3-nohx", "v3-syn-nohx"],
        help="build a training-data arm on v3",
    )
    args = parser.parse_args()
    if args.arm in ("v3-syn", "v3-syn2", "v3-syn-nohx"):
        answers = args.with_synthetic or "ml/data/v3/review_answers_labels-1.csv"
        print(json.dumps(build_arm(args.arm, synthetic_rows(answers)), indent=1))
        return
    if args.arm:
        print(json.dumps(build_arm(args.arm), indent=1))
        return
    report = prepare(args.with_synthetic)
    print(json.dumps({k: report[k] for k in ("rows_by_source_and_split", "rows")}, indent=1))


if __name__ == "__main__":
    main()

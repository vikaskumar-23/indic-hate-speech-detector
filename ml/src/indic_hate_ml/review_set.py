"""Frozen evaluation sets for data version v3, and the batch the author reviews by hand.

    uv run python -m indic_hate_ml.review_set

Writes, under ml/data/v3/:
- ``everyday_test.csv``: about 500 comments, balanced over English, Hindi (Devanagari) and
  Hindi/Urdu in English letters, both labels, from sources never used for training (HateCheck,
  HateCheckHIn, RUHSOLD). Frozen: never trained or tuned on.
- ``romanised_test.csv``: 1,000 more RUHSOLD tweets, a larger frozen romanised test.
- ``review_batch.csv``: the everyday set plus every synthetic training row, shuffled, for the
  review page (``ml/review/label_review.html``). The ``group`` column names only the language,
  never the source, so it cannot give the proposed label away.

Rows that match any v2 row, synthetic row or each other after ``match_key`` normalisation are
removed, so no comment sits in both a training set and a test set.
"""

import csv
import hashlib

import pandas as pd
from indic_text import clean_text, match_key

from indic_hate_ml.paths import ML_DIR, PROCESSED_DIR, RAW_DIR
from indic_hate_ml.synthetic import OUT as SYNTHETIC_CSV

V3_DIR = ML_DIR / "data" / "v3"
PER_CELL = 84  # rows per language group and label in the everyday set
SEED = 2026
MAX_WORDS = 20  # everyday comments are short

# HateCheck functionalities whose gold label means the same as ours. Non-hateful profanity and
# abuse aimed at a person or a group are "offensive" in our label, so they are left out.
HATECHECK_NORMAL = {
    "counter_quote_nh",
    "counter_ref_nh",
    "ident_neutral_nh",
    "ident_pos_nh",
    "negate_neg_nh",
    "slur_homonym_nh",
    "target_obj_nh",
}
HATECHECKHIN_NORMAL = {9, 15, 18, 19, 20, 21, 22, 23, 24}  # 11 is non-hateful profanity


def _english() -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / "hatecheck" / "test_suite_cases.csv")
    hateful = df["label_gold"].eq("hateful")
    keep = hateful | df["functionality"].isin(HATECHECK_NORMAL)
    return pd.DataFrame(
        {
            "text": df.loc[keep, "test_case"].str.strip(),
            "label": hateful[keep].astype(int),
            "group": "English",
            "source": "hatecheck",
        }
    )


def _hindi() -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / "hatecheckhin" / "monolingual_functionalities.csv")
    hateful = df["label"].eq("hateful")
    keep = hateful | df["functionality"].isin(HATECHECKHIN_NORMAL)
    return pd.DataFrame(
        {
            "text": df.loc[keep, "test_case"].str.strip(),
            "label": hateful[keep].astype(int),
            "group": "Hindi",
            "source": "hatecheckhin",
        }
    )


def _romanised() -> pd.DataFrame:
    """RUHSOLD tweets (all three of its splits), held out of training. Task 1 labels are
    0 = abusive/offensive, 1 = normal, so they are inverted to our convention."""
    frames = [
        pd.read_csv(
            RAW_DIR / "ruhsold" / f"task_1_{split}.tsv",
            sep="\t",
            quoting=3,
            header=None,
            names=["text", "label"],
        )
        for split in ("train", "validation", "test")
    ]
    df = pd.concat(frames, ignore_index=True).dropna()
    df = df[df["label"].astype(str).isin(["0", "1"])]
    return pd.DataFrame(
        {
            "text": df["text"].astype(str).str.strip(),
            "label": 1 - df["label"].astype(int),
            "group": "Hindi/Urdu in English letters",
            "source": "ruhsold",
        }
    )


def _known_keys() -> set[str]:
    keys = set()
    for split in ("train", "val", "test"):
        texts = pd.read_parquet(PROCESSED_DIR / "v2" / f"{split}.parquet")["text"]
        keys |= {match_key(t) for t in texts}  # processed text is already cleaned
    synthetic = pd.read_csv(SYNTHETIC_CSV)
    keys |= {match_key(clean_text(t)) for t in synthetic["text"]}
    return keys


def _row_id(prefix: str, text: str) -> str:
    return f"{prefix}-" + hashlib.sha1(text.encode()).hexdigest()[:10]


def build() -> dict[str, pd.DataFrame]:
    known = _known_keys()
    pools = {"English": _english(), "Hindi": _hindi(), "romanised": _romanised()}
    everyday, romanised_rest = [], None
    for name, pool in pools.items():
        pool = pool.assign(key=pool["text"].map(lambda t: match_key(clean_text(t))))
        pool = pool[pool["key"].str.len() > 0]
        pool = pool[~pool["key"].isin(known)].drop_duplicates("key")
        short = pool[pool["text"].str.split().str.len() <= MAX_WORDS]
        picked = pd.concat(
            [g.sample(min(PER_CELL, len(g)), random_state=SEED) for _, g in short.groupby("label")],
            ignore_index=True,
        )
        everyday.append(picked)
        known |= set(picked["key"])
        if name == "romanised":
            rest = pool[~pool["key"].isin(known) & (pool["text"].str.split().str.len() <= 40)]
            romanised_rest = rest.sample(1000, random_state=SEED)
    everyday_df = pd.concat(everyday, ignore_index=True)
    everyday_df["id"] = [_row_id("eday", t) for t in everyday_df["text"]]
    romanised_rest = romanised_rest.assign(id=[_row_id("rom", t) for t in romanised_rest["text"]])

    synthetic = pd.read_csv(SYNTHETIC_CSV)
    is_latin = synthetic["group"].str.startswith("english")
    review = pd.concat(
        [
            everyday_df.assign(
                proposed_label=everyday_df["label"].map({1: "hateful", 0: "normal"})
            )[["id", "text", "group", "proposed_label"]],
            synthetic.assign(
                group=is_latin.map({True: "English", False: "Hindi/Urdu in English letters"})
            )[["id", "text", "group", "proposed_label"]],
        ],
        ignore_index=True,
    ).sample(frac=1, random_state=SEED)
    return {"everyday": everyday_df, "romanised": romanised_rest, "review": review}


def main() -> None:
    sets = build()
    V3_DIR.mkdir(parents=True, exist_ok=True)
    columns = ["id", "text", "label", "group", "source"]
    sets["everyday"][columns].to_csv(V3_DIR / "everyday_test.csv", index=False)
    sets["romanised"][columns].to_csv(V3_DIR / "romanised_test.csv", index=False)
    sets["review"].to_csv(
        V3_DIR / "review_batch.csv", index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8"
    )
    for name, df in sets.items():
        label = df["label"] if "label" in df else df["proposed_label"]
        print(f"{name}: {len(df)} rows; {label.value_counts().to_dict()}")
    print(sets["everyday"].groupby(["group", "label"]).size().to_string())


if __name__ == "__main__":
    main()

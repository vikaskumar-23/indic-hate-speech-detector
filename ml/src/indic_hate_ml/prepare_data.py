"""Raw CSVs -> cleaned, deduplicated, split parquet files and a split report.

    uv run python -m indic_hate_ml.prepare_data --version v2

Splits come from a salted hash of each row's match key, so every copy of a text
(exact or normalised) always lands in the same split, and the same text gets
the same split in every data version. That keeps test rows comparable across
v1 and v2, which the Hindi before/after comparison relies on.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from indic_text import clean_text, detect_script, match_key
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from indic_hate_ml.paths import PROCESSED_DIR, RAW_DIR, REPORTS_DIR
from indic_hate_ml.sources import LANGUAGES, VERSION_DESCRIPTIONS, DataVersion, load_version

Split = Literal["train", "val", "test"]
SPLITS: tuple[Split, ...] = ("train", "val", "test")
SPLIT_SALT = "indic-hate-2026"
SEED = 42
NEAR_DUP_THRESHOLD = 0.9


def assign_split(key: str, salt: str = SPLIT_SALT) -> Split:
    bucket = int(hashlib.sha1(f"{salt}:{key}".encode()).hexdigest()[:8], 16) % 1000
    if bucket < 800:
        return "train"
    return "val" if bucket < 900 else "test"


def dedupe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop every row of a match-key group whose labels disagree, then keep one
    row per remaining group."""
    labels_per_key = df.groupby("key")["label"].nunique()
    conflicting = labels_per_key[labels_per_key > 1].index
    is_conflict = df["key"].isin(conflicting)
    kept = df[~is_conflict]
    exact = int(kept.duplicated("text").sum())
    stats = {
        "exact_duplicate_rows": exact,
        "normalised_duplicate_rows": int(kept.duplicated("key").sum()) - exact,
        "conflicting_groups": len(conflicting),
        "conflicting_rows": int(is_conflict.sum()),
    }
    return kept.drop_duplicates("key").reset_index(drop=True), stats


def naive_split_leakage(df: pd.DataFrame, seed: int = SEED) -> dict[str, int]:
    """Counterfactual: how many test rows a plain stratified random split
    without deduplication would have shared with train."""
    strata = df["language"] + "_" + df["label"].astype(str)
    train, rest = train_test_split(df, test_size=0.2, stratify=strata, random_state=seed)
    _, test = train_test_split(
        rest, test_size=0.5, stratify=strata.loc[rest.index], random_state=seed
    )
    exact = test["text"].isin(set(train["text"]))
    by_key = test["key"].isin(set(train["key"]))
    return {
        "test_rows": len(test),
        "exact_in_train": int(exact.sum()),
        "normalised_in_train": int((by_key & ~exact).sum()),
    }


def near_duplicate_mask(
    train_texts: pd.Series, texts: pd.Series, threshold: float = NEAR_DUP_THRESHOLD
) -> np.ndarray:
    """True where a text's character n-gram cosine similarity to some training
    text is at least ``threshold`` (catches template and augmentation copies
    that differ by a word)."""
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, dtype=np.float32)
    train_matrix = vectorizer.fit_transform(train_texts)
    matrix = vectorizer.transform(texts)
    best = np.zeros(matrix.shape[0], dtype=np.float32)
    for start in range(0, matrix.shape[0], 512):
        chunk = matrix[start : start + 512] @ train_matrix.T
        best[start : start + 512] = chunk.max(axis=1).toarray().ravel()
    return best >= threshold


def _label_counts(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    counts = df.groupby(["language", "label"]).size()
    return {
        lang: {str(label): int(counts.get((lang, label), 0)) for label in (0, 1)}
        for lang in LANGUAGES
        if lang in df["language"].values
    }


def build_splits(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean, drop empties, dedupe and split a loaded data version."""
    df = df.assign(text=df["raw"].map(clean_text), key=df["raw"].map(match_key))
    empty = df["key"] == ""
    report: dict = {
        "raw_rows": _label_counts(df),
        "empty_after_cleaning": df[empty].groupby("language").size().astype(int).to_dict(),
    }
    df = df[~empty]
    report["naive_split_counterfactual"] = naive_split_leakage(df)
    df, report["duplicates"] = dedupe(df)
    df = df.assign(
        split=df["key"].map(assign_split),
        script=df["text"].map(detect_script),
        id=df["key"].map(lambda key: hashlib.sha1(key.encode()).hexdigest()[:12]),
        near_dup=False,
    )
    for lang in df["language"].unique():
        train_texts = df.loc[(df["language"] == lang) & (df["split"] == "train"), "text"]
        held_out = (df["language"] == lang) & (df["split"] != "train")
        df.loc[held_out, "near_dup"] = near_duplicate_mask(train_texts, df.loc[held_out, "text"])
    return df, report


def split_report(df: pd.DataFrame, report: dict) -> dict:
    stratum = df["language"] + "/" + df["label"].astype(str)
    shares = pd.crosstab(stratum, df["split"], normalize="index").round(4)
    overlap = {
        column: sum(
            len(set(df.loc[df["split"] == a, column]) & set(df.loc[df["split"] == b, column]))
            for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
        )
        for column in ("text", "key")
    }
    held_out = df[df["split"] != "train"]
    return {
        **report,
        "final_rows": _label_counts(df),
        "splits": {split: _label_counts(df[df["split"] == split]) for split in SPLITS},
        "split_totals": df["split"].value_counts().reindex(SPLITS).astype(int).to_dict(),
        "stratum_shares": {s: shares.loc[s].reindex(SPLITS).to_dict() for s in shares.index},
        "cross_split_overlap": overlap,
        "near_duplicates_of_train": {
            "threshold": NEAR_DUP_THRESHOLD,
            **{
                split: held_out[held_out["split"] == split]
                .groupby("language")["near_dup"]
                .sum()
                .astype(int)
                .to_dict()
                for split in ("val", "test")
            },
        },
        "rows_by_source": df["source"].value_counts().astype(int).to_dict(),
        "scripts_by_language": pd.crosstab(df["language"], df["script"]).to_dict(orient="index"),
    }


def prepare(version: DataVersion, raw_dir: Path = RAW_DIR) -> dict:
    df, report = build_splits(load_version(version, raw_dir))
    report = {
        "version": version,
        "description": VERSION_DESCRIPTIONS[version],
        "split_rule": (
            f"sha1('{SPLIT_SALT}:' + match_key) mod 1000: <800 train, <900 val, else test"
        ),
        **split_report(df, report),
    }
    out_dir = PROCESSED_DIR / version
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = ["id", "text", "label", "language", "source", "script", "near_dup"]
    for split in SPLITS:
        df.loc[df["split"] == split, columns].to_parquet(out_dir / f"{split}.parquet", index=False)
    report_path = REPORTS_DIR / "data" / f"split_report_{version}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", choices=["v1", "v2"], required=True)
    report = prepare(parser.parse_args().version)
    print(json.dumps({k: report[k] for k in ("split_totals", "duplicates")}, indent=2))


if __name__ == "__main__":
    main()

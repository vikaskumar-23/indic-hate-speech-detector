"""Raw dataset loaders.

Every loader returns the columns ``raw`` (original text), ``label`` (1 = hateful
or offensive, 0 = neither), ``language`` and ``source``. Origins, licences and
label definitions are documented in ``ml/data/raw/SOURCES.md``.
"""

import json
from pathlib import Path
from typing import Literal

import pandas as pd

DataVersion = Literal["v1", "v2", "v3", "v3s"]
ORIGINAL_LANGUAGES = ("en", "hi", "mr", "bn")
# "rom" is Hindi or Urdu typed in English letters, a group of its own from v3 on.
LANGUAGES = (*ORIGINAL_LANGUAGES, "rom")

ORIGINAL_FILES = {
    "en": ("english.csv", "mody2023_curated"),
    "hi": ("hindi.csv", "hindi_v1_merged"),
    "mr": ("marathi.csv", "mahahate_2class"),
    "bn": ("bangla.csv", "romim2021"),
}
VERSION_DESCRIPTIONS = {
    "v1": "The four original CSVs as received.",
    "v2": "v1 with the Hindi file replaced by CONSTRAINT-2021 (hate/offensive vs non-hostile) "
    "and MACD Hindi (abusive vs non-abusive), both with their official labels.",
    "v3": "v2 plus Roman Urdu Toxic (sampled: all toxic rows of at most 40 words and twice as "
    "many normal ones), HateXplain English, and romanised copies of 12,000 Hindi train and "
    "validation rows that stay in their original's split.",
    "v3s": "v3 plus the author-checked synthetic rows (training split only).",
}
RUT_MAX_WORDS = 40
RUT_NORMAL_PER_TOXIC = 2
ROMANISED_COPIES = 12_000
_COLUMNS = ["raw", "label", "language", "source"]


def load_original(language: str, raw_dir: Path) -> pd.DataFrame:
    filename, source = ORIGINAL_FILES[language]
    df = pd.read_csv(raw_dir / filename, dtype={"text": "string"})
    out = pd.DataFrame({"raw": df["text"].fillna(""), "label": df["label"].astype(int)})
    return out.assign(language=language, source=source)[_COLUMNS]


def constraint_label(tags: str) -> int | None:
    """Map a CONSTRAINT-2021 tag set to the binary label, or None to drop it.

    Fake news and defamation are misinformation, not hate or offence, so posts
    carrying only those tags are left out instead of being called hateful.
    """
    tag_set = {tag.strip() for tag in tags.split(",")}
    if tag_set == {"non-hostile"}:
        return 0
    if tag_set & {"hate", "offensive"}:
        return 1
    return None


def macd_label(label: int) -> int:
    """MACD uses 0 for abusive and 1 for non-abusive; invert to our convention."""
    return 1 - int(label)


def load_constraint(raw_dir: Path) -> pd.DataFrame:
    rows = []
    for split in ("train", "dev", "test"):
        records = json.loads((raw_dir / "constraint2021" / f"{split}.json").read_text("utf-8"))
        rows += [(r["input"], constraint_label(r["output"])) for r in records]
    df = pd.DataFrame(rows, columns=["raw", "label"]).dropna(subset=["label"])
    return df.astype({"label": int}).assign(language="hi", source="constraint2021")[_COLUMNS]


def load_macd_hindi(raw_dir: Path) -> pd.DataFrame:
    parts = [pd.read_csv(raw_dir / "macd" / f"hindi_{s}.csv") for s in ("train", "val", "test")]
    df = pd.concat(parts, ignore_index=True)
    out = pd.DataFrame(
        {"raw": df["text"].fillna("").astype(str), "label": df["label"].map(macd_label)}
    )
    return out.assign(language="hi", source="macd")[_COLUMNS]


def load_rut(raw_dir: Path, held_out_keys: set[str], seed: int = 2026) -> pd.DataFrame:
    """Roman Urdu Toxic: comments of at most RUT_MAX_WORDS words (longer rows are mostly
    transliterated news), song lyrics dropped, rows of the held-out test sets removed, then all
    toxic rows and RUT_NORMAL_PER_TOXIC times as many normal ones, so this one source neither
    swamps v2 nor shifts the romanised group to 18% hateful."""
    from indic_text import clean_text, match_key

    df = pd.read_parquet(raw_dir / "rut" / "RUT.parquet")
    text = df["Roman_Urdu"].astype(str)
    keep = text.str.split().str.len().le(RUT_MAX_WORDS) & ~text.str.contains("--MALE|--FEMALE")
    df = df[keep].assign(key=text[keep].map(lambda t: match_key(clean_text(t))))
    df = df[~df["key"].isin(held_out_keys)].drop_duplicates("key")
    toxic, normal = df[df["Toxic"] == 1], df[df["Toxic"] == 0]
    normal = normal.sample(min(len(normal), RUT_NORMAL_PER_TOXIC * len(toxic)), random_state=seed)
    out = pd.concat([toxic, normal])
    return pd.DataFrame(
        {"raw": out["Roman_Urdu"].astype(str), "label": out["Toxic"].astype(int)}
    ).assign(language="rom", source="roman_urdu_toxic")[_COLUMNS]


def load_hatexplain(raw_dir: Path) -> pd.DataFrame:
    """Majority of the three annotators: hatespeech or offensive -> 1, normal -> 0; posts with
    no majority are dropped."""
    from collections import Counter

    posts = json.loads((raw_dir / "hatexplain" / "dataset.json").read_text("utf-8"))
    rows = []
    for post in posts.values():
        votes = Counter(a["label"] for a in post["annotators"])
        label, count = votes.most_common(1)[0]
        if count < 2:
            continue
        rows.append((" ".join(post["post_tokens"]), 0 if label == "normal" else 1))
    df = pd.DataFrame(rows, columns=["raw", "label"])
    return df.assign(language="en", source="hatexplain")[_COLUMNS]


def load_synthetic(synthetic_csv: Path, reviewed_csv: Path) -> pd.DataFrame:
    """Synthetic rows (training only): the author's label where they gave one, the proposed
    label otherwise; rows marked unsure or skip are left out, as is seed s0005, which holds a
    reported mistake. The author spot-checked 60 of them and changed none."""
    synthetic = pd.read_csv(synthetic_csv)
    answers = pd.read_csv(reviewed_csv, keep_default_na=False)[["id", "reviewer_label"]]
    df = synthetic.merge(answers, on="id", how="left")
    reviewed = df["reviewer_label"].fillna("").astype(str)
    df = df[~reviewed.isin(["unsure", "skip"]) & (df["seed_id"] != "s0005")]
    final = reviewed[df.index].where(
        reviewed[df.index].isin(["hateful", "normal"]), df["proposed_label"]
    )
    english = df["group"].str.startswith("english")
    return pd.DataFrame(
        {
            "raw": df["text"],
            "label": (final == "hateful").astype(int),
            "language": english.map({True: "en", False: "rom"}),
            "source": "synthetic",
        }
    )


def load_version(version: DataVersion, raw_dir: Path) -> pd.DataFrame:
    frames = [
        load_original(lang, raw_dir)
        for lang in ORIGINAL_LANGUAGES
        if version == "v1" or lang != "hi"
    ]
    if version != "v1":
        frames += [load_constraint(raw_dir), load_macd_hindi(raw_dir)]
    return pd.concat(frames, ignore_index=True)

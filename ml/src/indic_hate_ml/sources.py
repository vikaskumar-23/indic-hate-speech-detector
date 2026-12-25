"""Raw dataset loaders.

Every loader returns the columns ``raw`` (original text), ``label`` (1 = hateful
or offensive, 0 = neither), ``language`` and ``source``. Origins, licences and
label definitions are documented in ``ml/data/raw/SOURCES.md``.
"""

import json
from pathlib import Path
from typing import Literal

import pandas as pd

DataVersion = Literal["v1", "v2"]
ORIGINAL_LANGUAGES = ("en", "hi", "mr", "bn")
LANGUAGES = ORIGINAL_LANGUAGES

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
}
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


def load_version(version: DataVersion, raw_dir: Path) -> pd.DataFrame:
    frames = [
        load_original(lang, raw_dir)
        for lang in ORIGINAL_LANGUAGES
        if version == "v1" or lang != "hi"
    ]
    if version != "v1":
        frames += [load_constraint(raw_dir), load_macd_hindi(raw_dir)]
    return pd.concat(frames, ignore_index=True)

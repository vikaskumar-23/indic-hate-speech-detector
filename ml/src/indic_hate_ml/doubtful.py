"""Find training rows whose label is probably wrong, from out-of-fold scores (v3 training split).

    uv run python -m indic_hate_ml.doubtful [--per-group 25 --random 25]

Each English, Hindi and romanised training row was scored by a MuRIL and an XLM-R model that
never saw it (``train.py --fold``). A row is doubtful when both models confidently disagree with
its label: label 1 but both scores below LOW, or label 0 but both above HIGH. Only training rows
are searched: picking test rows by model disagreement would bend the test towards our models.

Writes ml/data/v3/doubtful_all.csv (every doubtful row, for the written rule) and
ml/data/v3/doubtful_batch_1.csv for a review page: PER_GROUP doubtful rows per group, half per
direction, plus RANDOM random training rows mixed in, so the page also estimates the error rate
among ordinary rows. The proposed label is the dataset's own label.
"""

import argparse
import re

import pandas as pd

from indic_hate_ml.paths import ML_DIR
from indic_hate_ml.predictions import available_runs, load_predictions, load_split

LOW, HIGH = 0.1, 0.9
GROUPS = {"en": "English", "hi": "Hindi", "rom": "Hindi/Urdu in English letters"}
OUT_DIR = ML_DIR / "data" / "v3"
SEED = 2026


def out_of_fold_scores() -> pd.DataFrame:
    """One column per model family with each row's out-of-fold P(hate)."""
    parts: dict[str, list[pd.DataFrame]] = {}
    for run in available_runs():
        match = re.fullmatch(r"oof-(muril|xlmr)-v3-f\d", run)
        if match:
            parts.setdefault(match.group(1), []).append(load_predictions(run)[1]["oof"])
    if set(parts) != {"muril", "xlmr"}:
        raise SystemExit(f"need out-of-fold runs for MuRIL and XLM-R, found {sorted(parts)}")
    frames = [
        pd.concat(p).rename(columns={"prob": family}).set_index("id") for family, p in parts.items()
    ]
    return pd.concat(frames, axis=1, join="inner").reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-group", type=int, default=25)
    parser.add_argument("--random", type=int, default=25)
    args = parser.parse_args()

    train = load_split("v3", "train")
    df = train.merge(out_of_fold_scores(), on="id")
    both_low = (df["muril"] < LOW) & (df["xlmr"] < LOW)
    both_high = (df["muril"] > HIGH) & (df["xlmr"] > HIGH)
    df["direction"] = None
    df.loc[(df["label"] == 1) & both_low, "direction"] = "labelled hateful, models say normal"
    df.loc[(df["label"] == 0) & both_high, "direction"] = "labelled normal, models say hateful"
    doubtful = df[df["direction"].notna()]
    doubtful.to_csv(OUT_DIR / "doubtful_all.csv", index=False)

    picked = []
    half = args.per_group // 2
    for lang in GROUPS:
        for k, (_, rows) in enumerate(doubtful[doubtful["language"] == lang].groupby("direction")):
            n = half + (args.per_group % 2 if k == 0 else 0)
            picked.append(rows.sample(min(n, len(rows)), random_state=SEED))
    ordinary = df[df["direction"].isna() & df["language"].isin(GROUPS)]
    picked.append(ordinary.sample(args.random, random_state=SEED))
    batch = pd.concat(picked).sample(frac=1, random_state=SEED)
    batch = batch.assign(
        group=batch["language"].map(GROUPS),
        proposed_label=batch["label"].map({1: "hateful", 0: "normal"}),
        kind=batch["direction"].fillna("random"),
    )
    batch[["id", "text", "group", "proposed_label", "kind"]].to_csv(
        OUT_DIR / "doubtful_batch_1.csv", index=False
    )
    summary = doubtful.groupby(["language", "direction"]).size()
    print(f"scored {len(df)} rows; doubtful {len(doubtful)}")
    print(summary.to_string())
    print(f"batch: {len(batch)} rows ({(batch['kind'] == 'random').sum()} random)")


if __name__ == "__main__":
    main()

"""The contract between model scripts and ``evaluate.py``.

Every model writes P(hate) to ``ml/artifacts/predictions/<run>/<name>.parquet``
(columns ``id, prob``) plus ``meta.json``, for each split ``eval_splits`` names:
the validation and test rows of its own data version and, for a v1 model, the
v2 test rows too (needed for the Hindi before/after comparison). Metrics are
computed only in ``evaluate.py``.
"""

import json

import pandas as pd
from indic_text import clean_text

from indic_hate_ml.paths import ML_DIR, PREDICTIONS_DIR, PROCESSED_DIR


def load_split(version: str, split: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / version / f"{split}.parquet")


def load_test_file(name: str) -> pd.DataFrame:
    """A frozen v3 test file. Its texts are kept as written, so they get the cleaning step that
    training texts and the site's comments get."""
    frame = pd.read_csv(ML_DIR / "data" / "v3" / f"{name}.csv")
    return frame.assign(text=frame["text"].map(clean_text))


def eval_splits(data: str) -> dict[str, pd.DataFrame]:
    """Prediction file name -> the split rows a model trained on ``data`` must score."""
    splits = {"val": load_split(data, "val"), "test": load_split(data, "test")}
    if data == "v1":
        splits["test_v2"] = load_split("v2", "test")
    if data != "v1" and (PROCESSED_DIR / "v3").exists():
        # Every v2 and v3 model also scores the v3 splits and the frozen v3 test files, so they
        # can be compared on the same rows with the same selection number.
        for split in ("val", "test"):
            if not data.startswith("v3"):
                splits[f"{split}_v3"] = load_split("v3", split)
        for name in ("everyday_test", "romanised_test", "pronoun_probe"):
            if (ML_DIR / "data" / "v3" / f"{name}.csv").exists():
                splits[name] = load_test_file(name)
    return splits


def save_predictions(run: str, meta: dict, probs: dict[str, pd.DataFrame]) -> None:
    out_dir = PREDICTIONS_DIR / run
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in probs.items():
        frame[["id", "prob"]].to_parquet(out_dir / f"{name}.parquet", index=False)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")


def load_predictions(run: str) -> tuple[dict, dict[str, pd.DataFrame]]:
    run_dir = PREDICTIONS_DIR / run
    meta = json.loads((run_dir / "meta.json").read_text("utf-8"))
    return meta, {p.stem: pd.read_parquet(p) for p in run_dir.glob("*.parquet")}


def available_runs() -> list[str]:
    if not PREDICTIONS_DIR.exists():
        return []
    return sorted(p.name for p in PREDICTIONS_DIR.iterdir() if (p / "meta.json").exists())

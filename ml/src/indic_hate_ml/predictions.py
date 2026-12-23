"""The contract between model scripts and ``evaluate.py``.

Every model writes P(hate) for the validation and test rows of its data version
to ``ml/artifacts/predictions/<run>/{val,test}.parquet`` (columns ``id, prob``)
plus ``meta.json``. Metrics are computed only in ``evaluate.py``.
"""

import json

import pandas as pd

from indic_hate_ml.paths import PREDICTIONS_DIR, PROCESSED_DIR


def load_split(version: str, split: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / version / f"{split}.parquet")


def save_predictions(run: str, meta: dict, probs: dict[str, pd.DataFrame]) -> None:
    out_dir = PREDICTIONS_DIR / run
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, frame in probs.items():
        frame[["id", "prob"]].to_parquet(out_dir / f"{split}.parquet", index=False)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")


def load_predictions(run: str) -> tuple[dict, dict[str, pd.DataFrame]]:
    run_dir = PREDICTIONS_DIR / run
    meta = json.loads((run_dir / "meta.json").read_text("utf-8"))
    return meta, {split: pd.read_parquet(run_dir / f"{split}.parquet") for split in ("val", "test")}


def available_runs() -> list[str]:
    if not PREDICTIONS_DIR.exists():
        return []
    return sorted(p.name for p in PREDICTIONS_DIR.iterdir() if (p / "meta.json").exists())

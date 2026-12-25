"""Where the deployed model goes wrong, by language, script and comment length.

    uv run python -m indic_hate_ml.error_analysis [--run muril-v2]

Writes ``ml/reports/error_analysis.json``: false-positive and false-negative
rates per slice and a few short excerpts of each error type per language
(at most 120 characters, for the written error analysis in docs/model-card.md).
"""

import argparse
import json

import numpy as np
import pandas as pd

from indic_hate_ml.evaluate import PRIMARY_RUN
from indic_hate_ml.paths import REPORTS_DIR
from indic_hate_ml.predictions import load_predictions, load_split

EXCERPTS_PER_TYPE = 5
LENGTH_BINS = [0, 5, 10, 20, 40, 10_000]
LENGTH_LABELS = ["1-5 words", "6-10 words", "11-20 words", "21-40 words", "41+ words"]


def error_rates(df: pd.DataFrame) -> dict[str, float | int]:
    clean, hateful = df[df["label"] == 0], df[df["label"] == 1]
    return {
        "n": len(df),
        "false_positive_rate": round(float(clean["pred"].mean()), 4) if len(clean) else 0.0,
        "false_negative_rate": round(float(1 - hateful["pred"].mean()), 4) if len(hateful) else 0.0,
    }


def sliced(df: pd.DataFrame, by: list[str], min_rows: int = 30) -> dict[str, dict]:
    return {
        "/".join(map(str, key if isinstance(key, tuple) else (key,))): error_rates(part)
        for key, part in df.groupby(by, observed=True)
        if len(part) >= min_rows
    }


def excerpts(df: pd.DataFrame, rng: np.random.Generator) -> dict[str, dict[str, list[dict]]]:
    out: dict[str, dict[str, list[dict]]] = {}
    for lang, part in df.groupby("language"):
        kinds = {
            "false_positives": part[(part["label"] == 0) & (part["pred"] == 1)],
            "false_negatives": part[(part["label"] == 1) & (part["pred"] == 0)],
        }
        out[str(lang)] = {
            kind: [
                {"id": row.id, "prob": round(float(row.prob), 3), "text": row.text[:120]}
                for row in rows.iloc[rng.permutation(len(rows))[:EXCERPTS_PER_TYPE]].itertuples()
            ]
            for kind, rows in kinds.items()
        }
    return out


def run(run_name: str) -> dict:
    metrics = json.loads((REPORTS_DIR / "metrics.json").read_text("utf-8"))
    threshold = metrics["models"][run_name]["threshold"]
    meta, probs = load_predictions(run_name)
    test = load_split(meta["data_version"], "test").merge(probs["test"], on="id")
    test = test.assign(
        pred=(test["prob"] >= threshold).astype(int),
        length=pd.cut(
            test["text"].str.split().str.len(), LENGTH_BINS, labels=LENGTH_LABELS, right=True
        ),
    )
    report = {
        "generated_by": f"uv run python -m indic_hate_ml.error_analysis --run {run_name}",
        "model": run_name,
        "threshold": threshold,
        "overall": error_rates(test),
        "by_language": sliced(test, ["language"]),
        "by_language_and_script": sliced(test, ["language", "script"]),
        "by_language_and_source": sliced(test, ["language", "source"]),
        "by_length": sliced(test, ["length"]),
        "excerpts": excerpts(test, np.random.default_rng(7)),
    }
    out = REPORTS_DIR / "error_analysis.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default=PRIMARY_RUN)
    report = run(parser.parse_args().run)
    print(json.dumps({k: report[k] for k in ("overall", "by_language", "by_length")}, indent=2))


if __name__ == "__main__":
    main()

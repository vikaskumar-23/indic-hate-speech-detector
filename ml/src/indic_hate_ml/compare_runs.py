"""Compare training runs on v3's validation split: the numbers that choose models and arms.

    uv run python -m indic_hate_ml.compare_runs [--prefix a- --prefix b-]

For every run with predictions on v3 validation (``val`` for v3 arms, ``val_v3`` for v2 runs):
the selection number (metrics.SELECTION_RULE) at 0.5 and at the run's own threshold (decision 5),
macro-F1 per language group, English split into the original rows and HateXplain rows (so a drop
on the old English data shows without looking at any test set), and the share of normal comments
flagged for romanised text and for comments of 1 to 5 words. Then mean and standard deviation per
model and data version over seeds. No test set is read here.
Writes ml/reports/v3_runs.json.
"""

import argparse
import json
import re

import numpy as np
import pandas as pd

from indic_hate_ml.metrics import binary_report, selection_score, tune_threshold
from indic_hate_ml.paths import REPORTS_DIR
from indic_hate_ml.predictions import available_runs, load_predictions, load_split


def run_scores(val: pd.DataFrame, prob: np.ndarray) -> dict:
    y, groups = val["label"].to_numpy(), val["language"].to_numpy()
    threshold = tune_threshold(y, prob)
    pred = prob >= threshold
    normal = y == 0
    short = val["text"].str.split().str.len().le(5).to_numpy()
    english = groups == "en"
    old_english = english & (val["source"] != "hatexplain").to_numpy()
    hatexplain = english & (val["source"] == "hatexplain").to_numpy()

    def f1(mask: np.ndarray) -> float | None:
        if not mask.any():  # e.g. HateXplain rows when they are left out (nohx_arm)
            return None
        return round(binary_report(y[mask], prob[mask], threshold)["macro_f1"], 4)

    return {
        "selection_at_0.5": round(selection_score(y, prob, groups), 4),
        "selection": round(selection_score(y, prob, groups, threshold), 4),
        "threshold": round(threshold, 4),
        "macro_f1_by_group": {g: f1(groups == g) for g in sorted(set(groups))},
        "english_original_rows": f1(old_english),
        "english_hatexplain_rows": f1(hatexplain),
        "normal_flagged_pct": {
            "all": round(100 * float(pred[normal].mean()), 2),
            "romanised": round(100 * float(pred[normal & (groups == "rom")].mean()), 2),
            "one_to_five_words": round(100 * float(pred[normal & short].mean()), 2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prefix", action="append", default=None)
    args = parser.parse_args()
    prefixes = tuple(args.prefix or ("a-", "b-"))
    val = load_split("v3", "val")
    runs = {}
    for run in sorted(available_runs()):
        if not run.startswith(prefixes):
            continue
        meta, preds = load_predictions(run)
        name = "val" if meta["data_version"].startswith("v3") else "val_v3"
        if name not in preds:
            continue
        merged = val.merge(preds[name], on="id")
        if len(merged) != len(val):
            raise SystemExit(f"{run}: {len(merged)} of {len(val)} validation rows scored")
        runs[run] = {"data": meta["data_version"], **run_scores(merged, merged["prob"].to_numpy())}

    groups: dict[str, list[dict]] = {}
    for run, scores in runs.items():
        groups.setdefault(re.sub(r"-s\d+$", "", run), []).append(scores)
    summary = {}
    for key, items in sorted(groups.items()):
        sel = [s["selection"] for s in items]

        def mean(values: list[float]) -> float:
            return round(float(np.mean(values)), 4)

        summary[key] = {
            "seeds": len(items),
            "selection_mean": mean(sel),
            "selection_sd": round(float(np.std(sel, ddof=1)), 4) if len(sel) > 1 else None,
            "english_original_mean": mean([s["english_original_rows"] for s in items]),
            "romanised_mean": mean([s["macro_f1_by_group"].get("rom", np.nan) for s in items]),
            "normal_flagged_romanised_mean": mean(
                [s["normal_flagged_pct"]["romanised"] for s in items]
            ),
            "normal_flagged_short_mean": mean(
                [s["normal_flagged_pct"]["one_to_five_words"] for s in items]
            ),
        }
    report = {
        "generated_by": "uv run python -m indic_hate_ml.compare_runs",
        "split": "v3 validation (no test set read)",
        "runs_compared": len(runs),
        "summary": summary,
        "runs": runs,
    }
    (REPORTS_DIR / "v3_runs.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    for key, s in summary.items():
        print(key, s)


if __name__ == "__main__":
    main()

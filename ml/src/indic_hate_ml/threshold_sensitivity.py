"""How much the validation F1 depends on the exact threshold, for fp32 and served 8-bit.

    uv run python -m indic_hate_ml.threshold_sensitivity [--run muril-v2]

The 8-bit model's tuned threshold (parity.json) differs from the fp32 one. This report
shows whether that reflects a real shift in probabilities or two points on a flat curve.
Writes ml/reports/threshold_sensitivity.json. CPU only, about ten minutes.
"""

import argparse
import json

import numpy as np
import pandas as pd

from indic_hate_ml.metrics import binary_report
from indic_hate_ml.paths import ARTIFACTS_DIR, REPORTS_DIR
from indic_hate_ml.predictions import load_predictions, load_split
from indic_hate_ml.retune_threshold import int8_val_probs

GRID = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)


def curve(y: np.ndarray, prob: np.ndarray, thresholds: list[float]) -> list[dict]:
    rows = []
    for t in thresholds:
        r = binary_report(y, prob, t)
        rows.append({"threshold": round(t, 4), "hate_f1": r["hate_f1"], "macro_f1": r["macro_f1"]})
    return rows


def by_language(frame: pd.DataFrame, prob: np.ndarray, threshold: float) -> dict:
    """Hate recall and precision, and the share of normal comments flagged, per language."""
    out = {}
    for lang, group in [("all", frame), *frame.groupby("language")]:
        p = prob[group.index] if lang != "all" else prob
        y = group["label"].to_numpy()
        flagged = p >= threshold
        r = binary_report(y, p, threshold)
        out[lang] = {
            "hate_recall": round(r["hate_recall"], 4),
            "hate_precision": round(r["hate_precision"], 4),
            "normal_flagged_pct": round(100 * float(flagged[y == 0].mean()), 2),
            "macro_f1": round(r["macro_f1"], 4),
        }
    return out


def served_change(
    run_name: str, data: str, val: pd.DataFrame, val_prob: np.ndarray, old: float, new: float
) -> dict:
    """What moving the served 8-bit threshold from `old` to `new` gives and costs, on validation
    and on the frozen test split (scored once, with the probabilities saved by the export)."""
    test = load_split(data, "test")
    saved = pd.read_parquet(ARTIFACTS_DIR / "onnx" / run_name / "parity_probs.parquet")
    test_prob = test[["id"]].merge(saved, on="id")["onnx_int8"].to_numpy()
    val, test = val.reset_index(drop=True), test.reset_index(drop=True)
    return {
        "old_threshold": round(old, 6),
        "new_threshold": round(new, 6),
        "val": {"old": by_language(val, val_prob, old), "new": by_language(val, val_prob, new)},
        "test": {
            "old": by_language(test, test_prob, old),
            "new": by_language(test, test_prob, new),
        },
    }


def run(run_name: str, previous: float | None = None) -> dict:
    parity = json.loads((REPORTS_DIR / "parity.json").read_text("utf-8"))
    tuned = parity["thresholds"]
    _, saved = load_predictions(run_name)
    data = json.loads((REPORTS_DIR / "metrics.json").read_text("utf-8"))["models"][run_name][
        "data_version"
    ]
    val = load_split(data, "val").merge(saved["val"], on="id")
    y = val["label"].to_numpy()

    probs = {
        "pytorch_fp32": val["prob"].to_numpy(),
        "onnx_int8": int8_val_probs(run_name, val).to_numpy(),
    }
    low, high = sorted([tuned["pytorch_fp32"], tuned["onnx_int8"]])
    thresholds = sorted({*GRID, low, high})
    report = {
        "generated_by": f"uv run python -m indic_hate_ml.threshold_sensitivity --run {run_name}",
        "model": run_name,
        "split": "val",
        "rows": len(val),
        "tuned_thresholds": tuned,
        "curves": {name: curve(y, p, thresholds) for name, p in probs.items()},
        "share_of_rows_between_tuned_thresholds": {
            name: round(float(np.mean((p >= low) & (p < high))), 4) for name, p in probs.items()
        },
        "mean_prob": {name: round(float(p.mean()), 4) for name, p in probs.items()},
    }
    if previous is not None:
        report["served_threshold_change"] = served_change(
            run_name, data, val, probs["onnx_int8"], previous, tuned["onnx_int8"]
        )
    (REPORTS_DIR / "threshold_sensitivity.json").write_text(
        json.dumps(report, indent=2) + "\n", "utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="muril-v2")
    parser.add_argument(
        "--previous", type=float, help="the served threshold before a rule change, to compare"
    )
    args = parser.parse_args()
    report = run(args.run, args.previous)
    for name, rows in report["curves"].items():
        print(name, [(r["threshold"], round(r["hate_f1"], 4)) for r in rows])


if __name__ == "__main__":
    main()

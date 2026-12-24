"""How much the validation F1 depends on the exact threshold, for fp32 and served 8-bit.

    uv run python -m indic_hate_ml.threshold_sensitivity [--run muril-v2]

The 8-bit model's tuned threshold (parity.json) differs from the fp32 one. This report
shows whether that reflects a real shift in probabilities or two points on a flat curve.
Writes ml/reports/threshold_sensitivity.json. CPU only, about ten minutes.
"""

import argparse
import json

import numpy as np
from transformers import AutoTokenizer

from indic_hate_ml.export_onnx import SCORING_THREADS, onnx_probs, serving_tokenizer, session
from indic_hate_ml.metrics import binary_report
from indic_hate_ml.paths import ARTIFACTS_DIR, MODELS_DIR, REPORTS_DIR
from indic_hate_ml.predictions import load_predictions, load_split

GRID = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)


def curve(y: np.ndarray, prob: np.ndarray, thresholds: list[float]) -> list[dict]:
    rows = []
    for t in thresholds:
        r = binary_report(y, prob, t)
        rows.append({"threshold": round(t, 4), "hate_f1": r["hate_f1"], "macro_f1": r["macro_f1"]})
    return rows


def run(run_name: str) -> dict:
    parity = json.loads((REPORTS_DIR / "parity.json").read_text("utf-8"))
    tuned = parity["thresholds"]
    _, saved = load_predictions(run_name)
    data = json.loads((REPORTS_DIR / "metrics.json").read_text("utf-8"))["models"][run_name][
        "data_version"
    ]
    val = load_split(data, "val").merge(saved["val"], on="id")
    y = val["label"].to_numpy()

    hf_tok = AutoTokenizer.from_pretrained(MODELS_DIR / run_name)
    tok = serving_tokenizer(
        MODELS_DIR / run_name / "tokenizer.json", hf_tok.pad_token_id, hf_tok.pad_token
    )
    int8_path = ARTIFACTS_DIR / "onnx" / run_name / "model_int8_weight_only.onnx"
    probs = {
        "pytorch_fp32": val["prob"].to_numpy(),
        "onnx_int8": onnx_probs(session(int8_path, SCORING_THREADS), tok, val["text"].tolist()),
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
    (REPORTS_DIR / "threshold_sensitivity.json").write_text(
        json.dumps(report, indent=2) + "\n", "utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="muril-v2")
    report = run(parser.parse_args().run)
    for name, rows in report["curves"].items():
        print(name, [(r["threshold"], round(r["hate_f1"], 4)) for r in rows])


if __name__ == "__main__":
    main()

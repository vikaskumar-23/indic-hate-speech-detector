"""Re-apply the threshold rule to the served models without re-exporting or re-timing.

    uv run python -m indic_hate_ml.retune_threshold [--run muril-v2]

Run after ``evaluate`` when the rule in ``metrics.tune_threshold`` changes. Uses the test
probabilities saved by the export (``parity_probs.parquet``) and the 8-bit model's validation
probabilities (``int8_val_probs.parquet``, scored here once if missing). Updates the accuracy
parts and thresholds of ``parity.json`` (timings are left alone) and the threshold in the
serving bundle's ``model_meta.json``.
"""

import argparse
import json

import pandas as pd
from transformers import AutoTokenizer

from indic_hate_ml.export_onnx import (
    SCORING_THREADS,
    accuracy,
    int8_deltas,
    onnx_probs,
    serving_tokenizer,
    session,
)
from indic_hate_ml.metrics import TIE_TOLERANCE, tune_threshold
from indic_hate_ml.paths import ARTIFACTS_DIR, MODELS_DIR, REPORTS_DIR, SERVING_DIR
from indic_hate_ml.predictions import load_split


def int8_val_probs(run_name: str, val: pd.DataFrame) -> pd.Series:
    work = ARTIFACTS_DIR / "onnx" / run_name
    cache = work / "int8_val_probs.parquet"
    if not cache.exists():
        hf_tok = AutoTokenizer.from_pretrained(MODELS_DIR / run_name)
        tok = serving_tokenizer(
            MODELS_DIR / run_name / "tokenizer.json", hf_tok.pad_token_id, hf_tok.pad_token
        )
        sess = session(work / "model_int8_weight_only.onnx", SCORING_THREADS)
        probs = onnx_probs(sess, tok, val["text"].tolist())
        pd.DataFrame({"id": val["id"], "prob": probs}).to_parquet(cache)
    return val[["id"]].merge(pd.read_parquet(cache), on="id")["prob"]


def run(run_name: str) -> dict:
    parity_path = REPORTS_DIR / "parity.json"
    parity = json.loads(parity_path.read_text("utf-8"))
    if parity["model"] != run_name:
        raise SystemExit(f"parity.json describes {parity['model']}, not {run_name}.")
    entry = json.loads((REPORTS_DIR / "metrics.json").read_text("utf-8"))["models"][run_name]
    data = entry["data_version"]
    val, test = load_split(data, "val"), load_split(data, "test")

    saved = pd.read_parquet(ARTIFACTS_DIR / "onnx" / run_name / "parity_probs.parquet")
    if not saved["id"].equals(test["id"]):
        raise SystemExit("Saved test probabilities are not in test-split order; re-export.")
    probs = {name: saved[name].to_numpy() for name in ("pytorch_fp32", "onnx_fp32", "onnx_int8")}
    int8_val = int8_val_probs(run_name, val).to_numpy()
    thresholds = {
        "pytorch_fp32": entry["threshold"],
        "onnx_fp32": entry["threshold"],
        "onnx_int8": tune_threshold(val["label"].to_numpy(), int8_val),
    }

    scores, agreement = accuracy(test, probs, thresholds)
    for name, values in scores.items():
        parity["variants"][name].update(values)
    parity["thresholds"] = {name: round(value, 6) for name, value in thresholds.items()}
    parity["threshold_rule"] = (
        "best validation macro-F1; among cut-offs within "
        f"{TIE_TOLERANCE} of the best, the highest (fewest normal comments flagged)"
    )
    parity["agreement"] = agreement
    parity["int8_vs_pytorch"].update(int8_deltas(scores))
    parity["accuracy_updated_by"] = (
        f"uv run python -m indic_hate_ml.retune_threshold --run {run_name}"
    )
    parity_path.write_text(json.dumps(parity, indent=2) + "\n", "utf-8")

    meta_path = SERVING_DIR / "model_meta.json"
    meta = json.loads(meta_path.read_text("utf-8"))
    meta["threshold"] = thresholds["onnx_int8"]
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
    print(
        f"thresholds {parity['thresholds']}; 8-bit test macro-F1 "
        f"{scores['onnx_int8']['test_macro_f1']:.4f}"
    )
    return parity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="muril-v2")
    run(parser.parse_args().run)


if __name__ == "__main__":
    main()

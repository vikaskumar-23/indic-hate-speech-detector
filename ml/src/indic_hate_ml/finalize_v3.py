"""Last job of the DGX chain: 8-bit export, threshold and parity for both finalists, the held-out
tests scored once, and one summary file.

    uv run python -m indic_hate_ml.finalize_v3

For each finalist in ml/reports/v3/finalists.json (one MuRIL, one XLM-R, chosen on validation by
select_next): export to ONNX, quantize to weight-only 8-bit, choose the 8-bit model's threshold
on v3 validation (decision 5), check parity with PyTorch on validation, then score every held-out
test ONCE: the frozen v2 test rows (per language), the v3 test split, the three probe groups and
the RUHSOLD romanised test, plus the named reported-mistakes list. Writes
ml/reports/v3/summary.json and a serving bundle per finalist under ml/artifacts/serving_v3/.
Nothing here goes live: serving a new model is a separate, reviewed decision.

Resumable: each finalist's result is written to ml/reports/v3/finalist_<model>.json as soon as it
is done and reused on a rerun (its ONNX files too), and one finalist's failure is recorded in the
summary without stopping the other.
"""

import json
import statistics
import traceback

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from indic_hate_ml.compare_runs import run_scores
from indic_hate_ml.export_onnx import (
    SCORING_THREADS,
    export_fp32,
    onnx_probs,
    quantize_weights,
    serving_tokenizer,
    session,
    write_bundle,
)
from indic_hate_ml.metrics import THRESHOLD_RULE, binary_report, tune_threshold
from indic_hate_ml.paths import ARTIFACTS_DIR, ML_DIR, MODELS_DIR
from indic_hate_ml.predictions import available_runs, load_predictions, load_split
from indic_hate_ml.select_next import CHAIN_DIR

REPORTED_MISTAKES = (
    "tumhari kahani to mast hai re",
    "teri kahani to mast hai re",
    "mast hai re",
    "teri acting ne to aag laga di",
    "gay couple looks so happy together",
    "you killed it man",
    "mera kutta bahut pyara hai",
    "damn this beat is sick",
)


def report(frame: pd.DataFrame, prob: np.ndarray, threshold: float) -> dict:
    y = frame["label"].to_numpy()
    r = binary_report(y, prob, threshold)
    return {
        "rows": len(frame),
        "macro_f1": round(r["macro_f1"], 4),
        "hate_recall": round(r["hate_recall"], 4),
        "normal_flagged_pct": round(100 * float((prob[y == 0] >= threshold).mean()), 2),
    }


def finalist(run: str, exclude_sources: tuple[str, ...] = ()) -> dict:
    model_dir = MODELS_DIR / run
    work = ARTIFACTS_DIR / "onnx" / run
    work.mkdir(parents=True, exist_ok=True)
    hf_tok = AutoTokenizer.from_pretrained(model_dir)
    fp32, int8 = work / "model_fp32.onnx", work / "model_int8_weight_only.onnx"
    if not fp32.exists():
        model = AutoModelForSequenceClassification.from_pretrained(model_dir, use_kernels=False)
        export_fp32(model.eval(), hf_tok, fp32)
        del model
    if not int8.exists():
        quantize_weights(fp32, int8)
    tok = serving_tokenizer(model_dir / "tokenizer.json", hf_tok.pad_token_id, hf_tok.pad_token)
    sess = session(int8, SCORING_THREADS)

    val = load_split("v3", "val")
    # the threshold policy of an arm may leave some validation sources out (nohx_arm.py)
    val = val[~val["source"].isin(exclude_sources)].reset_index(drop=True)
    val_int8 = onnx_probs(sess, tok, val["text"].tolist())
    threshold = tune_threshold(val["label"].to_numpy(), val_int8)
    _, preds = load_predictions(run)
    val_fp32 = val[["id"]].merge(preds["val"], on="id")["prob"].to_numpy()
    fp32_threshold = tune_threshold(val["label"].to_numpy(), val_fp32)
    agreement = float(np.mean((val_int8 >= threshold) == (val_fp32 >= fp32_threshold)))

    # The held-out tests, scored once, by the 8-bit model that would be served.
    tests = {
        "v2_test": load_split("v2", "test"),
        "v3_test": load_split("v3", "test"),
        "probe_sets": pd.read_csv(ML_DIR / "data" / "v3" / "everyday_test.csv"),
        "romanised_test": pd.read_csv(ML_DIR / "data" / "v3" / "romanised_test.csv"),
    }
    results = {}
    for name, frame in tests.items():
        prob = onnx_probs(sess, tok, frame["text"].tolist())
        results[name] = {"all": report(frame, prob, threshold)}
        by = "language" if "language" in frame else "group"
        for group, sub in frame.groupby(by):
            results[name][group] = report(sub, prob[sub.index.to_numpy()], threshold)
    mistakes = onnx_probs(sess, tok, list(REPORTED_MISTAKES))
    write_bundle(run, int8, model_dir, hf_tok, threshold, ARTIFACTS_DIR / "serving_v3" / run)
    return {
        "run": run,
        "size_mb_8bit": round(int8.stat().st_size / 1e6, 1),
        "threshold_8bit": round(threshold, 4),
        "validation_decision_agreement_with_pytorch_pct": round(100 * agreement, 2),
        "tests_scored_once": results,
        "reported_mistakes": {
            s: round(float(p), 3) for s, p in zip(REPORTED_MISTAKES, mistakes, strict=True)
        },
    }


def finalist_once(model: str, run: str) -> dict:
    path = CHAIN_DIR / f"finalist_{model}.json"
    if path.exists():
        print(f"{path} exists; reusing it")
        return json.loads(path.read_text("utf-8"))
    result = finalist(run)
    path.write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    return result


def main() -> None:
    torch.set_num_threads(SCORING_THREADS)
    finalists = json.loads((CHAIN_DIR / "finalists.json").read_text("utf-8"))
    val = load_split("v3", "val")
    every_run = {}
    for run in sorted(available_runs()):
        if run.startswith(("a-", "b-", "c-")):
            meta, preds = load_predictions(run)
            name = "val" if meta["data_version"].startswith("v3") else "val_v3"
            merged = val.merge(preds[name], on="id") if name in preds else None
            if merged is not None and len(merged) == len(val):
                every_run[run] = run_scores(merged, merged["prob"].to_numpy())
    summary = {
        "threshold_rule": THRESHOLD_RULE,
        "runs_tried": len(every_run),
        "note": "Choices use v3 validation only; each finalist's held-out tests were scored once. "
        "Trained without the doubtful-label corrections, which were still being reviewed.",
        "arm_decision": json.loads((CHAIN_DIR / "arm_decision.json").read_text("utf-8")),
        "setting_decision": json.loads((CHAIN_DIR / "setting_decision.json").read_text("utf-8")),
        "finalists": {},
        "validation_by_run": every_run,
        "validation_spread": {
            key: round(statistics.pstdev(vals), 4)
            for key, vals in _group(every_run).items()
            if len(vals) > 1
        },
    }
    for model, choice in finalists.items():
        try:
            summary["finalists"][model] = finalist_once(model, choice["run"]) | {
                "seeds": choice["seeds"]
            }
        except Exception:  # recorded, so the other finalist's result still reaches the summary
            summary["finalists"][model] = {"run": choice["run"], "error": traceback.format_exc()}
    summary["complete"] = all("error" not in f for f in summary["finalists"].values())
    (CHAIN_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    print(f"wrote {CHAIN_DIR / 'summary.json'}")


def _group(runs: dict) -> dict[str, list[float]]:
    groups: dict[str, list[float]] = {}
    for run, s in runs.items():
        groups.setdefault(run.rsplit("-s", 1)[0], []).append(s["selection"])
    return groups


if __name__ == "__main__":
    main()

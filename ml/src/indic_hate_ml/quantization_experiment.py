"""Compare quantization settings against the fp32 ONNX model.

    uv run python -m indic_hate_ml.quantization_experiment [--run muril-v2]

Needs `export_onnx.py` to have written the fp32 model first. Writes
``ml/reports/quantization_experiment.json``: for each setting, file size, decision
agreement with fp32 at 0.5, probability shift, and how much a comment's score changes
between scoring it alone and in a batch of 64. This is the evidence for using
weight-only 8-bit quantization in ``export_onnx.py``.
"""

import argparse
import json
import time

import numpy as np
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoTokenizer

from indic_hate_ml.export_onnx import (
    SCORING_THREADS,
    onnx_probs,
    quantize_weights,
    serving_tokenizer,
    session,
)
from indic_hate_ml.paths import ARTIFACTS_DIR, MODELS_DIR, REPORTS_DIR
from indic_hate_ml.predictions import load_split

SAMPLE = 1000
DYNAMIC = {
    "dynamic_int8_default": {},
    "dynamic_int8_per_channel": {"per_channel": True, "reduce_range": True},
    "dynamic_int8_matmul_only": {"op_types_to_quantize": ["MatMul"]},
    "dynamic_int8_matmul_only_per_channel": {
        "op_types_to_quantize": ["MatMul"],
        "per_channel": True,
        "reduce_range": True,
    },
}


def run(run_name: str) -> dict:
    work = ARTIFACTS_DIR / "onnx" / run_name
    fp32 = work / "model_fp32.onnx"
    out_dir = work / "experiment"
    out_dir.mkdir(exist_ok=True)
    hf_tok = AutoTokenizer.from_pretrained(MODELS_DIR / run_name)
    tokenizer = serving_tokenizer(
        MODELS_DIR / run_name / "tokenizer.json", hf_tok.pad_token_id, hf_tok.pad_token
    )
    metrics = json.loads((REPORTS_DIR / "metrics.json").read_text("utf-8"))
    data = metrics["models"][run_name]["data_version"]
    texts = load_split(data, "val").sample(SAMPLE, random_state=0)["text"].tolist()
    reference = onnx_probs(session(fp32, SCORING_THREADS), tokenizer, texts)

    candidates = {}
    for name, options in DYNAMIC.items():
        path = out_dir / f"{name}.onnx"
        # Rebuild a candidate when the fp32 model it came from is newer (a retrain).
        if not path.exists() or path.stat().st_mtime < fp32.stat().st_mtime:
            quantize_dynamic(fp32, path, weight_type=QuantType.QInt8, **options)
        candidates[name] = path
    candidates["weight_only_8bit"] = work / "model_int8_weight_only.onnx"
    weight_only = candidates["weight_only_8bit"]
    if not weight_only.exists() or weight_only.stat().st_mtime < fp32.stat().st_mtime:
        quantize_weights(fp32, candidates["weight_only_8bit"])
    # The same 8-bit weights with fp32 arithmetic in the MatMul (accuracy_level 0).
    fp32_compute = out_dir / "weight_only_8bit_fp32_compute.onnx"
    if not fp32_compute.exists() or fp32_compute.stat().st_mtime < fp32.stat().st_mtime:
        quantize_weights(fp32, fp32_compute, accuracy_level=0)
    candidates["weight_only_8bit_fp32_compute"] = fp32_compute

    results = {}
    for name, path in candidates.items():
        sess = session(path, SCORING_THREADS)
        batched = onnx_probs(sess, tokenizer, texts)
        alone, seconds = [], []
        for text in texts[:200]:
            started = time.perf_counter()
            alone.append(onnx_probs(sess, tokenizer, [text])[0])
            seconds.append(time.perf_counter() - started)
        alone = np.array(alone)
        results[name] = {
            "size_mb": round(path.stat().st_size / 1e6, 1),
            "agreement_at_0.5": round(float(np.mean((batched >= 0.5) == (reference >= 0.5))), 4),
            "mean_abs_prob_diff": round(float(np.abs(batched - reference).mean()), 4),
            "max_abs_prob_diff": round(float(np.abs(batched - reference).max()), 4),
            "batch_dependence_max": round(float(np.abs(batched[:200] - alone).max()), 4),
            "batch_1_p50_ms": round(1000 * float(np.median(seconds)), 1),
        }
        print(name, results[name], flush=True)
    report = {
        "generated_by": f"uv run python -m indic_hate_ml.quantization_experiment --run {run_name}",
        "model": run_name,
        "sample": f"{SAMPLE} random validation rows (seed 0); reference = ONNX fp32",
        "batch_dependence": "largest change in P(hate) between scoring alone and in a batch of 64, "
        "over the first 200 sampled rows",
        "onnx_threads": SCORING_THREADS,
        "latency_note": "batch_1_p50_ms is for comparing variants within this run only; "
        "the published timings come from benchmark_latency on a quiet machine",
        "variants": results,
        "chosen": "weight_only_8bit",
    }
    out = REPORTS_DIR / "quantization_experiment.json"
    out.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="muril-v2")
    run(parser.parse_args().run)


if __name__ == "__main__":
    main()

"""Export the fine-tuned model to ONNX, quantize its weights to 8 bits and check parity.

    uv run python -m indic_hate_ml.export_onnx --run muril-v2

Writes the serving bundle to ``ml/artifacts/serving/`` (INT8 ``model.onnx``,
``tokenizer.json``, ``model_meta.json``) and ``ml/reports/parity.json``: label
agreement and F1 per language for PyTorch fp32, ONNX fp32 and ONNX INT8, file
sizes, and CPU latency at batch 1 and 64. Latency uses 2 threads to approximate
the free Hugging Face Space CPU, on the same pre-tokenized inputs for every
variant; the laptop is shared, so expect some noise.

Quantization is weight-only: weights are stored as 8-bit integers and activations stay
in fp32. Dynamic INT8 quantization (activations quantized per batch) was tried first and
broke parity: 58% label agreement with PyTorch, and a comment's score changed with the
other comments in its batch, because activation ranges were computed per batch.
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from tokenizers import Tokenizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from indic_hate_ml.inference import batched_probs
from indic_hate_ml.metrics import THRESHOLD_RULE, binary_report, sliced_reports, tune_threshold
from indic_hate_ml.paths import ARTIFACTS_DIR, MODELS_DIR, REPORTS_DIR, SERVING_DIR
from indic_hate_ml.predictions import load_split

THREADS = 2  # for timings, so they stay comparable between runs
# Scoring whole splits is not timed, so it uses the CPUs this process may run on: all of them
# under SLURM (os.cpu_count() would count the whole node and oversubscribe the job's share),
# half of them on a shared laptop.
_ALLOWED = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
SCORING_THREADS = max(THREADS, _ALLOWED if _ALLOWED else (os.cpu_count() or 2) // 2)
MAX_LEN = 128
INPUT_NAMES = ["input_ids", "attention_mask", "token_type_ids"]
Batch = dict[str, np.ndarray]


class LogitsOnly(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # XLM-R's tokenizer gives no token_type_ids, so the graph has two inputs
        extra = {} if token_type_ids is None else {"token_type_ids": token_type_ids}
        return self.model(input_ids=input_ids, attention_mask=attention_mask, **extra).logits


def export_fp32(model: torch.nn.Module, tokenizer: AutoTokenizer, path: Path) -> None:
    sample = tokenizer(["a short example", "another example text"], return_tensors="pt")
    names = [name for name in INPUT_NAMES if name in sample]  # XLM-R has no token_type_ids
    args = tuple(sample[name] for name in names)
    dims = {0: torch.export.Dim.DYNAMIC, 1: torch.export.Dim.DYNAMIC}
    torch.onnx.export(
        LogitsOnly(model).eval(),
        args,
        str(path),
        input_names=names,
        output_names=["logits"],
        dynamic_shapes={name: dims for name in names},
        dynamo=True,
        external_data=False,
    )


def quantize_weights(fp32_path: Path, out_path: Path, accuracy_level: int = 4) -> None:
    """8-bit weights: the embedding lookup (Gather) is quantized by ONNX Runtime's quantizer,
    then every MatMul weight is stored as 8-bit blocks of 32. accuracy_level=4 lets the
    MatMul kernel quantize each input row to int8 on the fly: about 6x faster at batch 1
    than fp32 compute, with the same agreement, and still independent of the batch because
    each row is quantized on its own (ml/reports/quantization_experiment.json)."""
    gather_path = out_path.with_name("model_gather_int8.onnx")
    quantize_dynamic(
        fp32_path, gather_path, weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"]
    )
    try:
        quantizer = MatMulNBitsQuantizer(
            onnx.load(str(gather_path)),
            bits=8,
            block_size=32,
            is_symmetric=True,
            accuracy_level=accuracy_level,
        )
        quantizer.process()
        quantizer.model.save_model_to_file(str(out_path), use_external_data_format=False)
    finally:
        gather_path.unlink(missing_ok=True)


def session(path: Path, threads: int = THREADS) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def serving_tokenizer(path: Path, pad_id: int, pad_token: str) -> Tokenizer:
    """The tokenizer exactly as the API configures it (api/app/model.py)."""
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.enable_truncation(max_length=MAX_LEN)
    tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)
    return tokenizer


def encode(tokenizer: Tokenizer, texts: list[str]) -> Batch:
    encodings = tokenizer.encode_batch(texts)
    return {
        "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
        "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
        "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
    }


def softmax_hate(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return shifted[:, 1] / shifted.sum(axis=1)


def onnx_logits(sess: ort.InferenceSession, batch: Batch) -> np.ndarray:
    inputs = {node.name for node in sess.get_inputs()}  # XLM-R takes no token_type_ids
    return sess.run(["logits"], {k: v for k, v in batch.items() if k in inputs})[0]


def onnx_probs(sess: ort.InferenceSession, tokenizer: Tokenizer, texts: list[str]) -> np.ndarray:
    order = np.argsort([len(t) for t in texts])
    probs = np.empty(len(texts), dtype=np.float32)
    for start in range(0, len(texts), 64):
        index = order[start : start + 64]
        feeds = encode(tokenizer, [texts[i] for i in index])
        probs[index] = softmax_hate(onnx_logits(sess, feeds))
    return probs


def latency(run_batch: Callable[[Batch], object], batches: list[Batch]) -> dict:
    for batch in batches[:5]:
        run_batch(batch)
    times = []
    for batch in batches:
        started = time.perf_counter()
        run_batch(batch)
        times.append((time.perf_counter() - started) * 1000)
    rows = sum(len(b["input_ids"]) for b in batches)
    return {
        "p50": round(float(np.percentile(times, 50)), 2),
        "p95": round(float(np.percentile(times, 95)), 2),
        "comments_per_second": round(rows / (sum(times) / 1000), 1),
    }


def accuracy(
    test: pd.DataFrame, probs: dict[str, np.ndarray], thresholds: dict[str, float]
) -> tuple[dict, dict]:
    """Test macro-F1 (overall and per language) of each variant at its own threshold, and how
    often each variant's decision agrees with PyTorch's."""
    variants = {}
    for name, prob in probs.items():
        cut = thresholds[name]
        scored = test.assign(prob=prob)
        variants[name] = {
            "test_macro_f1": binary_report(test["label"].to_numpy(), prob, cut)["macro_f1"],
            "test_macro_f1_by_language": {
                lang: r["macro_f1"] for lang, r in sliced_reports(scored, cut, "language").items()
            },
        }
    reference = probs["pytorch_fp32"] >= thresholds["pytorch_fp32"]
    agreement = {
        f"{name}_vs_pytorch": {
            "label_agreement_pct": round(
                100 * float(np.mean((probs[name] >= thresholds[name]) == reference)), 3
            ),
            "max_abs_prob_diff": round(
                float(np.max(np.abs(probs[name] - probs["pytorch_fp32"]))), 5
            ),
            "mean_abs_prob_diff": round(
                float(np.mean(np.abs(probs[name] - probs["pytorch_fp32"]))), 6
            ),
        }
        for name in probs
        if name != "pytorch_fp32"
    }
    return variants, agreement


def int8_deltas(variants: dict) -> dict:
    int8, base = variants["onnx_int8"], variants["pytorch_fp32"]
    return {
        "macro_f1_delta": round(int8["test_macro_f1"] - base["test_macro_f1"], 4),
        "macro_f1_delta_by_language": {
            lang: round(int8["test_macro_f1_by_language"][lang] - f1, 4)
            for lang, f1 in base["test_macro_f1_by_language"].items()
        },
    }


def file_mb(path: Path) -> float:
    return round(path.stat().st_size / 1e6, 1)


def cpu_name() -> str:
    try:
        import winreg  # Windows-only lookup for a readable CPU name

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        )
        return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except (ImportError, OSError):
        return platform.processor() or platform.machine()


def run(run_name: str) -> None:
    metrics = json.loads((REPORTS_DIR / "metrics.json").read_text("utf-8"))
    entry = metrics["models"][run_name]
    threshold, data = entry["threshold"], entry["data_version"]
    model_dir = MODELS_DIR / run_name
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, use_kernels=False).eval()
    torch.set_num_threads(SCORING_THREADS)

    work = ARTIFACTS_DIR / "onnx" / run_name
    work.mkdir(parents=True, exist_ok=True)
    fp32_path, int8_path = work / "model_fp32.onnx", work / "model_int8_weight_only.onnx"
    weights = model_dir / "model.safetensors"
    # Reuse files from an interrupted run if they are newer than the model they came from.
    if not fp32_path.exists() or fp32_path.stat().st_mtime < weights.stat().st_mtime:
        export_fp32(model, tokenizer, fp32_path)
    if not int8_path.exists() or int8_path.stat().st_mtime < fp32_path.stat().st_mtime:
        quantize_weights(fp32_path, int8_path)
    sessions = {
        "onnx_fp32": session(fp32_path, SCORING_THREADS),
        "onnx_int8": session(int8_path, SCORING_THREADS),
    }
    tok = serving_tokenizer(
        model_dir / "tokenizer.json", tokenizer.pad_token_id, tokenizer.pad_token
    )

    # Quantization shifts probabilities, so the deployed INT8 model gets its own threshold,
    # tuned on validation like every other model.
    val = load_split(data, "val")
    int8_val = onnx_probs(sessions["onnx_int8"], tok, val["text"].tolist())
    pd.DataFrame({"id": val["id"], "prob": int8_val}).to_parquet(work / "int8_val_probs.parquet")
    thresholds = {
        "pytorch_fp32": threshold,
        "onnx_fp32": threshold,
        "onnx_int8": tune_threshold(val["label"].to_numpy(), int8_val),
    }

    test = load_split(data, "test")
    texts = test["text"].tolist()
    probs = {
        "pytorch_fp32": batched_probs(model, tokenizer, texts, batch_size=64, max_len=MAX_LEN),
        **{name: onnx_probs(sess, tok, texts) for name, sess in sessions.items()},
    }

    rng = np.random.default_rng(0)
    single = [encode(tok, [texts[i]]) for i in rng.choice(len(texts), 200, replace=False)]
    batched = [
        encode(tok, [texts[i] for i in rng.choice(len(texts), 64, replace=False)])
        for _ in range(30)
    ]

    def torch_runner(batch: Batch) -> object:
        with torch.inference_mode():
            return model(**{k: torch.from_numpy(v) for k, v in batch.items()}).logits

    # Timed with THREADS; benchmark_latency.py re-times these on a quiet machine.
    torch.set_num_threads(THREADS)
    timed = {"onnx_fp32": session(fp32_path), "onnx_int8": session(int8_path)}
    runners: dict[str, Callable[[Batch], object]] = {
        "pytorch_fp32": torch_runner,
        **{name: (lambda batch, s=sess: onnx_logits(s, batch)) for name, sess in timed.items()},
    }
    sizes = {
        "pytorch_fp32": file_mb(model_dir / "model.safetensors"),
        "onnx_fp32": file_mb(fp32_path),
        "onnx_int8": file_mb(int8_path),
    }
    scores, agreement = accuracy(test, probs, thresholds)
    variants = {}
    for name, runner in runners.items():
        one, many = latency(runner, single), latency(runner, batched)
        variants[name] = {
            "size_mb": sizes[name],
            "latency_ms": {
                "batch_1": {"p50": one["p50"], "p95": one["p95"]},
                "batch_64": {"p50": many["p50"], "p95": many["p95"]},
            },
            "comments_per_second": many["comments_per_second"],
            **scores[name],
        }
        f1 = scores[name]["test_macro_f1"]
        print(f"{name}: {sizes[name]} MB, batch-1 p50 {one['p50']} ms, F1 {f1:.4f}")

    int8 = variants["onnx_int8"]
    base = variants["pytorch_fp32"]
    parity = {
        "generated_by": f"uv run python -m indic_hate_ml.export_onnx --run {run_name}",
        "model": run_name,
        "thresholds": {name: round(value, 6) for name, value in thresholds.items()},
        "threshold_rule": THRESHOLD_RULE,
        "threshold_note": "PyTorch and ONNX fp32 use the threshold from metrics.json; INT8 uses "
        "its own, tuned on the validation split. Label agreement compares deployed decisions.",
        "test_rows": len(test),
        "variants": variants,
        "agreement": agreement,
        "int8_vs_pytorch": {
            "size_reduction_x": round(base["size_mb"] / int8["size_mb"], 2),
            "batch_1_p95_speedup_x": round(
                base["latency_ms"]["batch_1"]["p95"] / int8["latency_ms"]["batch_1"]["p95"], 2
            ),
            **int8_deltas(scores),
        },
        "hardware": {
            "cpu": cpu_name(),
            "threads": THREADS,
            "logical_cpus": os.cpu_count(),
            "onnxruntime": ort.__version__,
            "torch": torch.__version__,
        },
    }
    (REPORTS_DIR / "parity.json").write_text(json.dumps(parity, indent=2) + "\n", "utf-8")
    write_bundle(run_name, int8_path, model_dir, tokenizer, thresholds["onnx_int8"])
    pd.DataFrame({"id": test["id"], **probs}).to_parquet(work / "parity_probs.parquet")


def write_bundle(
    run_name: str,
    onnx_path: Path,
    model_dir: Path,
    tokenizer: AutoTokenizer,
    threshold: float,
    out_dir: Path = SERVING_DIR,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_path, out_dir / "model.onnx")
    shutil.copy2(model_dir / "tokenizer.json", out_dir / "tokenizer.json")
    digest = hashlib.sha256((out_dir / "model.onnx").read_bytes()).hexdigest()[:8]
    meta = {
        "version": f"{run_name}-int8-{digest}",
        "threshold": threshold,
        "max_len": MAX_LEN,
        "pad_id": tokenizer.pad_token_id,
        "pad_token": tokenizer.pad_token,
        "labels": ["not_hate", "hate"],
    }
    (out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
    print(f"serving bundle written to {out_dir} ({meta['version']})")


def main() -> None:
    # The ONNX exporter prints emoji progress marks that a cp1252 Windows console cannot encode.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="muril-v2")
    run(parser.parse_args().run)


if __name__ == "__main__":
    main()

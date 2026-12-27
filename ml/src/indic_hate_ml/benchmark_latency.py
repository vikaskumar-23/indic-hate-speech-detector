"""Re-measure CPU latency on a quiet machine and update the timing fields of parity.json.

    uv run python -m indic_hate_ml.benchmark_latency [--run muril-v2]

Accuracy and agreement in parity.json are not affected by machine load, timings are.
This command takes the shared machine lock, refuses to start while other processes use
more than 20% of the CPU, records that load, times PyTorch fp32, ONNX fp32 and the
8-bit ONNX model at batch 1 and 64 on the same inputs as ``export_onnx.py``, repeats
the 8-bit batch-64 timing as a sanity check, and releases the lock.
"""

import argparse
import json
import subprocess
import time

import numpy as np
import psutil
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from indic_hate_ml.export_onnx import (
    THREADS,
    encode,
    latency,
    onnx_logits,
    serving_tokenizer,
    session,
)
from indic_hate_ml.gpu_lock import gpu_lock
from indic_hate_ml.paths import ARTIFACTS_DIR, MODELS_DIR, REPORTS_DIR
from indic_hate_ml.predictions import load_split

MAX_OTHER_LOAD = 20.0


def cpu_load_percent(seconds: float = 5.0) -> float:
    """Whole-machine CPU use over a short window (this process is idle meanwhile)."""
    return psutil.cpu_percent(interval=seconds)


def gpu_utilisation() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def cpu_effective_mhz() -> int | None:
    """Current effective CPU clock. A hot laptop throttles, which slows every timing, so the
    clock is recorded before and after. Windows only (performance counter); None elsewhere."""
    try:
        out = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-Counter '\\Processor Information(_Total)\\% Processor Performance')"
                ".CounterSamples.CookedValue",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return round(psutil.cpu_freq().max * float(out.stdout.strip()) / 100)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def wait_for_quiet(max_wait_minutes: int = 30) -> float:
    for _ in range(max_wait_minutes):
        load = cpu_load_percent()
        if load <= MAX_OTHER_LOAD:
            return load
        print(f"CPU load {load:.0f}% from other processes; waiting a minute", flush=True)
        time.sleep(55)
    raise SystemExit("The machine never became quiet enough to time anything.")


def run(run_name: str) -> None:
    parity_path = REPORTS_DIR / "parity.json"
    parity = json.loads(parity_path.read_text("utf-8"))
    if parity["model"] != run_name:
        raise SystemExit(f"parity.json describes {parity['model']}, not {run_name}; export first.")
    metrics = json.loads((REPORTS_DIR / "metrics.json").read_text("utf-8"))
    data = metrics["models"][run_name]["data_version"]
    work = ARTIFACTS_DIR / "onnx" / run_name
    model_dir = MODELS_DIR / run_name
    hf_tok = AutoTokenizer.from_pretrained(model_dir)
    tokenizer = serving_tokenizer(
        model_dir / "tokenizer.json", hf_tok.pad_token_id, hf_tok.pad_token
    )
    texts = load_split(data, "test")["text"].tolist()
    rng = np.random.default_rng(0)
    single = [encode(tokenizer, [texts[i]]) for i in rng.choice(len(texts), 200, replace=False)]
    batched = [
        encode(tokenizer, [texts[i] for i in rng.choice(len(texts), 64, replace=False)])
        for _ in range(30)
    ]
    torch.set_num_threads(THREADS)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, use_kernels=False).eval()

    def torch_runner(batch: dict) -> object:
        with torch.inference_mode():
            return model(**{k: torch.from_numpy(v) for k, v in batch.items()}).logits

    sessions = {
        "onnx_fp32": session(work / "model_fp32.onnx"),
        "onnx_int8": session(work / "model_int8_weight_only.onnx"),
    }
    runners = {"pytorch_fp32": torch_runner} | {
        name: (lambda batch, s=sess: onnx_logits(s, batch)) for name, sess in sessions.items()
    }

    with gpu_lock(poll_seconds=60):
        load_before = wait_for_quiet()
        gpu_before = gpu_utilisation()
        mhz_before = cpu_effective_mhz()
        timings = {name: (latency(r, single), latency(r, batched)) for name, r in runners.items()}
        repeat = latency(runners["onnx_int8"], batched)
        load_after = cpu_load_percent(2)
        mhz_after = cpu_effective_mhz()

    for name, (one, many) in timings.items():
        variant = parity["variants"][name]
        variant["latency_ms"] = {
            "batch_1": {"p50": one["p50"], "p95": one["p95"]},
            "batch_64": {"p50": many["p50"], "p95": many["p95"]},
        }
        variant["comments_per_second"] = many["comments_per_second"]
        print(f"{name}: batch-1 p50 {one['p50']} ms, batch-64 {many['comments_per_second']}/s")
    base, int8 = parity["variants"]["pytorch_fp32"], parity["variants"]["onnx_int8"]
    parity["int8_vs_pytorch"]["batch_1_p95_speedup_x"] = round(
        base["latency_ms"]["batch_1"]["p95"] / int8["latency_ms"]["batch_1"]["p95"], 2
    )
    parity["timing"] = {
        "measured_by": f"uv run python -m indic_hate_ml.benchmark_latency --run {run_name}",
        "measured_at": time.strftime("%Y-%m-%d %H:%M"),
        "cpu_load_before_pct": load_before,
        "cpu_load_after_pct": load_after,
        "gpu_utilisation_before": gpu_before,
        "cpu_effective_mhz_before": mhz_before,
        "cpu_effective_mhz_after": mhz_after,
        "sanity_repeat_int8_batch_64": {
            "p50": repeat["p50"],
            "comments_per_second": repeat["comments_per_second"],
        },
    }
    parity_path.write_text(json.dumps(parity, indent=2) + "\n", "utf-8")
    print(f"timings written to {parity_path} (CPU load before {load_before:.0f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="muril-v2")
    run(parser.parse_args().run)


if __name__ == "__main__":
    main()

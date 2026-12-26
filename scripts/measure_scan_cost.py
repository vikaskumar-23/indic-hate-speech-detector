"""CPU time, wall time and peak memory of scoring one YouTube scan with the served model.

    uv run python scripts/measure_scan_cost.py [--threads 1] [--bundle DIR --out NAME --machine X]

Scores 100 and 500 test comments with the API's own classifier (app.model.OnnxClassifier),
each in a fresh process so peak memory is per scan size, and writes
ml/reports/scan_cost.json. The hosting quota and the default scan size are set from these
numbers. Run it on a quiet machine: it takes the shared machine lock and records CPU load.
"""

import argparse
import json
import multiprocessing
import platform
import time
from pathlib import Path

import psutil

REPO = Path(__file__).resolve().parents[1]

SERVING = REPO / "ml" / "artifacts" / "serving"
SIZES = (100, 500)


def peak_mb(info) -> int:
    """True peak memory of this process: Windows reports it directly, Linux through getrusage."""
    if hasattr(info, "peak_wset"):
        return info.peak_wset >> 20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 10  # kilobytes on Linux


def measure(bundle: Path, texts: list[str], threads: int, out: multiprocessing.Queue) -> None:
    from app.model import OnnxClassifier

    process = psutil.Process()
    started_cpu, started = process.cpu_times(), time.perf_counter()
    classifier = OnnxClassifier(bundle, threads)
    loaded_cpu = process.cpu_times()
    load_seconds = time.perf_counter() - started
    rss_loaded = process.memory_info().rss
    scan_started = time.perf_counter()
    classifier.predict_proba(texts)
    done_cpu = process.cpu_times()
    info = process.memory_info()
    out.put(
        {
            "comments": len(texts),
            "model_load_seconds": round(load_seconds, 2),
            "model_load_cpu_seconds": round(
                loaded_cpu.user + loaded_cpu.system - started_cpu.user - started_cpu.system, 2
            ),
            "scan_wall_seconds": round(time.perf_counter() - scan_started, 2),
            "scan_cpu_seconds": round(
                done_cpu.user + done_cpu.system - loaded_cpu.user - loaded_cpu.system, 2
            ),
            "rss_after_load_mb": rss_loaded >> 20,
            "peak_rss_mb": peak_mb(info),
        }
    )


def main() -> None:
    # Imported here, not at the top: worker processes re-import this module, and these pull in
    # pandas and PyTorch, which would inflate the memory being measured.
    from indic_hate_ml.benchmark_latency import cpu_effective_mhz
    from indic_hate_ml.gpu_lock import gpu_lock
    from indic_hate_ml.predictions import load_split

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--bundle", type=Path, default=SERVING)
    parser.add_argument("--out", default="scan_cost.json", help="file name in ml/reports")
    parser.add_argument("--machine", default="laptop", help="a label; never a host name")
    args = parser.parse_args()
    pool = load_split("v2", "test").sample(max(SIZES), random_state=0)["text"].tolist()
    results = []
    with gpu_lock(poll_seconds=60):
        load = psutil.cpu_percent(interval=5)
        mhz = [cpu_effective_mhz()]
        for size in SIZES:
            # spawn (Windows' default) also on Linux: a forked worker inherits PyTorch and pandas
            ctx = multiprocessing.get_context("spawn")
            queue: multiprocessing.Queue = ctx.Queue()
            worker = ctx.Process(
                target=measure, args=(args.bundle, pool[:size], args.threads, queue)
            )
            worker.start()
            results.append(queue.get())
            worker.join()
            mhz.append(cpu_effective_mhz())
            print(results[-1], flush=True)
    meta = json.loads((args.bundle / "model_meta.json").read_text("utf-8"))
    report = {
        "generated_by": "uv run python scripts/measure_scan_cost.py --threads "
        f"{args.threads} --machine {args.machine}",
        "model_version": meta["version"],
        "onnx_threads": args.threads,
        "machine": f"{platform.processor() or platform.machine()} ({platform.system()}), "
        f"{args.machine}",
        "cpu_load_before_pct": load,
        "cpu_effective_mhz_before_and_after_each_scan": mhz,
        "comments": "random test-split comments (seed 0), cleaned text as the API scores it",
        "scans": results,
    }
    out = REPO / "ml" / "reports" / args.out
    out.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

"""Time a running deployment: cold start, single-comment latency and 500-comment scans.

    uv run python scripts/benchmark_scan.py https://<deployment>

Run it after the app has been idle for at least 15 minutes, so the first request is a cold
start. Scans each video once (distinct videos, so the server cache is not hit) and writes
``ml/reports/app_benchmark.json``. Costs about six YouTube API quota units per video.
"""

import argparse
import json
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

VIDEOS = ("dQw4w9WgXcQ", "kJQP7kiw5Fk", "9bZkp7q19f0")
OUT = Path(__file__).resolve().parents[1] / "ml" / "reports" / "app_benchmark.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base_url")
    base = parser.parse_args().base_url.rstrip("/")
    runs = []
    with httpx.Client(timeout=300) as client:
        started = time.perf_counter()
        client.get(f"{base}/health").raise_for_status()
        first_ms = round((time.perf_counter() - started) * 1000)
        predict_ms = []
        for i in range(10):
            started = time.perf_counter()
            client.post(f"{base}/api/predict", json={"texts": [f"benchmark comment {i}"]})
            predict_ms.append(round((time.perf_counter() - started) * 1000))
        print(f"first request {first_ms} ms; single comment {statistics.median(predict_ms)} ms")
        for video in VIDEOS:
            started = time.perf_counter()
            response = client.post(f"{base}/api/youtube", json={"url": video, "max_comments": 500})
            wall_ms = round((time.perf_counter() - started) * 1000)
            if response.status_code != 200:
                print(f"{video}: HTTP {response.status_code}", response.text[:200], file=sys.stderr)
                continue
            summary = response.json()["summary"]
            runs.append(
                {
                    "video_id": video,
                    "comments": summary["total"],
                    "fetch_ms": summary["fetch_ms"],
                    "inference_ms": summary["inference_ms"],
                    "request_ms": wall_ms,
                    "cached": response.json()["cached"],
                }
            )
            print(runs[-1])
    if not runs:
        sys.exit("No successful scans.")
    report = {
        "generated_by": f"uv run python scripts/benchmark_scan.py {base}",
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "target": base,
        "first_request_ms": first_ms,
        "first_request_note": "GET /health as the first request after at least 15 idle minutes "
        "(a cold start, including loading the model)",
        "single_comment_request_ms": {
            "median": statistics.median(predict_ms),
            "max": max(predict_ms),
        },
        "runs": runs,
        "median_request_ms": statistics.median(r["request_ms"] for r in runs),
        "median_inference_ms": statistics.median(r["inference_ms"] for r in runs),
        "median_comments": statistics.median(r["comments"] for r in runs),
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

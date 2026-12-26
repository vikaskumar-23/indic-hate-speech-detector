"""CI metric gate: block a model version whose test scores drop.

    python -m indic_hate_ml.metric_gate BASE_METRICS_JSON NEW_METRICS_JSON

Fails when the test macro-F1 of the report's ``primary_model``, or any language's macro-F1,
falls by more than ``TOLERANCE`` compared with the base report (the version on
``main``). CI cannot train, so it checks the report committed with each model.

In ``ml/reports/metrics.json`` the primary model is MuRIL v2, the second model in the site's
chooser. The gate does not cover the default, XLM-R v3-syn-nohx: its scores are in
``ml/reports/v3/golive_nohx.json``, from one read of the frozen test under the go-live rule.
"""

import argparse
import json
import sys
from pathlib import Path

TOLERANCE = 0.01


def _scores(report: dict) -> dict[str, float] | None:
    model = report.get("models", {}).get(report.get("primary_model", ""))
    if model is None:
        return None
    test = model["test"]
    scores = {"overall": test["overall"]["macro_f1"]}
    scores |= {lang: r["macro_f1"] for lang, r in test["by_language"].items()}
    return scores


def compare(base: dict, new: dict, tolerance: float = TOLERANCE) -> list[str]:
    """Return one message per score that dropped too far (empty list = pass)."""
    old_scores, new_scores = _scores(base), _scores(new) or {}
    if old_scores is None:
        return []
    failures = []
    for name, old in old_scores.items():
        if name not in new_scores:
            failures.append(f"{name} macro-F1 missing from new report")
        elif new_scores[name] < old - tolerance:
            failures.append(f"{name} macro-F1 {old:.4f} -> {new_scores[name]:.4f}")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    if not args.base.exists():
        print("No base report; nothing to compare.")
        return
    failures = compare(json.loads(args.base.read_text()), json.loads(args.new.read_text()))
    for failure in failures:
        print(f"Metric drop: {failure}", file=sys.stderr)
    if failures:
        sys.exit(1)
    print("Metric gate passed.")


if __name__ == "__main__":
    main()

"""Test metrics for every model from its saved predictions.

    uv run python -m indic_hate_ml.evaluate

Writes ``ml/reports/metrics.json`` (rendered by the Model card page and checked
by the CI metric gate) and the figures in ``ml/reports/figures/``. Each model's
decision threshold is tuned on its own validation split only.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from indic_hate_ml.metrics import THRESHOLD_RULE, binary_report, sliced_reports, tune_threshold
from indic_hate_ml.paths import FIGURES_DIR, REPORTS_DIR
from indic_hate_ml.predictions import available_runs, load_predictions, load_split
from indic_hate_ml.prepare_data import near_duplicate_mask

PRIMARY_RUN = "muril-v2"
COMPARISON_VERSION = "v2"
LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "mr": "Marathi", "bn": "Bengali"}
LABEL_DEFINITION = (
    "1 = hateful or offensive (the union of the source datasets' hate, offensive, abusive and "
    "profane classes); 0 = neither."
)


def _with_probs(rows: pd.DataFrame, probs: pd.DataFrame) -> pd.DataFrame:
    merged = rows.merge(probs, on="id", how="inner", validate="one_to_one")
    if len(merged) != len(rows):
        raise ValueError("predictions do not cover every row of the split")
    return merged


def _test_block(test: pd.DataFrame, threshold: float, own_version: bool = True) -> dict:
    """Test metrics. Near-duplicate flags refer to the split's own training data, so the
    near-duplicate-free score is only reported for a model's own data version."""
    block = {
        "overall": binary_report(test["label"].to_numpy(), test["prob"].to_numpy(), threshold),
        "overall_at_0.5": binary_report(test["label"].to_numpy(), test["prob"].to_numpy(), 0.5),
        "by_language": sliced_reports(test, threshold, "language"),
        "by_source": sliced_reports(test, threshold, "source"),
        "by_script": sliced_reports(test, threshold, "script"),
    }
    if own_version:
        clean = test[~test["near_dup"]]
        block["excluding_near_duplicates"] = binary_report(
            clean["label"].to_numpy(), clean["prob"].to_numpy(), threshold
        )
    return block


def runs_with_test_predictions() -> list[str]:
    runs = []
    for run in available_runs():
        if "test" in load_predictions(run)[1]:
            runs.append(run)
        else:
            print(f"{run}: skipped, no test predictions (a --fold run saves none)")
    return runs


def evaluate_run(run: str) -> tuple[dict, dict[str, pd.DataFrame]]:
    meta, probs = load_predictions(run)
    data = meta["data_version"]
    val = _with_probs(load_split(data, "val"), probs["val"])
    threshold = tune_threshold(val["label"].to_numpy(), val["prob"].to_numpy())
    tests = {data: _with_probs(load_split(data, "test"), probs["test"])}
    if "test_v2" in probs:
        tests["v2"] = _with_probs(load_split("v2", "test"), probs["test_v2"])
    keep = ("model", "kind", "data_version", "mlflow_run_id", "train_seconds", "params")
    result = {
        **{k: meta[k] for k in keep if k in meta},
        "threshold": round(threshold, 6),
        "val": binary_report(val["label"].to_numpy(), val["prob"].to_numpy(), threshold),
        "test": _test_block(tests[data], threshold),
    }
    if data != COMPARISON_VERSION and COMPARISON_VERSION in tests:
        result[f"test_{COMPARISON_VERSION}"] = _test_block(
            tests[COMPARISON_VERSION], threshold, own_version=False
        )
    return result, {version: df.assign(threshold=threshold) for version, df in tests.items()}


def hindi_fix(scored: dict[str, dict[str, pd.DataFrame]]) -> dict:
    """Same architecture trained on v1 vs v2, both scored on the clean v2 Hindi test rows."""
    v2_test = load_split("v2", "test")
    hindi = v2_test[v2_test["language"] == "hi"]
    v1_train = load_split("v1", "train")
    seen = near_duplicate_mask(v1_train.loc[v1_train["language"] == "hi", "text"], hindi["text"])
    unseen_ids = set(hindi.loc[~seen, "id"])
    result: dict = {
        "test_rows": len(hindi),
        "rows_near_duplicate_to_v1_training_text": int(seen.sum()),
        "models": {},
    }
    for family in ("muril", "xlmr", "tfidf"):
        before, after = scored.get(f"{family}-v1"), scored.get(f"{family}-v2")
        if not before or not after or "v2" not in before:
            continue
        entry = {}
        for label, frame in (("before", before["v2"]), ("after", after["v2"])):
            rows = frame[frame["language"] == "hi"]
            fresh = rows[rows["id"].isin(unseen_ids)]
            threshold = float(rows["threshold"].iloc[0])
            entry[label] = {
                "all": binary_report(rows["label"].to_numpy(), rows["prob"].to_numpy(), threshold),
                "excluding_v1_near_duplicates": binary_report(
                    fresh["label"].to_numpy(), fresh["prob"].to_numpy(), threshold
                ),
                "by_source": sliced_reports(rows, threshold, "source"),
            }
        v1_own = before["v1"][before["v1"]["language"] == "hi"]
        entry["before_on_original_hindi_test"] = binary_report(
            v1_own["label"].to_numpy(),
            v1_own["prob"].to_numpy(),
            float(v1_own["threshold"].iloc[0]),
        )
        result["models"][family] = entry
    return result


def plot_confusion(report: dict, title: str, path: str) -> None:
    matrix = np.array(report["confusion"])
    fig, ax = plt.subplots(figsize=(4, 3.6), dpi=150)
    ax.imshow(matrix, cmap="Greys")
    for (i, j), value in np.ndenumerate(matrix):
        colour = "white" if value > matrix.max() / 2 else "black"
        ax.text(j, i, f"{value:,}", ha="center", va="center", color=colour, fontsize=11)
    ax.set_xticks([0, 1], ["not hate", "hate"])
    ax.set_yticks([0, 1], ["not hate", "hate"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / path)
    plt.close(fig)


def plot_language_f1(models: dict[str, dict], runs: list[str], path: str) -> None:
    languages = list(LANGUAGE_NAMES)
    width = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(7, 3.4), dpi=150)
    for offset, run in enumerate(runs):
        by_language = models[run]["test"]["by_language"]
        scores = [by_language[lang]["macro_f1"] for lang in languages]
        ax.bar(np.arange(len(languages)) + offset * width, scores, width, label=run)
    ax.set_xticks(np.arange(len(languages)) + width * (len(runs) - 1) / 2)
    ax.set_xticklabels([LANGUAGE_NAMES[lang] for lang in languages])
    ax.set_ylabel("Test macro-F1")
    ax.set_ylim(0.4, 1.0)
    ax.legend(fontsize=8, ncol=len(runs), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / path)
    plt.close(fig)


def main() -> None:
    models, scored = {}, {}
    for run in runs_with_test_predictions():
        models[run], scored[run] = evaluate_run(run)
        print(f"{run:12s} test macro-F1 {models[run]['test']['overall']['macro_f1']:.4f}")
    comparison = [r for r in models if models[r]["data_version"] == COMPARISON_VERSION]
    comparison.sort(key=lambda r: -models[r]["test"]["overall"]["macro_f1"])
    test = load_split(COMPARISON_VERSION, "test")
    report = {
        "generated_by": "uv run python -m indic_hate_ml.evaluate",
        "primary_model": PRIMARY_RUN,
        "label_definition": LABEL_DEFINITION,
        "threshold_rule": THRESHOLD_RULE,
        "languages": LANGUAGE_NAMES,
        "test_set": {
            "data_version": COMPARISON_VERSION,
            "rows": len(test),
            "rows_by_language": test["language"].value_counts().astype(int).to_dict(),
        },
        "comparison": comparison,
        "models": models,
        "hindi_fix": hindi_fix(scored),
    }
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    if PRIMARY_RUN in models:
        plot_confusion(
            models[PRIMARY_RUN]["test"]["overall"],
            f"{PRIMARY_RUN}: test set (n={len(test):,})",
            "confusion_matrix.png",
        )
    if comparison:
        plot_language_f1(models, comparison, "f1_by_language.png")
    out = REPORTS_DIR / "metrics.json"
    out.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

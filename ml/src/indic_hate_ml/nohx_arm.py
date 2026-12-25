"""Arm v3-syn-nohx: v3-syn without the HateXplain training rows (written 2026-12-25, before any of
its runs).

    uv run python -m indic_hate_ml.nohx_arm verdict    # after its 6 runs
    uv run python -m indic_hate_ml.nohx_arm finalize   # 8-bit export of each passing model
    uv run python -m indic_hate_ml.golive_check --finalists nohx_finalists.json \
        --out golive_nohx.json

Why. The v3 finalists failed the go-live rule on English only. On validation the loss is on the
original English rows and comes from normal comments flagged; HateXplain follows another label
definition (v2 models flagged 41-48% of its "normal" posts), and training on it with one threshold
for all languages moved the English decision boundary. v3-nohx was the only arm whose English
original rows went up.

Runs: e-<model>-v3synnohx-s1..3, MuRIL and XLM-R, with the finalists' setting (learning rate 2e-5,
4 epochs, frozen embeddings). Compared with v2 (a-<model>-v2-s1..3) and v3-syn
(c-<model>-v3syn-lr2e-05-e4-frz-s1..3), 3 seeds each.

THRESHOLD POLICY. For this arm, and for v2 and v3-syn in this comparison, every run's threshold is
chosen by the step 04 rule on the v3 validation rows WITHOUT the HateXplain rows, because those rows
follow another label definition and would move the cut-off again. All scores below are on those
same rows (English = the original English rows). The selection number is not used: HateXplain's
own validation rows sit in its English group.

RULE, per model, means over 3 seeds. A model passes when all hold:
1. English original rows: macro-F1 no lower than the same model's v2 mean.
2. Romanised group: macro-F1 at least v3-syn's mean minus 0.01.
3. Hindi, Marathi, Bengali: each at least the same model's v2 mean minus 0.01.
4. Normal validation comments of 1 to 5 words: flagged no more often than v3-syn by more than 1
   point.
The verdict is per model: a model that passes goes on alone. Its finalist is the run with the
median of the mean macro-F1 over English original rows, Hindi, Marathi, Bengali and romanised (the
selection number without HateXplain). A passing model is exported to 8 bits with a threshold chosen
by the same policy, and then judged by the unchanged go-live rule (golive_check.py).

MuRIL is the default model. If MuRIL passes everything, including the go-live rule, it can replace
the live model. If only XLM-R passes, it becomes a choice in the model chooser, not the default.

TEST REUSE, stated openly. The frozen v2 test was read once for the v3-syn finalists. A finalist
from this arm reads it a second time. This is the only extra read: no further arms after this one.
If this arm fails, the choice between the live model and v3-syn goes to the author as it stands.
"""

import argparse
import json
import statistics

import numpy as np
import pandas as pd

from indic_hate_ml.compare_runs import run_scores
from indic_hate_ml.paths import REPORTS_DIR

CHAIN_DIR = REPORTS_DIR / "v3"
MODELS = ("muril", "xlmr")
RUNS = {
    "v2": "a-{m}-v2-s{s}",
    "v3-syn": "c-{m}-v3syn-lr2e-05-e4-frz-s{s}",
    "v3-syn-nohx": "e-{m}-v3synnohx-s{s}",
}
GROUPS = ("english_original_rows", "hi", "mr", "bn", "rom")


def without_hatexplain(val: pd.DataFrame) -> pd.DataFrame:
    return val[val["source"] != "hatexplain"].reset_index(drop=True)


def summarise(scores: list[dict]) -> dict:
    """Means over seeds of the numbers the rule reads."""

    def value(s: dict, g: str) -> float:
        return (
            s["english_original_rows"]
            if g == "english_original_rows"
            else s["macro_f1_by_group"][g]
        )

    return {
        **{g: round(statistics.mean(value(s, g) for s in scores), 4) for g in GROUPS},
        "short_normal_flagged_pct": round(
            statistics.mean(s["normal_flagged_pct"]["one_to_five_words"] for s in scores), 2
        ),
        "seeds": len(scores),
    }


def judge(v2: dict, syn: dict, arm: dict) -> dict:
    checks = {
        "english_original_not_below_v2": arm["english_original_rows"]
        >= v2["english_original_rows"],
        "romanised_within_0.01_of_v3syn": arm["rom"] >= syn["rom"] - 0.01,
        "hi_mr_bn_within_0.01_of_v2": all(arm[g] >= v2[g] - 0.01 for g in ("hi", "mr", "bn")),
        "short_flags_within_1_point_of_v3syn": arm["short_normal_flagged_pct"]
        <= syn["short_normal_flagged_pct"] + 1.0,
    }
    return {"checks": checks, "passes": all(checks.values())}


def median_run(named: dict[str, dict]) -> str:
    def mean5(s: dict) -> float:
        return float(
            np.mean(
                [
                    s["english_original_rows"],
                    *(s["macro_f1_by_group"][g] for g in ("hi", "mr", "bn", "rom")),
                ]
            )
        )

    ordered = sorted(named, key=lambda run: mean5(named[run]))
    return ordered[len(ordered) // 2]


def verdict() -> dict:
    from indic_hate_ml.predictions import load_predictions, load_split

    val = without_hatexplain(load_split("v3", "val"))
    out, finalists = {"models": {}}, {}
    for model in MODELS:
        per_arm, named = {}, {}
        for arm, pattern in RUNS.items():
            scores = []
            for seed in (1, 2, 3):
                run = pattern.format(m=model, s=seed)
                try:
                    meta, preds = load_predictions(run)
                except FileNotFoundError:
                    continue
                key = "val" if meta["data_version"].startswith("v3") else "val_v3"
                merged = val.merge(preds[key], on="id")
                s = run_scores(merged, merged["prob"].to_numpy())
                scores.append(s)
                if arm == "v3-syn-nohx":
                    named[run] = s
            per_arm[arm] = summarise(scores) if scores else None
        if any(v is None or v["seeds"] < 2 for v in per_arm.values()):
            out["models"][model] = {"arms": per_arm, "passes": False, "note": "runs missing"}
            continue
        result = judge(per_arm["v2"], per_arm["v3-syn"], per_arm["v3-syn-nohx"])
        out["models"][model] = {"arms": per_arm, **result}
        if result["passes"]:
            finalists[model] = {"run": median_run(named)}
            out["models"][model]["finalist"] = finalists[model]["run"]
    (CHAIN_DIR / "nohx_decision.json").write_text(json.dumps(out, indent=2) + "\n", "utf-8")
    (CHAIN_DIR / "nohx_finalists.json").write_text(json.dumps(finalists, indent=2) + "\n", "utf-8")
    return out


def finalize() -> dict:
    from indic_hate_ml.finalize_v3 import finalist

    finalists = json.loads((CHAIN_DIR / "nohx_finalists.json").read_text("utf-8"))
    done = {}
    for model, choice in finalists.items():
        path = CHAIN_DIR / f"finalist_nohx_{model}.json"
        if not path.exists():
            result = finalist(choice["run"], exclude_sources=("hatexplain",))
            path.write_text(json.dumps(result, indent=2) + "\n", "utf-8")
        done[model] = path.name
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["verdict", "finalize"])
    step = parser.parse_args().step
    print(json.dumps(verdict() if step == "verdict" else finalize(), indent=2))


if __name__ == "__main__":
    main()

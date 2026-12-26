"""Apply the go-live rule (UPDATE-2 W4, written before any v3 result) to the v3 finalists.

    uv run python -m indic_hate_ml.golive_check

A v3 model replaces the live one only if, compared with the live 8-bit model on the same
held-out rows, (1) fewer normal comments in Hindi or Urdu typed in English letters are flagged,
(2) fewer normal comments of 1 to 5 words are flagged, and (3) no original language (English,
Hindi, Marathi, Bengali on the frozen v2 test) loses more than 0.01 macro-F1. Anything else is a
trade-off for the author to decide. Every model is the 8-bit bundle that would be served, scored
with its own validation threshold; nothing here is chosen on these rows. Writes
ml/reports/v3/golive_check.json, with each group's macro-F1, hate recall, normal comments flagged
and row count, and a paired bootstrap interval for each finalist's change per language; the
probabilities are kept in ml/artifacts/golive/ so the report can be recomputed without scoring.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from indic_text import clean_text

from indic_hate_ml.metrics import binary_report
from indic_hate_ml.paths import ARTIFACTS_DIR, ML_DIR, SERVING_DIR
from indic_hate_ml.predictions import load_split
from indic_hate_ml.select_next import CHAIN_DIR

OLD_LANGUAGES = ("en", "hi", "mr", "bn")
MAX_DROP = 0.01
BOOTSTRAP = 2000
# The rule as written in the docstring's second paragraph, up to "to decide.", for the report.
RULE = " ".join(__doc__.split("\n\n")[2].split("to decide.")[0].split()) + " to decide."


def flagged_pct(frame: pd.DataFrame, prob: np.ndarray, threshold: float) -> float:
    normal = frame["label"].to_numpy() == 0
    return round(100 * float((prob[normal] >= threshold).mean()), 2)


def group_report(y: np.ndarray, prob: np.ndarray, threshold: float | np.ndarray) -> dict:
    # one threshold for all rows, or one per row (latin_cutoff.py)
    r = binary_report(y, prob, threshold)
    return {
        "rows": len(y),
        "macro_f1": round(r["macro_f1"], 4),
        "hate_recall": round(r["hate_recall"], 4),
        "normal_flagged_pct": round(100 * float((prob >= threshold)[y == 0].mean()), 2),
    }


def paired_bootstrap(y, p_old, t_old, p_new, t_new, n=BOOTSTRAP, seed=0) -> list[float]:
    """95% interval of macro-F1(new) - macro-F1(old), resampling the same rows for both."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        diffs.append(
            binary_report(y[i], p_new[i], t_new)["macro_f1"]
            - binary_report(y[i], p_old[i], t_old)["macro_f1"]
        )
    return [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)]


def score_bundle(bundle: Path) -> dict:
    # ONNX tools are in the train extra; CI imports this module only for `verdict`
    from indic_hate_ml.export_onnx import SCORING_THREADS, onnx_probs, serving_tokenizer, session

    meta = json.loads((bundle / "model_meta.json").read_text("utf-8"))
    tok = serving_tokenizer(bundle / "tokenizer.json", meta["pad_id"], meta["pad_token"])
    sess = session(bundle / "model.onnx", SCORING_THREADS)
    t = meta["threshold"]
    v2, v3 = load_split("v2", "test"), load_split("v3", "test")
    rom_csv = pd.read_csv(ML_DIR / "data" / "v3" / "romanised_test.csv")
    rom_csv = rom_csv.assign(text=rom_csv["text"].map(clean_text))
    p_v2 = onnx_probs(sess, tok, v2["text"].tolist())
    p_v3 = onnx_probs(sess, tok, v3["text"].tolist())
    p_rom = onnx_probs(sess, tok, rom_csv["text"].tolist())
    rom = v3["language"].to_numpy() == "rom"
    short = v3["text"].str.split().str.len().between(1, 5).to_numpy()
    romanised = pd.concat([v3[rom], rom_csv], ignore_index=True)
    p_romanised = np.concatenate([p_v3[rom], p_rom])
    saved = pd.concat(
        [
            v2[["id", "label", "language"]].assign(set="v2_test", prob=p_v2),
            v3[["id", "label", "language"]].assign(set="v3_test", short=short, prob=p_v3),
            rom_csv[["id", "label"]].assign(set="romanised_test", prob=p_rom),
        ],
        ignore_index=True,
    )
    out_dir = ARTIFACTS_DIR / "golive"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved.to_parquet(out_dir / f"{meta['version']}.parquet", index=False)
    y_v2 = v2["label"].to_numpy()
    groups = {
        f"v2_test_{lang}": group_report(
            y_v2[(v2["language"] == lang).to_numpy()], p_v2[(v2["language"] == lang).to_numpy()], t
        )
        for lang in OLD_LANGUAGES
    }
    groups["romanised"] = group_report(romanised["label"].to_numpy(), p_romanised, t)
    groups["short_1_to_5_words"] = group_report(v3.loc[short, "label"].to_numpy(), p_v3[short], t)
    return {
        "groups": groups,
        "version": meta["version"],
        "threshold": round(t, 4),
        "normal_flagged_pct": {
            "romanised": flagged_pct(romanised, np.concatenate([p_v3[rom], p_rom]), t),
            "short_1_to_5_words": flagged_pct(v3[short], p_v3[short], t),
        },
        "rows": {"romanised": len(romanised), "short_1_to_5_words": int(short.sum())},
        "v2_test_macro_f1": {
            lang: round(
                binary_report(
                    v2.loc[v2["language"] == lang, "label"].to_numpy(),
                    p_v2[(v2["language"] == lang).to_numpy()],
                    t,
                )["macro_f1"],
                4,
            )
            for lang in OLD_LANGUAGES
        },
    }


def verdict(live: dict, new: dict) -> dict:
    lower = {
        k: new["normal_flagged_pct"][k] < live["normal_flagged_pct"][k]
        for k in ("romanised", "short_1_to_5_words")
    }
    change = {
        lang: round(new["v2_test_macro_f1"][lang] - live["v2_test_macro_f1"][lang], 4)
        for lang in OLD_LANGUAGES
    }
    return {
        "fewer_normal_flagged": lower,
        "old_language_change": change,
        "passes": all(lower.values()) and min(change.values()) >= -MAX_DROP,
    }


def language_intervals(live: dict, new: dict) -> dict:
    """Paired bootstrap of the per-language macro-F1 change on the v2 test, from saved scores."""
    folder = ARTIFACTS_DIR / "golive"
    old = pd.read_parquet(folder / f"{live['version']}.parquet").query("set == 'v2_test'")
    cur = pd.read_parquet(folder / f"{new['version']}.parquet").query("set == 'v2_test'")
    both = old.merge(cur[["id", "prob"]], on="id", suffixes=("_old", "_new"))
    out = {}
    for lang in OLD_LANGUAGES:
        part = both[both["language"] == lang]
        out[lang] = paired_bootstrap(
            part["label"].to_numpy(),
            part["prob_old"].to_numpy(),
            live["threshold"],
            part["prob_new"].to_numpy(),
            new["threshold"],
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="golive_check.json", help="file name in ml/reports/v3")
    parser.add_argument("--finalists", default="finalists.json", help="file name in ml/reports/v3")
    args = parser.parse_args()
    out_name = args.out
    finalists = json.loads((CHAIN_DIR / args.finalists).read_text("utf-8"))
    live = score_bundle(SERVING_DIR)
    out = {"rule": RULE, "live": live, "finalists": {}}
    for model, choice in finalists.items():
        bundle = ARTIFACTS_DIR / "serving_v3" / choice["run"]
        if not (bundle / "model.onnx").exists():  # finalize failed for this model
            out["finalists"][model] = {"run": choice["run"], "missing": str(bundle)}
            continue
        new = score_bundle(bundle)
        out["finalists"][model] = new | {
            "verdict": verdict(live, new),
            "macro_f1_change_95ci": language_intervals(live, new),
        }
    (CHAIN_DIR / out_name).write_text(json.dumps(out, indent=2) + "\n", "utf-8")
    print(json.dumps({m: f.get("verdict", f) for m, f in out["finalists"].items()}, indent=2))


if __name__ == "__main__":
    main()

"""Choose a lower cut-off for comments in English letters for XLM-R v3, then report the test once.

    uv run python -m indic_hate_ml.latin_cutoff

XLM-R v3 found less English hate than MuRIL v2 (71.5% against 78.0% on test). The cut-off is chosen
on English validation rows only: the lowest step whose share of normal comments flagged is not
above MuRIL v2's. It applies to every comment written mostly in English letters, because serving
knows the script and not the language, so Hindi typed in English letters is reported next to it.
All other comments keep the model's own cut-off.

Validation scores are kept in ml/artifacts/golive/, where golive_check.py has put the test scores.
Writes ml/reports/v3/latin_cutoff.json.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from indic_text import clean_text, detect_script

from indic_hate_ml.golive_check import OLD_LANGUAGES, flagged_pct, group_report
from indic_hate_ml.paths import ARTIFACTS_DIR, ML_DIR, SERVING_DIR
from indic_hate_ml.predictions import load_split
from indic_hate_ml.select_next import CHAIN_DIR

STEPS = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55)
SCORES = ARTIFACTS_DIR / "golive"
ROMANISED_VAL_ROWS = 1500  # a fixed random sample, to keep the run short


def choose(flagged: dict[float, float], limit: float) -> float:
    """The lowest step at which no more normal comments are flagged than `limit` (percent)."""
    return min(step for step, pct in flagged.items() if pct <= limit)


def cutoffs(texts: list[str], other: float, latin: float) -> np.ndarray:
    """The cut-off of each comment, by the script most of its letters are in."""
    return np.array([latin if detect_script(text) == "Latin" else other for text in texts])


def validation_rows() -> pd.DataFrame:
    v2, rom = load_split("v2", "val"), load_split("v3-rom", "val")
    rom = rom[rom["source"] == "roman_urdu_toxic"].sample(ROMANISED_VAL_ROWS, random_state=0)
    return pd.concat(
        [v2[v2["language"] == "en"].assign(group="english"), rom.assign(group="romanised")],
        ignore_index=True,
    )


def validation_scores(bundle: Path, rows: pd.DataFrame) -> np.ndarray:
    from indic_hate_ml.export_onnx import onnx_probs, serving_tokenizer, session

    meta = json.loads((bundle / "model_meta.json").read_text("utf-8"))
    saved = SCORES / f"latin_val_{meta['version']}.parquet"
    if not saved.exists():
        tok = serving_tokenizer(bundle / "tokenizer.json", meta["pad_id"], meta["pad_token"])
        prob = onnx_probs(session(bundle / "model.onnx", 6), tok, rows["text"].tolist())
        rows[["id"]].assign(prob=prob).to_parquet(saved, index=False)
    scores = pd.read_parquet(saved)
    assert scores["id"].tolist() == rows["id"].tolist(), f"{saved} is for other rows; delete it"
    return scores["prob"].to_numpy()


def by_group(rows: pd.DataFrame, prob: np.ndarray, threshold: float) -> dict:
    return {
        str(name): group_report(part["label"].to_numpy(), prob[part.index], threshold)
        for name, part in rows.groupby("group")
    }


def golive_groups(version: str, other: float, latin: float) -> dict:
    """The groups of golive_check.py, from its saved scores, with a cut-off per comment."""
    scores = pd.read_parquet(SCORES / f"{version}.parquet")
    rom = pd.read_csv(ML_DIR / "data" / "v3" / "romanised_test.csv")
    texts = {
        "v2_test": load_split("v2", "test"),
        "v3_test": load_split("v3", "test"),
        "romanised_test": rom.assign(text=rom["text"].map(clean_text)),
    }
    for name, frame in texts.items():
        part = scores["set"] == name
        assert scores.loc[part, "id"].tolist() == frame["id"].tolist(), name
        scores.loc[part, "text"] = frame["text"].to_numpy()
    cut = cutoffs(scores["text"].tolist(), other, latin)
    v2 = scores["set"] == "v2_test"
    parts = {f"v2_test_{lang}": v2 & (scores["language"] == lang) for lang in OLD_LANGUAGES}
    parts["romanised"] = (scores["language"] == "rom") | (scores["set"] == "romanised_test")
    parts["short_1_to_5_words"] = scores["short"].eq(True)
    label, prob = scores["label"].to_numpy(), scores["prob"].to_numpy()
    return {name: group_report(label[m], prob[m], cut[m]) for name, m in parts.items()}


def main() -> None:
    before = json.loads((CHAIN_DIR / "golive_nohx.json").read_text("utf-8"))
    live, xlmr = before["live"], before["finalists"]["xlmr"]
    rows = validation_rows()
    english = rows["group"] == "english"
    bundles = (SERVING_DIR, ARTIFACTS_DIR / "serving_v3" / "e-xlmr-v3synnohx-s2")
    with ThreadPoolExecutor(2) as pool:
        p_live, p_xlmr = pool.map(lambda bundle: validation_scores(bundle, rows), bundles)
    limit = flagged_pct(rows[english], p_live[english], live["threshold"])
    latin = choose({t: flagged_pct(rows[english], p_xlmr[english], t) for t in STEPS}, limit)
    out = {
        "rule": "The lowest cut-off, in steps of 0.05 from 0.2, whose share of normal English "
        "validation comments flagged is not above that of MuRIL v2 at its own cut-off.",
        "note": "Chosen on validation after the author reported a missed English comment. The "
        "test scores were read twice before (golive_check.json, golive_nohx.json); this report "
        "reads them again at the new cut-off, after it was chosen.",
        "validation": {
            "muril_v2": by_group(rows, p_live, live["threshold"]),
            "xlmr_v3": {
                str(t): by_group(rows, p_xlmr, t) for t in (*STEPS, round(xlmr["threshold"], 4))
            },
        },
        "live": {k: live[k] for k in ("version", "threshold", "groups")},
        "finalists": {
            "xlmr": {
                "version": xlmr["version"],
                "threshold": xlmr["threshold"],
                "latin_threshold": latin,
                "groups": golive_groups(xlmr["version"], xlmr["threshold"], latin),
                "groups_before": xlmr["groups"],
            }
        },
    }
    # The same code at the old cut-off must give the numbers of the first report.
    assert golive_groups(xlmr["version"], xlmr["threshold"], xlmr["threshold"]) == xlmr["groups"]
    (CHAIN_DIR / "latin_cutoff.json").write_text(json.dumps(out, indent=2) + "\n", "utf-8")
    print(json.dumps(out["finalists"]["xlmr"]["groups"], indent=2), latin, limit)


if __name__ == "__main__":
    main()

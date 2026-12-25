"""Hindi label audit: where the original Hindi rows came from and how often their
labels are wrong.

    uv run python -m indic_hate_ml.audit sample   # writes a worksheet with text (gitignored)
    uv run python -m indic_hate_ml.audit score    # writes ml/reports/data/hindi_audit.json
    uv run python -m indic_hate_ml.audit recheck  # 50 judged v1 rows for the author to recheck
    uv run python -m indic_hate_ml.audit save-recheck <download.csv>  # keeps labels, drops text

Judgements are a first-pass review against the project's label definition (1 = hateful
or offensive towards a person or group, including slurs and profanity aimed at
someone; 0 = everything else, including news, false claims without abuse and
criticism without insults). The committed judgement files hold row positions,
text hashes and labels only, never the text.

The first pass was made by an AI agent, so the author rechecks RECHECK_ROWS of the v1 rows on a
review page (the first-pass label preselected) before quoting the error rate as their own.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd
from indic_text import match_key

from indic_hate_ml.paths import ARTIFACTS_DIR, AUDIT_DIR, RAW_DIR, REPORTS_DIR
from indic_hate_ml.sources import constraint_label, load_constraint, load_macd_hindi

SAMPLES = {"v1": 200, "v2": 100}
SEED = 13
RECHECK_ROWS = 50
LABEL_WORD = {1: "hateful", 0: "normal"}


def text_sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def wilson_interval(errors: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = errors / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4))


def hindi_pool(version: str) -> pd.DataFrame:
    """Rows the audit samples from: the original file (v1) or the rebuilt sources (v2)."""
    if version == "v1":
        df = pd.read_csv(RAW_DIR / "hindi.csv", dtype={"text": "string"})
        return pd.DataFrame({"raw": df["text"].fillna(""), "label": df["label"], "source": "v1"})
    return pd.concat([load_constraint(RAW_DIR), load_macd_hindi(RAW_DIR)], ignore_index=True)


def gold_lookup() -> tuple[dict[str, int], dict[str, int | None]]:
    """Official labels by match key: HateCheckHIn (1 = hateful) and CONSTRAINT-2021
    mapped with ``constraint_label`` (None = fake/defamation only)."""
    suite = pd.read_csv(RAW_DIR / "hatecheckhin" / "monolingual_functionalities.csv")
    hatecheck = {
        match_key(t): int(label == "hateful")
        for t, label in zip(suite["test_case"], suite["label"], strict=True)
    }
    constraint: dict[str, int | None] = {}
    for split in ("train", "dev", "test"):
        path = RAW_DIR / "constraint2021" / f"{split}.json"
        for record in json.loads(path.read_text("utf-8")):
            constraint[match_key(record["input"])] = constraint_label(record["output"])
    return hatecheck, constraint


def provenance(df: pd.DataFrame) -> pd.Series:
    hatecheck, constraint = gold_lookup()

    def origin(key: str) -> str:
        if key in hatecheck:
            return "hatecheckhin"
        return "constraint2021" if key in constraint else "unknown"

    return df["raw"].map(match_key).map(origin)


def v1_provenance_report() -> dict:
    """How the original Hindi file relates to the public datasets it overlaps with."""
    hatecheck, constraint = gold_lookup()
    df = hindi_pool("v1").assign(key=lambda d: d["raw"].map(match_key))
    report: dict = {"rows": len(df)}
    in_suite = df[df["key"].isin(hatecheck)]
    suite_gold = in_suite["key"].map(hatecheck)
    report["hatecheckhin"] = {
        "rows": len(in_suite),
        "label_disagrees_with_suite_gold": int((in_suite["label"] != suite_gold).sum()),
    }
    in_constraint = df[~df["key"].isin(hatecheck) & df["key"].isin(constraint)]
    mapped = in_constraint["key"].map(constraint)
    crosstab = pd.crosstab(mapped.fillna(-1).astype(int), in_constraint["label"])
    report["constraint2021"] = {
        "rows": len(in_constraint),
        "given_label_by_official_label": {
            {-1: "fake_or_defamation_only", 0: "non_hostile", 1: "hate_or_offensive"}[int(o)]: {
                str(given): int(crosstab.loc[o, given]) for given in crosstab.columns
            }
            for o in crosstab.index
        },
    }
    report["unknown_origin_rows"] = len(df) - len(in_suite) - len(in_constraint)
    return report


def sample(version: str) -> Path:
    df = hindi_pool(version)
    picked = df.sample(SAMPLES[version], random_state=SEED)
    sheet = picked.assign(row=picked.index, text_sha1=picked["raw"].map(text_sha1))
    out = ARTIFACTS_DIR / "audit" / f"hindi_{version}_sheet.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet[["row", "text_sha1", "label", "source", "raw"]].to_csv(out, index=False)
    return out


def score_version(version: str) -> dict:
    judged = pd.read_csv(AUDIT_DIR / f"hindi_{version}_judgements.csv")
    pool = hindi_pool(version)
    rows = pool.loc[judged["row"]]
    if (rows["raw"].map(text_sha1).to_numpy() != judged["text_sha1"].to_numpy()).any():
        raise ValueError(f"{version} judgements do not match the raw file; was it changed?")
    origin = provenance(rows) if version == "v1" else rows["source"]
    judged = judged.assign(given=rows["label"].to_numpy(), origin=origin.to_numpy())
    wrong = judged["given"] != judged["my_label"]
    clear = judged["borderline"] == 0
    result = {
        "n": len(judged),
        "label_errors": int(wrong.sum()),
        "error_rate": round(float(wrong.mean()), 4),
        "error_rate_95ci": wilson_interval(int(wrong.sum()), len(judged)),
        "borderline_rows": int((~clear).sum()),
        "error_rate_excluding_borderline": round(float(wrong[clear].mean()), 4),
        "errors_by_given_label": judged[wrong]["given"].value_counts().astype(int).to_dict(),
        "by_origin": {
            origin: {"n": len(part), "label_errors": int((part["given"] != part["my_label"]).sum())}
            for origin, part in judged.groupby("origin")
        },
        "reason_counts": judged["reason"].value_counts().astype(int).to_dict(),
    }
    return result


def recheck_sheet() -> Path:
    """A review CSV (id, text, group, proposed_label) for ml/review/build_page.py: RECHECK_ROWS
    judged v1 rows with the first-pass label preselected. It holds text, so it stays in
    ml/artifacts (ignored by git)."""
    judged = pd.read_csv(AUDIT_DIR / "hindi_v1_judgements.csv")
    picked = judged.sample(RECHECK_ROWS, random_state=SEED)
    pool = hindi_pool("v1")
    sheet = pd.DataFrame(
        {
            "id": picked["row"].astype(str).to_numpy(),
            "text": pool.loc[picked["row"], "raw"].to_numpy(),
            "group": "Hindi, original file",
            "proposed_label": picked["my_label"].map(LABEL_WORD).to_numpy(),
        }
    )
    out = ARTIFACTS_DIR / "audit" / "hindi_v1_recheck_sheet.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out, index=False)
    return out


def save_recheck(download: Path) -> Path:
    """Keep the author's answers without the text: row, text hash and label."""
    answers = pd.read_csv(download, encoding="utf-8-sig")
    rows = answers["id"].astype(int)
    pool = hindi_pool("v1")
    saved = pd.DataFrame(
        {
            "row": rows,
            "text_sha1": pool.loc[rows, "raw"].map(text_sha1).to_numpy(),
            "reviewer_label": answers["reviewer_label"].fillna("").to_numpy(),
        }
    )
    out = AUDIT_DIR / "hindi_v1_recheck.csv"
    saved.to_csv(out, index=False)
    return out


def score_recheck() -> dict:
    """How the author's labels compare with the first pass and with the original labels."""
    answers = pd.read_csv(AUDIT_DIR / "hindi_v1_recheck.csv")
    judged = pd.read_csv(AUDIT_DIR / "hindi_v1_judgements.csv").set_index("row")
    decided = answers[answers["reviewer_label"].isin(LABEL_WORD.values())]
    own = decided["reviewer_label"].map({"hateful": 1, "normal": 0}).to_numpy()
    first_pass = judged.loc[decided["row"], "my_label"].to_numpy()
    given = hindi_pool("v1").loc[decided["row"], "label"].to_numpy()
    wrong = int((given != own).sum())
    return {
        "n": len(decided),
        "unsure_or_blank": len(answers) - len(decided),
        "disagrees_with_first_pass": int((own != first_pass).sum()),
        "original_label_errors": wrong,
        "original_error_rate": round(wrong / len(decided), 4) if len(decided) else None,
        "original_error_rate_95ci": wilson_interval(wrong, len(decided)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["sample", "score", "recheck", "save-recheck"])
    parser.add_argument("download", nargs="?", type=Path, help="for save-recheck")
    args = parser.parse_args()
    command = args.command
    if command == "recheck":
        sheet = recheck_sheet()
        print(f"{sheet}\nthen: python ml/review/build_page.py {sheet} recheck.html --name recheck")
        return
    if command == "save-recheck":
        print(save_recheck(args.download))
        return
    if command == "sample":
        for version in SAMPLES:
            print(sample(version))
        return
    report = {
        "label_definition": "1 = hateful or offensive towards a person or group; 0 = otherwise",
        "v1_provenance": v1_provenance_report(),
        **{f"{version}_audit": score_version(version) for version in SAMPLES},
    }
    if (AUDIT_DIR / "hindi_v1_recheck.csv").exists():
        report["v1_author_recheck"] = score_recheck()
    out = REPORTS_DIR / "data" / "hindi_audit.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

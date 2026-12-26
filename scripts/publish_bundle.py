"""Publish one 8-bit serving bundle, with its model card, to the author's Hugging Face account.

    uv run python scripts/publish_bundle.py <bundle-dir> <repo-name> <model-key> <report>

<model-key> is the finalist's key in <report> (a report in ml/reports/v3/ with a "live" and a
"finalists" part, for example latin_cutoff.json and "xlmr"). --card-only updates the page and leaves
the model files alone. The token is read from ../.secrets.env (HF_TOKEN) inside this script:
it is never printed and never put on a command line. Before uploading, the bundle is checked: only
the three serving files, and no comment text, paths, hostnames, usernames or tokens in the metadata.
Prints the repo id and the commit id to pin in MODELS.
"""

import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SERVING_FILES = {"model.onnx", "tokenizer.json", "model_meta.json"}
META_KEYS = {"version", "threshold", "max_len", "pad_id", "pad_token", "labels"}
SUSPICIOUS = re.compile(r"(/home/|/Users/|[A-Za-z]:\\|hf_[A-Za-z0-9]{10,}|@|dgx)", re.IGNORECASE)

GO_LIVE_LIMIT = 0.01  # golive_check.RULE: the most any language may lose
# Arm v3-syn-nohx, the only arm published with this script. HateXplain is not in its training rows.
TRAINING_DATA = """| Dataset | Used for | Licence |
|---|---|---|
| [Curated hate speech dataset](https://data.mendeley.com/datasets/9sxpkmm8xn/1) (Mody et al., 2023) | English | CC BY 4.0 from its compilers; the terms of the 18 datasets inside it were not checked one by one |
| [L3Cube-MahaHate](https://github.com/l3cube-pune/MarathiNLP), 2-class (Velankar et al., 2022) | Marathi | CC BY-NC-SA 4.0 |
| [Bengali hate speech dataset](https://www.kaggle.com/datasets/naurosromim/bengali-hate-speech-dataset) (Romim et al., 2021) | Bengali | CC BY-NC 4.0 |
| [MACD](https://github.com/ShareChatAI/MACD), Hindi part (Gupta et al., 2022) | Hindi | CC BY-NC-SA 4.0 |
| [CONSTRAINT-2021 hostile posts](https://github.com/mohit19014/Hindi-Hostility-Detection-CONSTRAINT-2021) (Bhardwaj et al., 2020) | Hindi | The authors name no licence; their terms are quoted below. Taken from [LlamaLens-Hindi](https://huggingface.co/datasets/QCRI/LlamaLens-Hindi), whose publisher QCRI labelled its copy CC BY-NC-SA 4.0 |
| [Roman Urdu Toxic corpus](https://huggingface.co/datasets/hafiz-hassaan-saeed/Roman-Urdu-Toxic-Corpus) | Hindi/Urdu in English letters | CC BY 4.0 |
| Copies of the MACD and CONSTRAINT-2021 rows in English letters, made by a rule-based script | Hindi/Urdu in English letters | As the originals |
| 544 synthetic comments written for this project | English, and Hindi/Urdu in English letters | This project's own |"""  # noqa: E501
CONSTRAINT_TERMS = """**Terms of the CONSTRAINT-2021 data.** Its authors give no licence. Their
[repository](https://github.com/mohit19014/Hindi-Hostility-Detection-CONSTRAINT-2021) says: "By
downloading you agree to use the datasets for research purposes only". The terms of the shared task
([CodaLab 26654](https://competitions.codalab.org/competitions/26654)) say: "You agree not to
redistribute the data except for the purpose of non-commercial and academic-research". The authors
do not state terms for models trained on the data. No dataset rows are in this repository."""

ENGLISH_CHECK = """The author, with friends, checked all 14,992 English comments of the main dataset
(training, validation and test). No training label was changed because of that check."""


def check_bundle(bundle: Path) -> dict:
    """The bundle may hold the three serving files only, and its metadata only known keys."""
    names = {p.name for p in bundle.iterdir()}
    if names != SERVING_FILES:
        raise SystemExit(f"bundle must hold exactly {sorted(SERVING_FILES)}, found {sorted(names)}")
    meta = json.loads((bundle / "model_meta.json").read_text("utf-8"))
    if set(meta) != META_KEYS:
        raise SystemExit(f"unexpected model_meta keys: {sorted(set(meta) ^ META_KEYS)}")
    text = json.dumps(meta)
    if SUSPICIOUS.search(text):
        raise SystemExit("model_meta.json contains a path, host, user or token-like string")
    return meta


def model_card(meta: dict, report: dict, key: str, base_model: str) -> str:
    live, new = report["live"], report["finalists"][key]
    # Percentages are divided by 100 first, as the site does: 7.65 (7.648 in full) must show as 7.6.
    rows = "\n".join(
        f"| {name} | {g['rows']:,} | {live['groups'][k]['macro_f1']:.3f} | {g['macro_f1']:.3f} "
        f"| {live['groups'][k]['normal_flagged_pct'] / 100:.1%} "
        f"| {g['normal_flagged_pct'] / 100:.1%} |"
        for k, name in (
            ("v2_test_en", "English"),
            ("v2_test_hi", "Hindi"),
            ("v2_test_mr", "Marathi"),
            ("v2_test_bn", "Bengali"),
            ("romanised", "Hindi/Urdu in English letters"),
            ("short_1_to_5_words", "Comments of 1 to 5 words"),
        )
        if (g := new["groups"][k])
    )
    before = new["groups_before"]
    english = before["v2_test_en"]["macro_f1"] - live["groups"]["v2_test_en"]["macro_f1"]
    found = {
        name: f"{100 * g['v2_test_en']['hate_recall']:.1f}%"
        for name, g in (("live", live["groups"]), ("before", before), ("now", new["groups"]))
    }
    return f"""---
license: cc-by-nc-sa-4.0
language: [en, hi, mr, bn]
pipeline_tag: text-classification
base_model: {base_model}
tags: [hate-speech, offensive-language, indic, romanised-hindi, onnx, 8-bit]
---

# Hate/offensive comment classifier, version {meta["version"]} (8-bit ONNX)

`{base_model}` fine-tuned to flag comments in English, Hindi, Marathi and Bengali, including Hindi
and Urdu typed in English letters, as hateful or offensive (1) or not (0). Exported to ONNX with
8-bit weights for CPU serving.

**Two cut-offs.** {new["latin_threshold"]} for comments mostly in English letters, and
{meta["threshold"]:.4f} (`threshold` in `model_meta.json`) for all others. Both were chosen on
validation data. The files hold only the second one, so apply the first in your own code, as the
project's site does.

Held-out test comments, this model against the previous default (MuRIL v2, still offered in the
site's model chooser), each in its 8-bit form at its own cut-offs:

| Comments | Rows | Macro-F1 before | Macro-F1 now | Normal flagged before | Normal flagged now |
|---|---|---|---|---|---|
{rows}

Hateful English comments found: {found["live"]} by the previous default,
{found["now"]} by this model.

At {meta["threshold"]:.4f} for every comment, this model found {found["before"]} of them and its
English macro-F1 was {-english:.4f} below the previous default. The project's written go-live rule
allows {GO_LIVE_LIMIT}, so it missed the rule. The author still made it the default, for Hindi and
Urdu in English letters, and later lowered the cut-off for English letters. The test comments had
been scored before that change; the cut-off itself was chosen on validation data only.

**Intended use:** it flags comments for a person to review; it does not remove them.
**Labels:** taken from the datasets below (each with its own definition and annotators); the
positive class merges what they call hate, offensive, abusive and profane.
{ENGLISH_CHECK}
**Training data:**

{TRAINING_DATA}

{CONSTRAINT_TERMS}

**Licence of these model files:** CC BY-NC-SA 4.0, chosen by this project because several training
datasets are non-commercial or share-alike. For research and non-commercial use only.
**Known weak spots:** English is the weakest language; sarcasm, reclaimed words and dialects; hard
hand-written probe sets of everyday comments are flagged far more often than the test sets show.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle", type=Path)
    parser.add_argument("repo_name")
    parser.add_argument("model_key")
    parser.add_argument("report", help="file name in ml/reports/v3")
    parser.add_argument("--base-model", default="google/muril-base-cased")
    parser.add_argument("--secrets", type=Path, default=REPO.parent / ".secrets.env")
    parser.add_argument("--card-only", action="store_true", help="update only the page")
    parser.add_argument("--dry-run", action="store_true", help="check and write the card only")
    args = parser.parse_args()
    meta = check_bundle(args.bundle)
    report = json.loads((REPO / "ml" / "reports" / "v3" / args.report).read_text("utf-8"))
    card = model_card(meta, report, args.model_key, args.base_model)
    if meta["version"] != report["finalists"][args.model_key]["version"] and not args.dry_run:
        raise SystemExit("the bundle is not the model the report scored")
    if args.dry_run:
        print(card)
        return
    from huggingface_hub import HfApi

    token = next(
        line.split("=", 1)[1].strip()
        for line in args.secrets.read_text("utf-8").splitlines()
        if line.startswith("HF_TOKEN=")
    )
    api = HfApi(token=token)
    repo = f"{api.whoami()['name']}/{args.repo_name}"
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    commit = api.upload_file(
        path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md", repo_id=repo
    )
    if not args.card_only:
        commit = api.upload_folder(
            repo_id=repo,
            folder_path=str(args.bundle),
            commit_message=f"{meta['version']} 8-bit bundle",
        )
    print(json.dumps({"repo": repo, "revision": commit.oid, "version": meta["version"]}))


if __name__ == "__main__":
    main()

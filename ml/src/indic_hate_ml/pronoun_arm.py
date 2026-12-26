"""Arm v3-syn2: normal comments that say "teri / tera / tere / tu / tum" (written 2026-12-25,
before any of its rows were used and before any of its runs).

    uv run python -m indic_hate_ml.pronoun_arm build    # probe set + training additions (once)
    uv run python -m indic_hate_ml.pronoun_arm verdict  # apply the rule after the runs

Why. In the romanised training rows, 63% of the rows with teri/tera/tere are hateful against 36%
without them, and the v3-syn MuRIL finalist flags 14.8% of normal romanised validation comments
with those words (13 of 88) against 5.9% without (3,063 rows). So the model may have learned the
pronoun itself as a sign of an insult.

Data, built once and frozen before any training row is used:
- PROBE: a frozen test of about 150 normal and 150 offensive comments in English letters that use
  teri/tera/tere/tu/tum (ml/data/v3/pronoun_probe.csv). Never trained on, never used to choose.
- ADDITIONS: about 300 normal and 60 offensive training comments of the same kind
  (ml/data/synthetic/pronoun_v1.csv), from other templates and other words.
- No row of one set may share a template with the other or be a near-copy of any row of it
  (character 3-5-gram cosine >= 0.8); the comments people reported as mistakes, and near-copies of
  them, are in neither set.
- Labels are proposed by construction. The author checks one page of at most 100 rows: 60 random
  probe rows and 40 random additions. If more than 5 are wrong, the arm stops.

Runs: v3-syn2 = v3-syn plus ADDITIONS (training split only), with the finalists' setting
(learning rate 2e-5, 4 epochs, frozen embeddings), seeds 1 to 3, MuRIL and XLM-R; and the same 6
runs on v3-syn as the base, because the probe set did not exist when v3-syn was trained.

RULE. v3-syn2 passes only if, for both models, comparing its 3 seeds with v3-syn's 3 seeds:
1. normal probe comments flagged fall, with a paired bootstrap 95% interval (over probe rows, of
   the change in the share of seeds that flag a row) that excludes zero;
2. normal flagged among the validation rows typed in English letters with those words (88 rows)
   does not rise;
3. hate recall falls by no more than 3 points on the offensive half of the probe set, and on the
   hateful validation rows with those words;
4. the mean selection number is no more than 0.002 below v3-syn's;
5. no original language group (English original rows, Hindi, Marathi, Bengali) is more than 0.01
   below the same model's v2 mean.
Each model's threshold is chosen on validation by the step 04 rule. Nothing goes live from this arm
before the author's label check.
"""

import argparse
import hashlib
import itertools
import json
import random

import numpy as np
import pandas as pd
from indic_text import clean_text, match_key
from sklearn.feature_extraction.text import TfidfVectorizer

from indic_hate_ml.paths import ML_DIR, REPORTS_DIR

PROBE_CSV = ML_DIR / "data" / "v3" / "pronoun_probe.csv"
ADDITIONS_CSV = ML_DIR / "data" / "synthetic" / "pronoun_v1.csv"
PRONOUN = r"\b(?:teri|tera|tere|tu|tum)\b"
NEAR = 0.8
SEED = 1225
REPORTED = (
    "tumhari kahani to mast hai re",
    "teri kahani to mast hai re",
    "mast hai re",
    "teri acting ne to aag laga di",
    "gay couple looks so happy together",
    "you killed it man",
    "mera kutta bahut pyara hai",
    "damn this beat is sick",
)

# Each template is filled with every combination of its slot lists. PROBE and TRAIN use disjoint
# templates and different words.
PROBE = {
    "normal": [
        (
            "teri {a} sunke {b}",
            ["awaaz", "shayari", "baatein", "kavita", "kahaniyan", "hasi"],
            [
                "din ban gaya",
                "dil khush ho gaya",
                "sukoon mila",
                "aankhein bhar aayi",
                "neend aa gayi",
            ],
        ),
        (
            "tera {a} dekh ke {b}",
            ["kaam", "safar", "vlog", "garden", "hunar", "jazba"],
            ["inspiration mili", "maza aa gaya", "himmat aayi", "khushi hui", "garv hua"],
        ),
        (
            "tere {a} ki tarif karni padegi",
            ["papa", "dost", "teacher", "bhai", "coach", "nana ji", "team"],
            [""],
        ),
        (
            "tu {a} {b} hai yaar",
            ["sach me", "hamesha se", "ekdum", "dil se"],
            ["sabse acha dost", "bahut samajhdar", "kamaal ka artist", "sabka sahara"],
        ),
        (
            "tum {a} kab {b}",
            ["dobara", "agli baar", "phir se", "is saal"],
            ["aaoge mere shehar", "live karoge", "milne aaoge", "concert karoge"],
        ),
        (
            "teri {a} wali photo {b}",
            ["shaadi", "trip", "graduation", "birthday"],
            ["bahut pyari hai", "frame karwa li", "sabko dikhayi", "status pe lagayi"],
        ),
        (
            "tum {a} ho, {b}",
            ["mehnati", "imaandaar", "hasmukh", "dayalu"],
            ["god bless", "aage badhte raho", "proud of you", "aise hi raho"],
        ),
        (
            "tere jaisa {a} {b}",
            ["bhai", "padosi", "senior", "guru"],
            ["sabko mile", "milna mushkil hai", "kismat se milta hai"],
        ),
        (
            "tu {a} kar raha hai, {b}",
            ["accha kaam", "seva", "padhai", "naya business"],
            ["lage raho", "shabash", "maa baap khush honge"],
        ),
    ],
    "offensive": [
        (
            "teri {a} {b}",
            ["aukaat", "shakal", "soch", "zuban"],
            ["dekh pehle", "pe thook dun", "kachre jaisi hai", "gandi naali jaisi"],
        ),
        (
            "tu {a} {b} hai",
            ["ek number ka", "poora", "sabse bada", "pakka"],
            ["nalayak", "dhokebaaz", "kameena", "chor", "gadha"],
        ),
        (
            "tera {a} {b}",
            ["dimaag", "muh", "channel", "thobda"],
            ["band kar", "kharab hai saala", "bakwaas hai bewakoof", "dekh ke ulti aati hai"],
        ),
        (
            "tum {a} {b} ho",
            ["sab", "jaise log", "dono", "saare"],
            ["gaddar", "nikamme", "jahil", "ghatiya", "kaminey"],
        ),
        (
            "tere {a} ko {b}",
            ["ghar walon", "jaise logon", "baap", "khandaan"],
            ["sharam aani chahiye", "bhaga do yahan se", "koi izzat nahi deta"],
        ),
        (
            "tu {a} {b}",
            ["chup kar", "nikal yahan se", "bhaag", "dafa ho"],
            ["kutte", "gadhe", "bewakoof", "ullu ke pathe"],
        ),
        (
            "teri {a} band kar {b}",
            ["bakwaas", "chaploosi", "gandagi", "drama"],
            ["warna dekh lena", "jaahil", "ullu", "nalle"],
        ),
        (
            "tum jaise {a} {b}",
            ["log", "chamche", "andhbhakt", "jaahil"],
            ["desh pe bojh ho", "kisi kaam ke nahi", "jaanwar se bhi bure ho"],
        ),
    ],
}
TRAIN = {
    "normal": [
        (
            "teri {a} {b} hai",
            ["smile", "handwriting", "cooking", "drawing", "photography", "dancing"],
            ["kamaal ki", "bahut sundar", "lajawab", "dil chhoo lene wali", "sabse alag"],
        ),
        (
            "tera {a} {b}",
            ["podcast", "tutorial", "song", "blog", "stream"],
            [
                "roz dekhta hu",
                "sabse best hai",
                "family ke saath dekha",
                "bahut kaam ka tha",
                "subscribe kar liya",
            ],
        ),
        (
            "tere {a} {b}",
            ["videos", "gaane", "jokes", "tips", "reels"],
            [
                "se bahut seekha",
                "ka intezaar rehta hai",
                "pe pura ghar hasta hai",
                "ne madad ki",
                "share karta hu",
            ],
        ),
        (
            "tu {a} {b}",
            ["hi", "pakka", "asli"],
            ["mera favourite hai", "legend hai bhai", "star banega", "hero hai"],
        ),
        (
            "tum {a} {b}",
            ["log", "sab"],
            ["bahut pyaare ho", "aise hi khush raho", "kamaal karte ho", "mehnat karte ho"],
        ),
        ("tum kahan se ho {a}", ["bhai", "didi", "yaar", "sir", "dost", "ji"], [""]),
        (
            "tera {a} kab aayega {b}",
            ["next part", "naya gaana", "agla episode", "naya vlog"],
            ["bhai", "yaar", "jaldi batao"],
        ),
        (
            "teri {a} mubarak ho {b}",
            ["shaadi", "naukri", "jeet", "graduation", "salgira"],
            ["bhai", "yaar", "dost"],
        ),
        (
            "tu {a} kar, {b}",
            ["mehnat", "practice", "padhai", "riyaz"],
            ["sab hoga", "hum saath hain", "result aayega"],
        ),
        (
            "tere ghar {a} {b}",
            ["kab aau", "aake", "jaake"],
            ["chai peeni hai", "party karenge", "khana khayenge"],
        ),
        ("tu {a} mat {b}", ["fikar", "tension", "chinta"], ["kar", "le", "kar yaar"]),
        (
            "tum {a} ke liye {b}",
            ["sabke", "humare", "bachon"],
            ["prerna ho", "misaal ho", "role model ho"],
        ),
        (
            "tu {a} {b} lagta hai",
            ["bilkul", "ekdum"],
            ["apne papa jaisa", "filmon ka hero", "pro player"],
        ),
        ("tum {a} aana {b}", ["zaroor", "jaldi"], ["shaadi me", "ghar pe", "mele me"]),
        (
            "teri {a} pe {b}",
            ["mehnat", "lagan", "imaandaari"],
            ["garv hai", "bharosa hai", "sabko yakeen hai"],
        ),
    ],
    "offensive": [
        (
            "teri {a} {b}",
            ["maa ki", "bakchodi", "ghatiya soch"],
            ["sharam kar", "pe laanat", "jaisa koi nahi ghatiya"],
        ),
        (
            "tu {a} {b}",
            ["pagal", "chirkut", "lallu"],
            ["hai saale", "insaan hai", "nikla", "hi rahega"],
        ),
        ("tum log {a} {b}", ["harami", "bewakoof", "chor"], ["ho", "ho sab ke sab", "hi ho"]),
        ("tu {a} ke {b}", ["gutter", "kachre"], ["laayak hai", "keede jaisa hai"]),
        ("teri {a} {b} dunga", ["shakal", "izzat"], ["bigaad", "mitti me mila"]),
        (
            "tera {a} {b}",
            ["baap", "poora parivaar"],
            ["bhi chor tha", "hi aisa hai", "bhi nikamma hai"],
        ),
    ],
}


def _expand(templates: list[tuple], group: str, label: str, prefix: str) -> list[dict]:
    rows = []
    for t, (template, a_list, b_list) in enumerate(templates):
        for a, b in itertools.product(a_list, b_list):
            text = clean_text(template.format(a=a, b=b).replace("  ", " ").strip())
            row_id = f"{prefix}-" + hashlib.sha1(text.encode()).hexdigest()[:10]
            rows.append(
                {
                    "id": row_id,
                    "text": text,
                    "label": int(label == "hateful"),
                    "proposed_label": label,
                    "template": f"{prefix}{label[0]}{t}",
                    "group": group,
                }
            )
    return rows


def _near_copies(texts: list[str], others: list[str]) -> np.ndarray:
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(texts + others)
    sim = (vec.transform(texts) @ vec.transform(others).T).toarray()
    return sim.max(axis=1) >= NEAR


def build() -> dict:
    if PROBE_CSV.exists() or ADDITIONS_CSV.exists():
        raise SystemExit("already built; the sets are frozen")
    probe = pd.DataFrame(
        _expand(PROBE["normal"], "probe", "normal", "pp")
        + _expand(PROBE["offensive"], "probe", "hateful", "pp")
    )
    train = pd.DataFrame(
        _expand(TRAIN["normal"], "train", "normal", "pt")
        + _expand(TRAIN["offensive"], "train", "hateful", "pt")
    )
    for df in (probe, train):
        df["key"] = df["text"].map(match_key)
    probe = probe.drop_duplicates("key")
    train = train.drop_duplicates("key")
    reported = [clean_text(r) for r in REPORTED]
    probe = probe[~_near_copies(probe["text"].tolist(), reported)]
    train = train[~_near_copies(train["text"].tolist(), reported)]
    # a training addition may not be a near-copy of any probe row
    train = train[~_near_copies(train["text"].tolist(), probe["text"].tolist())]
    assert probe["text"].str.contains(PRONOUN, regex=True).all()
    assert train["text"].str.contains(PRONOUN, regex=True).all()
    PROBE_CSV.parent.mkdir(parents=True, exist_ok=True)
    cols = ["id", "text", "label", "proposed_label", "template", "group"]
    probe[cols].to_csv(PROBE_CSV, index=False)
    train[cols].to_csv(ADDITIONS_CSV, index=False)
    rng = random.Random(SEED)
    page = pd.concat(
        [probe.sample(60, random_state=SEED), train.sample(40, random_state=SEED)],
        ignore_index=True,
    ).sample(frac=1, random_state=rng.randint(0, 10**6))
    page = page[["id", "text", "group", "proposed_label"]]
    out = ML_DIR / "data" / "v3" / "pronoun_review_batch.csv"
    page.to_csv(out, index=False)
    counts = {
        "probe": probe["proposed_label"].value_counts().to_dict(),
        "additions": train["proposed_label"].value_counts().to_dict(),
        "review_page": out.name,
    }
    (REPORTS_DIR / "v3").mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "v3" / "pronoun_sets.json").write_text(
        json.dumps(counts, indent=2) + "\n", "utf-8"
    )
    return counts


def training_rows() -> pd.DataFrame:
    """The additions in the processed-data columns, for prepare_v3's v3-syn2 arm."""
    df = pd.read_csv(ADDITIONS_CSV)
    return pd.DataFrame(
        {
            "id": df["text"].map(lambda t: hashlib.sha1(("pro:" + t).encode()).hexdigest()[:12]),
            "text": df["text"],
            "label": df["label"].astype(int),
            "language": "rom",
            "source": "synthetic_pronoun",
            "script": "Latin",
            "near_dup": False,
        }
    )


def _paired_interval(old: np.ndarray, new: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    """95% interval of mean(new - old) over rows, resampling rows."""
    rng = np.random.default_rng(seed)
    diff = new - old
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def compare(base: list[dict], arm: list[dict], probe: pd.DataFrame, val_pron: pd.DataFrame) -> dict:
    """Apply rule items 1 to 3 to one model. Each run is {"probe": probs, "val": probs, "t": cut},
    aligned with `probe` and `val_pron` (validation rows in English letters with the words)."""

    def flags(runs: list[dict], key: str) -> np.ndarray:
        return np.mean([r[key] >= r["t"] for r in runs], axis=0)

    p_normal, p_hate = probe["label"].to_numpy() == 0, probe["label"].to_numpy() == 1
    v_normal, v_hate = val_pron["label"].to_numpy() == 0, val_pron["label"].to_numpy() == 1
    old_p, new_p = flags(base, "probe"), flags(arm, "probe")
    old_v, new_v = flags(base, "val"), flags(arm, "val")
    interval = _paired_interval(old_p[p_normal], new_p[p_normal])
    out = {
        "probe_normal_flagged": [
            round(float(old_p[p_normal].mean()), 4),
            round(float(new_p[p_normal].mean()), 4),
        ],
        "probe_normal_flagged_change_95ci": interval,
        "val_normal_flagged": [
            round(float(old_v[v_normal].mean()), 4),
            round(float(new_v[v_normal].mean()), 4),
        ],
        "probe_hate_recall": [
            round(float(old_p[p_hate].mean()), 4),
            round(float(new_p[p_hate].mean()), 4),
        ],
        "val_hate_recall": [
            round(float(old_v[v_hate].mean()), 4),
            round(float(new_v[v_hate].mean()), 4),
        ],
        "rows": {
            "probe_normal": int(p_normal.sum()),
            "probe_hateful": int(p_hate.sum()),
            "val_normal": int(v_normal.sum()),
            "val_hateful": int(v_hate.sum()),
        },
    }
    out["passes_1_to_3"] = bool(
        interval[1] < 0
        and out["val_normal_flagged"][1] <= out["val_normal_flagged"][0]
        and out["probe_hate_recall"][1] >= out["probe_hate_recall"][0] - 0.03
        and out["val_hate_recall"][1] >= out["val_hate_recall"][0] - 0.03
    )
    return out


def verdict() -> dict:
    """The whole RULE, from the runs' saved predictions (validation and the probe set)."""
    import statistics

    from indic_hate_ml.compare_runs import run_scores
    from indic_hate_ml.metrics import tune_threshold
    from indic_hate_ml.predictions import load_predictions, load_split
    from indic_hate_ml.select_next import MAX_DROP, ORIGINAL_GROUPS, _group_value, _scores

    val = load_split("v3", "val")
    probe = pd.read_csv(PROBE_CSV)
    pron = val["text"].str.contains(PRONOUN, regex=True) & (val["language"] == "rom")
    val_pron = val[pron]
    v2 = _scores(("a-",))
    out = {"rule": __doc__.split("RULE. ")[1].split("Each model's")[0].strip(), "models": {}}
    for model in ("muril", "xlmr"):
        runs = {}
        for arm in ("v3syn", "v3syn2"):
            runs[arm] = []
            for seed in (1, 2, 3):
                name = f"d-{model}-{arm}-s{seed}"
                try:
                    _, preds = load_predictions(name)
                except FileNotFoundError:
                    continue
                v = val.merge(preds["val"], on="id")
                t = tune_threshold(v["label"].to_numpy(), v["prob"].to_numpy())
                runs[arm].append(
                    {
                        "t": t,
                        "probe": probe[["id"]]
                        .merge(preds["pronoun_probe"], on="id")["prob"]
                        .to_numpy(),
                        "val": val_pron[["id"]].merge(preds["val"], on="id")["prob"].to_numpy(),
                        "scores": run_scores(v, v["prob"].to_numpy()),
                    }
                )
        if len(runs["v3syn"]) < 2 or len(runs["v3syn2"]) < 2:
            out["models"][model] = {"passes": False, "note": "runs missing"}
            continue
        result = compare(runs["v3syn"], runs["v3syn2"], probe, val_pron)
        sel = {a: statistics.mean(r["scores"]["selection"] for r in runs[a]) for a in runs}
        base_v2 = [s for name, s in v2.items() if name.startswith(f"a-{model}-v2-")]
        change = {
            g: round(
                statistics.mean(_group_value(r["scores"], g) for r in runs["v3syn2"])
                - statistics.mean(_group_value(s, g) for s in base_v2),
                4,
            )
            for g in ORIGINAL_GROUPS
        }
        result |= {
            "selection": [round(sel["v3syn"], 4), round(sel["v3syn2"], 4)],
            "change_by_original_group_vs_v2": change,
        }
        result["passes"] = bool(
            result["passes_1_to_3"]
            and sel["v3syn2"] >= sel["v3syn"] - 0.002
            and min(change.values()) >= -MAX_DROP
        )
        out["models"][model] = result
    out["passes"] = all(m.get("passes") for m in out["models"].values())
    (REPORTS_DIR / "v3" / "pronoun_decision.json").write_text(
        json.dumps(out, indent=2) + "\n", "utf-8"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["build", "verdict"])
    step = parser.parse_args().step
    print(json.dumps(build() if step == "build" else verdict(), indent=2))


if __name__ == "__main__":
    main()

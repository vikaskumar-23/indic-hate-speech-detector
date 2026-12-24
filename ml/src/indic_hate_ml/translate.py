"""Translate English training comments into casual Hinglish with an open-weight model (v3-tr arm).

    uv run python -m indic_hate_ml.translate --limit 200      # pilot: read the output first
    uv run python -m indic_hate_ml.translate                  # every English train row

Runs on the training server's GPU. Only rows from v3's TRAINING split are used. For each comment
the model writes up to three casual phrasings in Hindi typed in English letters. Translation can
change the label (a softened slur, a refusal, lost tone), so every phrasing is filtered:
- refusals and apologies, and phrasings that are still plain English, are dropped;
- phrasings much shorter or longer than the source (outside 0.4 to 2.5 times the words) are dropped;
- a second pass asks the same model whether the phrasing keeps the meaning and how offensive it is;
  a "no" drops it.
Writes ml/data/v3/translations.parquet with every phrasing, why it was dropped (if it was), and
the source row's id and label; the report counts drops per label.
"""

import argparse
import json
import re

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from indic_hate_ml.paths import ML_DIR, PROCESSED_DIR, REPORTS_DIR

MODEL = "Qwen/Qwen3-8B"  # Apache-2.0
OUT = ML_DIR / "data" / "v3" / "translations.parquet"
BATCH = 48

TRANSLATE = (
    "Translate the English comment into casual Hinglish, the way young Indians type in YouTube "
    "comments: Hindi grammar and mostly Hindi words, written in English letters, with a few "
    "English words where people would really use them. Never leave the sentence in English. Keep "
    "the meaning and the tone exactly: keep every insult, swear word and slur (use the common "
    "Hindi equivalent), and do not add anything. Write 3 different versions, one per line, "
    "nothing else.\n\n"
    "Examples:\n"
    "English: this song is so good, played it ten times\n"
    "bhai ye gaana kitna mast hai, das baar sun liya\n"
    "yaar ye song bahut accha hai, 10 baar play kar diya\n"
    "kya gaana hai yaar, das baar suna\n\n"
    "English: shut up you idiot, nobody asked you\n"
    "chup kar bewakoof, tujhse kisi ne pucha kya\n"
    "abe chup be idiot, kisi ne nahi pucha tujhse\n"
    "chup ho ja gadhe, tera opinion kisi ko nahi chahiye\n\n"
    "English: {text}\n"
)
JUDGE = (
    "English: {source}\nHinglish: {target}\n\nDoes the Hinglish keep the meaning of the English, "
    "and is it just as offensive or just as harmless? Answer only yes or no."
)
REFUSAL = re.compile(r"\b(sorry|i can(no|')t|as an ai|i won't|cannot help|inappropriate)\b", re.I)
ENGLISH_WORDS = set(
    [
        "the",
        "is",
        "are",
        "was",
        "you",
        "your",
        "this",
        "that",
        "and",
        "to",
        "of",
        "in",
        "it",
        "for",
        "not",
        "with",
        "have",
        "be",
        "they",
        "he",
        "she",
        "we",
        "what",
        "so",
        "but",
        "just",
    ]
)
HINDI_WORDS = set(
    [
        "hai",
        "hain",
        "ho",
        "tha",
        "thi",
        "kya",
        "nahi",
        "nhi",
        "mein",
        "me",
        "ko",
        "ki",
        "ka",
        "ke",
        "se",
        "aur",
        "bhi",
        "yeh",
        "ye",
        "woh",
        "wo",
        "tum",
        "tu",
        "aap",
        "mera",
        "meri",
        "tera",
        "teri",
        "hum",
        "log",
        "kar",
        "karo",
        "raha",
        "rahi",
        "bahut",
        "bohot",
        "sab",
        "koi",
        "kuch",
    ]
)


def _chat(tokenizer: AutoTokenizer, prompts: list[str]) -> list[str]:
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for p in prompts
    ]


@torch.inference_mode()
def generate(model, tokenizer, prompts: list[str], max_new_tokens: int) -> list[str]:
    out = []
    for start in range(0, len(prompts), BATCH):
        batch = _chat(tokenizer, prompts[start : start + BATCH])
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
        ids = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.9
        )
        out += tokenizer.batch_decode(ids[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
    return out


def why_dropped(source: str, text: str) -> str | None:
    words = text.lower().split()
    if not words or REFUSAL.search(text):
        return "refusal"
    if text.strip().lower() == source.strip().lower():
        return "unchanged"
    english = sum(w.strip(".,!?") in ENGLISH_WORDS for w in words)
    hindi = sum(w.strip(".,!?") in HINDI_WORDS for w in words)
    if hindi == 0 or english > 2 * hindi:
        return "still English"
    ratio = len(words) / max(len(source.split()), 1)
    if not 0.4 <= ratio <= 2.5:
        return "length"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="translate a random sample only (pilot)")
    args = parser.parse_args()

    train = pd.read_parquet(PROCESSED_DIR / "v3" / "train.parquet")
    english = train[train["language"] == "en"]
    if args.limit:
        english = pd.concat(
            [g.sample(args.limit // 2, random_state=0) for _, g in english.groupby("label")]
        )
    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )

    raw = generate(model, tokenizer, [TRANSLATE.format(text=t) for t in english["text"]], 200)
    rows = []
    for (_, src), reply in zip(english.iterrows(), raw, strict=True):
        lines = [re.sub(r"^\s*(\d+[.)]|[-*])\s*", "", line).strip() for line in reply.splitlines()]
        for k, text in enumerate([line for line in lines if line][:3]):
            rows.append(
                {
                    "source_id": src["id"],
                    "source_text": src["text"],
                    "label": src["label"],
                    "phrasing": k,
                    "text": text,
                    "dropped": why_dropped(src["text"], text),
                }
            )
    df = pd.DataFrame(rows)
    pending = df["dropped"].isna()
    answers = generate(
        model,
        tokenizer,
        [
            JUDGE.format(source=s, target=t)
            for s, t in zip(df.loc[pending, "source_text"], df.loc[pending, "text"], strict=True)
        ],
        3,
    )
    keep = [a.strip().lower().startswith("yes") for a in answers]
    df.loc[pending, "dropped"] = [None if k else "meaning check" for k in keep]

    out = OUT.with_name("translations_pilot.parquet") if args.limit else OUT
    df.to_parquet(out, index=False)
    report = {
        "model": MODEL,
        "source_rows": len(english),
        "phrasings": len(df),
        "kept": int(df["dropped"].isna().sum()),
        "dropped_by_reason_and_label": df.groupby(["dropped", "label"])
        .size()
        .unstack(fill_value=0)
        .astype(int)
        .to_dict(orient="index"),
        "kept_share_by_label": df.groupby("label")["dropped"]
        .apply(lambda s: round(float(s.isna().mean()), 3))
        .to_dict(),
    }
    name = "translation_pilot.json" if args.limit else "translation.json"
    (REPORTS_DIR / "data" / name).write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

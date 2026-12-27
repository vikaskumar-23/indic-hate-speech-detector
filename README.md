# Indic Hate Speech Detector

I wanted to scan a YouTube video's comments for hate in English, Hindi, Marathi and Bengali. I
didn't find a ready tool that did all four, so I built one.

A hate and offensive speech classifier for **English, Hindi, Marathi and Bengali**, including Hindi
typed in English letters. The default model is fine-tuned from XLM-RoBERTa (XLM-R v3); an earlier
one, fine-tuned from Google's MuRIL (MuRIL v2), can be picked on the site. Both are measured
separately for every language, compressed to 8-bit ONNX for CPU serving, and served by a web app
that scores single comments or scans the comments of a YouTube video. It flags comments for a person
to review; it does not remove them.

<!-- links -->
**Live demo:** <https://indic-hate-speech-detector.vercel.app> ·
**Models:** [XLM-R v3](https://huggingface.co/vbpanda/indic-hate-speech-xlmr-v3-onnx) (default),
[MuRIL v2](https://huggingface.co/vbpanda/indic-hate-speech-muril-onnx)

![Check comments: example comments sorted with the likeliest problems first](docs/images/check-comments.png)

## What it does

- **Text check:** paste a comment and get an answer ("Flagged for review" or "Looks fine"), a hate
  score with the decision threshold marked, and the script it is written in (Latin, Devanagari or
  Bengali). Text with no letters (only emoji, numbers, punctuation or links) is not scored and is
  shown as "Nothing to check".
- **YouTube scan:** paste a video link; up to 500 top comments are fetched with the YouTube Data API
  and scored, then listed with the likeliest problems first; you can filter the list by answer.
  Nothing is stored in a database; the site's "Terms and privacy" page says what is kept and for how
  long, and links YouTube's terms and Google's privacy policy.
- **Model chooser:** score with XLM-R v3 or MuRIL v2. The server holds one at a time, so switching
  loads the other first.
- **How good is it?** The models side by side, the baseline comparison, the Hindi before/after result,
  the confusion matrix and the compression trade-off, all read from committed reports.

![How good is it: how often it is right, by language](docs/images/how-good-is-it.png)

## Results

### The default model against the one before it

<!-- results:golive -->
| Test comments | Rows | Macro-F1 | Hateful comments found | Normal comments flagged |
|---|---|---|---|---|
| English | 1,514 | 0.817 → 0.828 | 78.0% → 80.1% | 14.6% → 14.4% |
| Hindi | 3,851 | 0.880 → 0.876 | 87.2% → 85.2% | 11.0% → 10.1% |
| Marathi | 2,960 | 0.909 → 0.904 | 89.7% → 90.1% | 8.0% → 9.2% |
| Bengali | 2,956 | 0.899 → 0.908 | 87.6% → 88.3% | 7.4% → 6.4% |
| Hindi/Urdu in English letters | 4,697 | 0.733 → 0.903 | 78.8% → 88.5% | 28.8% → 7.6% |
| Comments of 1 to 5 words | 2,745 | 0.850 → 0.900 | 84.2% → 88.7% | 14.2% → 8.8% |

MuRIL v2 (the previous default) → XLM-R v3 (the default now), both in the 8-bit form the site runs, at cut-offs chosen on validation. XLM-R v3 flags comments in English letters from 0.25 and all others from 0.60 (`ml/reports/v3/latin_cutoff.json`).
<!-- /results:golive -->

XLM-R v3 missed the project's own go-live rule by 0.0005: written before the results, the rule lets
no language lose more than 0.01 macro-F1, and English lost 0.0105. The author made it the default as
a trade-off, because it flags far fewer normal comments in Hindi typed in English letters
([decision 18](docs/decisions.md)). At first it found less English hate (71.5%, down from 78.0%). A
lower cut-off for comments in English letters, chosen on validation, brought that to 80.1%, and
normal English comments flagged rose from 9.8% to 14.4% ([decision 20](docs/decisions.md)).

### MuRIL v2 against the baselines

These v2 models were trained before Hindi in English letters was added. The table scores them in
PyTorch, so MuRIL v2 differs a little from its 8-bit numbers above.

<!-- results:comparison -->
| Model | Overall | English | Hindi | Marathi | Bengali | Hate P | Hate R |
|---|---|---|---|---|---|---|---|
| XLM-R v2, fine-tuned | 0.889 | 0.825 | 0.877 | 0.911 | 0.908 | 0.890 | 0.866 |
| **MuRIL v2, fine-tuned (on the site)** | **0.884** | **0.804** | **0.880** | **0.909** | **0.899** | **0.891** | **0.853** |
| TF-IDF + logistic regression | 0.865 | 0.761 | 0.860 | 0.888 | 0.894 | 0.882 | 0.817 |
| CNERG abusive-speech MuRIL, published (zero-shot) | 0.826 | 0.690 | 0.809 | 0.824 | 0.918 | 0.818 | 0.800 |

Test macro-F1 on 11,281 held-out comments (English 1,514, Hindi 3,851, Marathi 2,960, Bengali 2,956). Hate P/R: hate-class precision and recall. Thresholds tuned on validation.
<!-- /results:comparison -->

### Fixing Hindi

The earlier version of this work scored 0.58 F1 on Hindi. Tracing the Hindi file back to its sources
showed why: it mixed HateCheckHIn test templates (27.7% carrying the opposite of the suite's own
gold label), CONSTRAINT-2021 posts whose labels were unrelated to the official annotations, and a
third of rows of unknown origin. The Hindi data was rebuilt from the original releases with their
official labels ([SOURCES.md](ml/data/raw/SOURCES.md), [decision 1](docs/decisions.md)).

<!-- results:hindi -->
| Model | Original Hindi data | Rebuilt Hindi data | Original data, own old test split |
|---|---|---|---|
| MuRIL | 0.483 | **0.880** | 0.601 |
| TF-IDF + LR | 0.553 | **0.860** | 0.630 |

Hindi test macro-F1 on the same 3,851 rebuilt Hindi test comments (official labels) for the first two columns. The last column is what the old setup would have reported on its own, mislabelled test split.
Label review: an AI first pass judged 80 of 200 sampled original Hindi rows wrong (40%). The author then checked 50 of those rows, with the first pass's label preselected, and agreed with all 50; 19 of them had a wrong label in the original file (38%, 95% interval 26% to 52%). The same first pass found 10 of 100 rebuilt rows wrong (10%).
<!-- /results:hindi -->

### Compression for CPU serving (MuRIL v2)

<!-- results:compression -->
| Variant | Size (MB) | p50 / p95 ms, 1 comment | p50 / p95 ms, 64 comments | Comments/s | Test macro-F1 |
|---|---|---|---|---|---|
| PyTorch fp32 | 950 | 33.2 / 77.8 | 9722 / 11506 | 7 | 0.884 |
| ONNX Runtime fp32 | 952 | 41.0 / 135.6 | 9719 / 15977 | 6 | 0.884 |
| ONNX Runtime INT8 (on the site) | 250 | 38.8 / 139.2 | 10689 / 16288 | 6 | 0.886 |

INT8 vs PyTorch: 3.8x smaller, batch-1 p95 latency 1.8x slower, macro-F1 change +0.002 (bn -0.000, en +0.013, hi +0.000, mr +0.000); same decision on 98.21% of 11,281 test comments. CPU: 12th Gen Intel(R) Core(TM) i7-12700H, 2 threads, timed with other processes using 11% of the CPU.

What the columns measure: *1 comment* is one comment at a time. *64 comments* are random batches, each padded to its longest comment (several times the typical length), so they show a worst case, not the app. The app sorts comments by length before batching.
A real 500-comment scan with the API's own classifier on 1 thread took 43 CPU-seconds (11.6 comments/s) and peaked at 912 MB of memory (`ml/reports/scan_cost.json`).
<!-- /results:compression -->

### Data

<!-- results:data -->
| Language | Not hate | Hate | Total |
|---|---|---|---|
| English | 7,494 | 7,498 | 14,992 |
| Hindi | 19,951 | 19,316 | 39,267 |
| Marathi | 14,778 | 14,676 | 29,454 |
| Bengali | 19,784 | 9,907 | 29,691 |

The author, with friends, checked all 14,992 English comments. No training label was changed because of that check.

After cleaning and deduplication (580 exact and 699 normalised duplicates removed, 88 groups with conflicting labels dropped). Split 90,624 / 11,499 / 11,281. A plain random split would have leaked 203 test rows into training.
<!-- /results:data -->

Every number above comes from a script in `ml/` whose output is committed under `ml/reports/`, and
`scripts/render_results.py` writes these tables from those files (CI checks they match).

## Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline (laptop GPU for v2, GPU server for v3)"]
    D[("Raw data")] --> P["prepare_data<br/>clean, dedupe, split"]
    P --> T["train MuRIL / XLM-R<br/>+ TF-IDF, CNERG"]
    T --> E["evaluate<br/>threshold on val"]
    E --> X["export ONNX INT8<br/>parity check"]
    E --> R[("ml/reports/*.json")]
    X --> R
  end
  X --> H[("Hugging Face Hub<br/>model bundle")]
  subgraph Host["Vercel function (CPU), or the Docker image locally"]
    UI["React app"] --> API["FastAPI"]
    API --> M["ONNX Runtime"]
    API --> YT["YouTube Data API"]
  end
  H --> M
  R --> API
```

More detail, including the request flow of a YouTube scan, is in
[docs/architecture.md](docs/architecture.md).

## Key decisions

Full context and evidence for each is in [docs/decisions.md](docs/decisions.md).

- **One cleaning function that never strips punctuation.** `[^\w\s]` deletes Devanagari and Bengali
  vowel signs; `indic_text.clean_text` is shared by training and serving and tested on all four
  languages.
- **Splits from a hash of the normalised text**, so copies of a comment can never sit in both train
  and test, and the Hindi before/after comparison uses identical test rows.
- **Cut-offs chosen on validation only.** Serving cannot know the language, so there is no cut-off
  per language. It does know the script: XLM-R v3 has a lower cut-off for comments in English
  letters, where it missed the most hate.
- **Script tags instead of language detection:** Hindi and Marathi share Devanagari.
- **No hand-written word list** overriding the model.
- **INT8 ONNX for serving**, with its own validation-tuned threshold and a parity report.
- **Hosted on Vercel as one Python function** after free Hugging Face Docker Spaces became paid.
  The function downloads the chosen model (250 or 291 MB) from the Hub at a pinned commit when it
  starts, and scans are capped by comments per day to fit the free plan's CPU time.

## Limitations

- Built to help human moderators prioritise, not to ban or hide content automatically.
- The label merges what different datasets call hate, offensive, abusive and profane.
- Accuracy differs by language (see the table above).
- XLM-R v3 misses about a fifth of hateful English comments (19.9% on the test set).
- XLM-R v3 learned Hindi and Urdu typed in English letters; MuRIL v2 did not, so its scores on them
  are close to arbitrary. No Marathi in English letters was found to train on or test with.
  Sarcasm, reclaimed slurs, dialects and everyday comments that only sound harsh are weak spots.
- Labels inherit the source datasets' annotator choices. Several datasets are for non-commercial or
  research use only, so the models are for research and non-commercial use.

The [model card](docs/model-card.md) has the full list and the error analysis.

## Run it locally

```bash
uv sync --all-packages                      # Python 3.12 environment (no PyTorch)
uv run uvicorn app.main:create_app --factory --port 8102
cd web && npm ci && npm run dev             # http://localhost:5182
```

The API needs a serving bundle in `ml/artifacts/serving/` (build it with the pipeline below or
download `model.onnx`, `tokenizer.json` and `model_meta.json` from the Hub model repo) and, for the
YouTube scan, `YOUTUBE_API_KEY` in `.env`.

To reproduce the results (GPU needed for training), see
[docs/development.md](docs/development.md): one command per step, from data download to ONNX export.

## Repository layout

```
packages/indic-text/   shared text cleaning and script detection (no dependencies)
ml/                    data pipeline, audit, training, evaluation, export, metric gate
  data/raw/SOURCES.md  origin, licence and label mapping of every dataset
  reports/             committed JSON reports and figures (the source of every number)
api/                   FastAPI service (ONNX Runtime, YouTube client)
web/                   React + Vite + TypeScript + Tailwind app
deploy/vercel/         hosted demo: the same app as one Vercel Python function
deploy/, Dockerfile    Docker image for local runs
dgx/                   SLURM scripts and the list of every training run for the GPU server
scripts/               v1/v2 pipeline, model upload, results tables, scan cost measurements
docs/                  architecture, decisions, development, API, model card
```

## Licence

Code: MIT ([LICENSE](LICENSE)). Model weights: CC BY-NC-SA 4.0, chosen by this project because
several training datasets are non-commercial or share-alike, and for research and non-commercial use
only. The CONSTRAINT-2021 authors name no licence: they allow research use only and do not state
terms for trained models. Every source is listed in [SOURCES.md](ml/data/raw/SOURCES.md), and each
model's Hub page quotes those terms.

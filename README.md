# Indic Hate Speech Detector

I wanted to scan a YouTube video's comments for hate in English, Hindi, Marathi and Bengali. I
didn't find a ready tool that did all four, so I built one.

A hate and offensive speech classifier for **English, Hindi, Marathi and Bengali**, fine-tuned from
Google's MuRIL. It is compared against three baselines, measured separately for every language,
compressed to INT8 ONNX for CPU serving, and deployed as a web app that scores single comments or
scans the comments of a YouTube video.

<!-- links -->
**Live demo:** <https://indic-hate-speech-detector.vercel.app> ·
**Model:** [vbpanda/indic-hate-speech-muril-onnx](https://huggingface.co/vbpanda/indic-hate-speech-muril-onnx)

![Analyze page with a scanned YouTube video](docs/images/analyze-youtube.png)

## What it does

- **Text check:** paste a comment and get a label ("Hateful or offensive" or "Not flagged"), a hate
  score with the decision threshold marked, and the script it is written in (Latin, Devanagari or
  Bengali). Text with no letters (only emoji, numbers, punctuation or links) is not scored and is
  shown as "Nothing to check".
- **YouTube scan:** paste a video link; up to 500 top comments are fetched with the YouTube Data API
  and scored, with a summary (share flagged, comments by script) and a table you can filter by label
  and script and sort by score.
- **Model card:** overall and per-language scores, the baseline comparison, the Hindi before/after
  result, the confusion matrix and the compression trade-off, all read from committed reports.

## Results

<!-- results:comparison -->
| Model | Overall | English | Hindi | Marathi | Bengali | Hate P | Hate R |
|---|---|---|---|---|---|---|---|
| XLM-R base, fine-tuned | 0.889 | 0.825 | 0.877 | 0.911 | 0.908 | 0.890 | 0.866 |
| **MuRIL, fine-tuned (deployed)** | **0.884** | **0.804** | **0.880** | **0.909** | **0.899** | **0.891** | **0.853** |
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

### Compression for CPU serving

<!-- results:compression -->
| Variant | Size (MB) | p50 / p95 ms, 1 comment | p50 / p95 ms, 64 comments | Comments/s | Test macro-F1 |
|---|---|---|---|---|---|
| PyTorch fp32 | 950 | 33.2 / 77.8 | 9722 / 11506 | 7 | 0.884 |
| ONNX Runtime fp32 | 952 | 41.0 / 135.6 | 9719 / 15977 | 6 | 0.884 |
| ONNX Runtime INT8 (deployed) | 250 | 38.8 / 139.2 | 10689 / 16288 | 6 | 0.886 |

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

After cleaning and deduplication (580 exact and 699 normalised duplicates removed, 88 groups with conflicting labels dropped). Split 90,624 / 11,499 / 11,281. A plain random split would have leaked 203 test rows into training.
<!-- /results:data -->

Every number above comes from a script in `ml/` whose output is committed under `ml/reports/`, and
`scripts/render_results.py` writes these tables from those files (CI checks they match).

## Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline (laptop GPU)"]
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
- **Threshold tuned on validation only**: best macro-F1, near-ties going to the stricter cut-off so
  fewer normal comments are flagged, one value for all languages
  because serving cannot know the language.
- **Script tags instead of language detection:** Hindi and Marathi share Devanagari.
- **No hand-written word list** overriding the model.
- **INT8 ONNX for serving**, with its own validation-tuned threshold and a parity report.
- **Hosted on Vercel as one Python function** after free Hugging Face Docker Spaces became paid;
  the bundle (Linux dependencies plus the 250 MB model) measures about 435 MB, under the 500 MB
  limit, and scans are capped by comments per day to fit the free plan's CPU time.

## Limitations

- Built to help human moderators prioritise, not to ban or hide content automatically.
- The label merges what different datasets call hate, offensive, abusive and profane.
- Accuracy differs by language (see the table above).
- Hindi and Marathi typed in English letters are not learned yet: the training data has almost
  none (the word "hai" appears in none of its 12,346 Latin-script rows), so those scores are close
  to arbitrary. Data version v3 learns them (normal romanised comments flagged 28.8% to 6.7% on
  4,697 held-out rows) but costs English accuracy, so it is not live yet (decision 15 in
  `docs/decisions.md`). Sarcasm, reclaimed slurs and dialects are also weak spots.
- Labels inherit the source datasets' annotator choices; several datasets are licensed for
  non-commercial use only, so the model is too.

The [model card](docs/model-card.md) has the full list and the error analysis.

## Run it locally

```bash
uv sync --all-packages                      # Python 3.12 environment (no PyTorch)
uv run uvicorn app.main:create_app --factory --port 8102
cd web && npm ci && npm run dev             # http://localhost:5182
```

The API needs a serving bundle in `ml/artifacts/serving/` (build it with the pipeline below or
download `model.onnx`, `tokenizer.json` and `model_meta.json` from the Hub model repo) and, for the
YouTube tab, `YOUTUBE_API_KEY` in `.env`.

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
deploy/, Dockerfile    Docker image for local runs (and the original Hugging Face Space setup)
scripts/               deployment, results rendering, scan benchmark
docs/                  architecture, decisions, development, API, model card
```

## Licence

Code: MIT ([LICENSE](LICENSE)). Model weights: CC BY-NC-SA 4.0, because of the training data
licences listed in [SOURCES.md](ml/data/raw/SOURCES.md).

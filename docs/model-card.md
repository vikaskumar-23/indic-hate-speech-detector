# Model card: MuRIL hate/offensive speech classifier

The tables on this page are rendered from `ml/reports/` by `scripts/render_results.py`; CI fails if
they drift from the reports. The app's Model card page shows the same reports.

## Model

- **Base model:** `google/muril-base-cased` (BERT-base architecture, 237M parameters, pre-trained by
  Google on 17 languages, 16 Indian ones and English, and their transliterated text).
- **Task:** binary classification. 1 = hateful or offensive, 0 = neither (see "Labels").
- **Fine-tuning:** 3 epochs, learning rate 3e-5, effective batch 32, fp16, max length 128, token
  embedding matrix frozen (decision 8 in `docs/decisions.md`), best checkpoint by validation
  macro-F1, all runs logged to MLflow.
- **Decision threshold:** one global threshold per model, chosen on the validation split: the best
  macro-F1, and among cut-offs within 0.002 of it, the highest (fewest normal comments flagged). The
  deployed 8-bit model has its own threshold, 0.575, chosen the same way (`ml/reports/parity.json`).
  On test it flags 9.6% of normal comments (English 14.6%) and finds 86.6% of hateful or offensive
  ones (English 78.0%).
- **Serving:** ONNX export with 8-bit weight-only quantization (activations stay fp32), run with ONNX Runtime on CPU. Dynamic INT8 was tried first and rejected: it changed decisions and made scores depend on the batch (`ml/reports/quantization_experiment.json`).
- **Licence of the weights:** CC BY-NC-SA 4.0 (several training sets are non-commercial and
  share-alike). Code: MIT.

## Intended use

- Helping human moderators decide which comments to review first, for example by sorting a video's
  comments by hate score.
- Not for automatic removal, bans or any decision about a person without human review. False
  positives silence people; false negatives let abuse through. Both happen; the rates are below.

## Data

Sources, licences and label mappings are documented in `ml/data/raw/SOURCES.md`.

<!-- results:data -->
| Language | Not hate | Hate | Total |
|---|---|---|---|
| English | 7,494 | 7,498 | 14,992 |
| Hindi | 19,951 | 19,316 | 39,267 |
| Marathi | 14,778 | 14,676 | 29,454 |
| Bengali | 19,784 | 9,907 | 29,691 |

After cleaning and deduplication (580 exact and 699 normalised duplicates removed, 88 groups with conflicting labels dropped). Split 90,624 / 11,499 / 11,281. A plain random split would have leaked 203 test rows into training.
<!-- /results:data -->

The test split (10%) was never used for training, checkpoint selection or threshold tuning. Splits
are assigned by a hash of each text's normalised form, so copies of a text that differ only in case,
punctuation, digits, emoji or links always share a split.

## Labels

The positive class is the union of the source datasets' definitions: hateful (English, Bengali),
hate + offensive + profane (Marathi), hate or offensive from a hostility taxonomy (Hindi,
CONSTRAINT-2021) and abusive (Hindi, MACD). In practice the model flags insults, slurs and
profanity aimed at people as well as attacks on groups. It is not a strict "hate speech against
protected groups" classifier.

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

The published CNERG model predicts "abusive" rather than this project's label, and it may have
been trained on some of the same public datasets. It is a reference point, not a like-for-like
competitor.

### Two English numbers for the same model

The table above reports MuRIL v2 in PyTorch at its own validation threshold (0.593): English test
macro-F1 0.804. The site serves the 8-bit ONNX version of that model, whose threshold was chosen
again on validation by the same rule (0.575): on the same 1,514 English test comments it scores
0.817 (`ml/reports/parity.json`). Both are correct; they are two models with two cut-offs. The
8-bit model's lower cut-off flags a little more, which happens to suit English (recall 0.780).
Comparisons with the live site, such as the go-live check in `ml/reports/v3/golive_check_full.json`,
always use the 8-bit numbers.

### Hindi before and after the data fix

<!-- results:hindi -->
| Model | Original Hindi data | Rebuilt Hindi data | Original data, own old test split |
|---|---|---|---|
| MuRIL | 0.483 | **0.880** | 0.601 |
| TF-IDF + LR | 0.553 | **0.860** | 0.630 |

Hindi test macro-F1 on the same 3,851 rebuilt Hindi test comments (official labels) for the first two columns. The last column is what the old setup would have reported on its own, mislabelled test split.
Label review: an AI first pass judged 80 of 200 sampled original Hindi rows wrong (40%). The author then checked 50 of those rows, with the first pass's label preselected, and agreed with all 50; 19 of them had a wrong label in the original file (38%, 95% interval 26% to 52%). The same first pass found 10 of 100 rebuilt rows wrong (10%).
<!-- /results:hindi -->

### Compression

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

### Error analysis

`ml/reports/error_analysis.json` (from `python -m indic_hate_ml.error_analysis`) breaks the deployed
model's false-positive and false-negative rates down by language, script, source and comment
length, with a few short excerpts per language.

## Limitations

- **Accuracy differs by language.** The per-language rows above are part of every report and of the
  app's Model card page.
- **Script is shown, not language.** Hindi and Marathi share Devanagari, and the app reports the
  script it sees.
- **Hindi and Marathi typed in English letters are not learned.** Of 12,346 Latin-script rows in
  the v2 training split, 48 are labelled Hindi and 260 Marathi, and the word "hai" appears in none
  of them. Scores on romanised Hindi are close to arbitrary (for example "mast hai re", a compliment,
  scores 0.99), so ignore them. The test set has 9 Hindi and 32 Marathi rows in Latin letters, too few
  to measure. Data version v3 learns them (normal romanised comments flagged 28.8% to 6.7% on 4,697
  held-out rows) but loses English accuracy, so the served model is still v2 (decision 15).
- **Sarcasm, reclaimed slurs and dialect** are likely weak spots; the training labels rarely capture
  them.
- **Annotator bias.** Labels come from public datasets with their own guidelines and annotators.
  The rebuilt Hindi data still had about 10% disputable labels in an AI first-pass review of 100
  rows (not rechecked by the author), all on the over-flagging side.
- **Domain shift.** Training comments come from Twitter, Facebook, YouTube, ShareChat and Wikipedia
  talk pages. Comments on other platforms or about new events may look different.

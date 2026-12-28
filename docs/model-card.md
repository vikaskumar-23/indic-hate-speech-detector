# Model card: XLM-R v3 (default) and MuRIL v2

The tables on this page are rendered from `ml/reports/` by `scripts/render_results.py`; run it with
`--check` to see if they are out of date. The site's "How good is it?" page shows the same reports.

## XLM-R v3, the site's default since 26 December 2026

- **Version:** `e-xlmr-v3synnohx-s2-int8-d2d1ee87`, on the Hub as
  [vbpanda/indic-hate-speech-xlmr-v3-onnx](https://huggingface.co/vbpanda/indic-hate-speech-xlmr-v3-onnx).
- **Base model:** `FacebookAI/xlm-roberta-base`.
- **Training data:** the v2 data below plus the Roman Urdu Toxic corpus, copies of Hindi rows in
  English letters and 544 synthetic comments, without HateXplain (`docs/data-v3.md`).
- **Fine-tuning:** 4 epochs, learning rate 2e-5, token embeddings frozen, seed 2 of 3 (decision 14).
- **Decision threshold:** 0.25 for comments mostly in English letters (English, and Hindi or Urdu
  typed in them) and 0.604 for all others, both chosen on validation (decision 20). The bundle on the
  Hub holds 0.604; the app adds the other one.
- **Serving:** 8-bit ONNX, 291 MB; the same decision as PyTorch on 99.54% of validation comments.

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
a trade-off: it flags far fewer normal comments in Hindi typed in English letters, and slightly more
in Marathi (decision 18 in `docs/decisions.md`). That comparison used 0.604 for every comment, where
it found 71.5% of English hate and flagged 9.8% of normal English comments. With 0.25 for comments in
English letters it finds 80.1% and flags 14.4%; for Hindi and Urdu in English letters the change is
from 84.4% to 88.5% found and from 4.9% to 7.6% flagged. These test rows had been read twice before,
so read them as a check of the choice, not as a fresh test (decision 20).

## MuRIL v2, the previous default

It stays in the site's model chooser. The rest of this page is its full report, except where XLM-R
v3 is named.

- **Base model:** `google/muril-base-cased` (BERT-base architecture, 237M parameters, pre-trained by
  Google on 17 languages, 16 Indian ones and English, and their transliterated text).
- **Task:** binary classification. 1 = hateful or offensive, 0 = neither (see "Labels").
- **Fine-tuning:** 3 epochs, learning rate 3e-5, effective batch 32, fp16, max length 128, token
  embedding matrix frozen (decision 8 in `docs/decisions.md`), best checkpoint by validation
  macro-F1, all runs logged to MLflow.
- **Decision threshold:** one global threshold per model, chosen on the validation split: the best
  macro-F1, and among cut-offs within 0.002 of it, the highest (fewest normal comments flagged). The
  served 8-bit model has its own threshold, 0.575, chosen the same way (`ml/reports/parity.json`).
  On test it flags 9.6% of normal comments (English 14.6%) and finds 86.6% of hateful or offensive
  ones (English 78.0%).
- **Serving:** ONNX export with 8-bit weight-only quantization (activations stay fp32), run with ONNX Runtime on CPU. Dynamic INT8 was tried first and rejected: it changed decisions and made scores depend on the batch (`ml/reports/quantization_experiment.json`).

## Licence

Weights of both models: CC BY-NC-SA 4.0, chosen by this project because several training sets are
non-commercial or share-alike. They are for research and non-commercial use only. Code: MIT.

The CONSTRAINT-2021 authors give no licence for their Hindi data. Their repository says: "By
downloading you agree to use the datasets for research purposes only". The shared task's terms
(CodaLab 26654) say: "You agree not to redistribute the data except for the purpose of
non-commercial and academic-research". The authors do not state terms for models trained on the
data. The English data is CC BY 4.0 from its compilers; the terms of the 18 datasets inside it were
not checked one by one.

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

The author, with friends, checked all 14,992 English comments. No training label was changed because of that check.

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

## MuRIL v2 results

<!-- results:comparison -->
| Model | Overall | English | Hindi | Marathi | Bengali | Hate P | Hate R |
|---|---|---|---|---|---|---|---|
| XLM-R v2, fine-tuned | 0.889 | 0.825 | 0.877 | 0.911 | 0.908 | 0.890 | 0.866 |
| **MuRIL v2, fine-tuned (on the site)** | **0.884** | **0.804** | **0.880** | **0.909** | **0.899** | **0.891** | **0.853** |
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
Comparisons between the site's models, such as the go-live checks in `ml/reports/v3/`, always use the
8-bit numbers.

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
| ONNX Runtime INT8 (on the site) | 250 | 38.8 / 139.2 | 10689 / 16288 | 6 | 0.886 |

INT8 vs PyTorch: 3.8x smaller, batch-1 p95 latency 1.8x slower, macro-F1 change +0.002 (bn -0.000, en +0.013, hi +0.000, mr +0.000); same decision on 98.21% of 11,281 test comments. CPU: 12th Gen Intel(R) Core(TM) i7-12700H, 2 threads, timed with other processes using 11% of the CPU.

What the columns measure: *1 comment* is one comment at a time. *64 comments* are random batches, each padded to its longest comment (several times the typical length), so they show a worst case, not the app. The app sorts comments by length before batching.
A real 500-comment scan with the API's own classifier on 1 thread took 43 CPU-seconds (11.6 comments/s) and peaked at 912 MB of memory (`ml/reports/scan_cost.json`).
<!-- /results:compression -->

### Error analysis

`ml/reports/error_analysis.json` (from `python -m indic_hate_ml.error_analysis`) breaks MuRIL
v2's false-positive and false-negative rates down by language, script, source and comment
length, with a few short excerpts per language.

## Limitations

- **Accuracy differs by language.** The per-language rows above are part of every report and of the
  site's "How good is it?" page.
- **Script is shown, not language.** Hindi and Marathi share Devanagari, and the app reports the
  script it sees.
- **English is the weakest language of XLM-R v3.** It misses 19.9% of hateful English comments on the
  test set; MuRIL v2 misses 22.0%.
- **MuRIL v2 did not learn Hindi or Marathi typed in English letters.** Of 12,346 Latin-script rows
  in the v2 training split, 48 are labelled Hindi and 260 Marathi, and the word "hai" appears in none
  of them. Its scores on romanised Hindi are close to arbitrary (for example "mast hai re", a
  compliment, scores 0.99), so ignore them. XLM-R v3 learned Hindi and Urdu in English letters.
  No romanised Marathi data with a clear licence was found, so that case is not measured.
- **Hard everyday comments.** On hand-written probe sentences both models flag far more normal
  comments than on the test set (`docs/data-v3.md`, "Go-live check").
- **Sarcasm, reclaimed slurs and dialect** are likely weak spots; the training labels rarely capture
  them.
- **Annotator bias.** Labels come from public datasets with their own guidelines and annotators.
  The rebuilt Hindi data still had about 10% disputable labels in an AI first-pass review of 100
  rows (not rechecked by the author), all on the over-flagging side.
- **Domain shift.** Training comments come from Twitter, Facebook, YouTube, ShareChat and Wikipedia
  talk pages. Comments on other platforms or about new events may look different.

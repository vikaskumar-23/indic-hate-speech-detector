# Model card: MuRIL hate/offensive speech classifier

The tables on this page are rendered from `ml/reports/` by `scripts/render_results.py`; CI fails if
they drift from the reports. The app's Model card page shows the same reports.

## Model

- **Base model:** `google/muril-base-cased` (BERT-base architecture, 237M parameters, pre-trained by
  Google on 17 Indian languages including transliterated text).
- **Task:** binary classification. 1 = hateful or offensive, 0 = neither (see "Labels").
- **Fine-tuning:** 3 epochs, learning rate 3e-5, effective batch 32, fp16, max length 128, token
  embedding matrix frozen (decision 8 in `docs/decisions.md`), best checkpoint by validation
  macro-F1, all runs logged to MLflow.
- **Decision threshold:** one global threshold maximising hate-class F1 on the validation split.
  The deployed INT8 model has its own threshold, tuned the same way on validation
  (`ml/reports/parity.json`).
- **Serving:** ONNX export with INT8 dynamic quantization, run with ONNX Runtime on CPU.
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
<!-- /results:comparison -->

The published CNERG model predicts "abusive" rather than this project's label, and it may have
been trained on some of the same public datasets. It is a reference point, not a like-for-like
competitor.

### Hindi before and after the data fix

<!-- results:hindi -->
<!-- /results:hindi -->

### Compression

<!-- results:compression -->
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
- **Romanised and code-mixed text is barely measured.** The test set contains only 32 Marathi
  comments written in Latin letters and no Latin-letter Hindi, so performance on romanised
  Hindi/Marathi is unknown and probably weaker.
- **Sarcasm, reclaimed slurs and dialect** are likely weak spots; the training labels rarely capture
  them.
- **Annotator bias.** Labels come from public datasets with their own guidelines and annotators.
  The rebuilt Hindi data still had about 10% disputable labels in a hand audit, all on the
  over-flagging side.
- **Domain shift.** Training comments come from Twitter, Facebook, YouTube, ShareChat and Wikipedia
  talk pages. Comments on other platforms or about new events may look different.

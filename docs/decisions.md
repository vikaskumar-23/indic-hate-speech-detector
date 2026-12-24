# Decisions

Each entry gives the context, the options considered, the choice, and the evidence. Numbers come
from the committed reports in `ml/reports/`.

## 1. Rebuild the Hindi data instead of patching it

- **Context.** Hindi F1 was 0.58 in the earlier version of this work. The Hindi file had no
  documented origin.
- **Options.** (a) Keep the file and hope more training helps; (b) relabel it by hand; (c) trace each
  row to its source and use the official labels.
- **Choice.** (c), and where tracing showed the labels were unusable, replace the file.
- **Evidence** (`ml/reports/data/hindi_audit.json`). The file mixes 3,689 HateCheckHIn template rows
  (27.7% carry the opposite of the suite's gold label), 2,642 CONSTRAINT-2021 posts whose labels are
  unrelated to the official ones (43.6% of non-hostile and 43.7% of hate/offensive posts are labelled
  1), and 3,436 rows of unknown origin. An assisted first-pass review of 200 random rows (still to be repeated by the author) found 40% wrong. Relabelling ~10k
  rows by hand was not feasible, so v2 Hindi is CONSTRAINT-2021 (official tags, fake/defamation-only
  posts dropped) plus MACD Hindi (official labels). The same review of 100 rebuilt rows found 10% wrong,
  all on the over-flagging side. The before/after result is in decision 9.

## 2. One label: "hateful or offensive"

- **Context.** Marathi's positive class is hate + offensive + profane, MACD's is "abusive", the
  Bengali crowd labels include slurs, and English aggregates many definitions.
- **Options.** (a) Strict hate only (attacks on protected groups), which would mean dropping or
  relabelling most of the data; (b) the union of the source definitions.
- **Choice.** (b). The README, the model card and the UI say "hateful or offensive", and the CNERG
  baseline (which predicts "abusive") is described as a reference point rather than a like-for-like
  competitor. HateCheckHIn, whose definition is strict hate, is not used for training.

## 3. Splits from a hash of the normalised text

- **Context.** The spec asks for an 80/10/10 split stratified by label x language with no leakage,
  and the Hindi before/after comparison needs the same test rows in both data versions.
- **Options.** (a) `train_test_split` stratified on label x language after deduplication; (b) assign
  each row by a salted SHA-1 of its match key (lower-cased letters and vowel signs only).
- **Choice.** (b). Every copy of a text, exact or differing only in case, punctuation, digits, emoji
  or links, lands in the same split by construction, and the same text gets the same split in v1 and
  v2. Stratification holds in expectation; the split report shows every label x language stratum at
  79.7-80.1% train and 9.7-10.3% test.
- **Evidence** (`ml/reports/data/split_report_v*.json`). Deduplication removed 496 exact and 233
  normalised duplicates in v1 and dropped 81 groups whose copies disagreed on the label. A plain
  stratified random split of the same rows would have put 112 test rows (80 exact, 32 normalised)
  into training. Cross-split overlap after the hash split: 0. A character n-gram check found 30-99
  test rows per language with a near-duplicate (cosine >= 0.9) in training; metrics excluding them
  are reported alongside.

## 4. One cleaning function, and it never strips punctuation

- **Context.** The usual `re.sub(r"[^\w\s]", "", text)` deletes Devanagari and Bengali vowel signs,
  because they are combining marks rather than letters. A unit test demonstrates the bug.
- **Choice.** `indic_text.clean_text` (a dependency-free package imported by both training and the
  API) does HTML unescape, NFKC (which also folds look-alike letters such as mathematical bold),
  removes URLs and @mentions, drops invisible format characters except ZWJ/ZWNJ (which change how
  Indic conjuncts are written), caps character runs at three and collapses whitespace. Punctuation is
  left to the tokenizer. Both tokenizers were checked to round-trip Hindi, Marathi and Bengali text
  without losing vowel signs.

## 5. Threshold: maximise hate-class F1 on validation, one global value

- **Context.** 0.5 is arbitrary for a model trained on a 1:1-ish but not balanced mix.
- **Options.** Maximise hate F1; meet a recall target; per-language thresholds.
- **Choice.** One threshold per model, chosen on its validation split to maximise hate-class F1, then
  frozen for the test set and serving. Per-language thresholds were rejected because serving cannot
  know the language: Hindi and Marathi share a script. The trade-off is that the threshold balances
  precision and recall over the whole mix, so a language with a different base rate (Bengali is 1:2)
  gets a less tailored cut-off. The test metrics at 0.5 are reported next to the tuned ones.

## 6. Show the script, not the language

- **Context.** The UI needs to say what kind of text it saw.
- **Options.** A language-identification model; Unicode script ranges.
- **Choice.** Script from Unicode ranges (Latin, Devanagari, Bengali, Other), counting letters and
  vowel signs; ties go to the Indic script. Telling Hindi from Marathi in a short comment is
  unreliable, and a wrong language tag would be worse than an exact script tag.

## 7. No hand-written word list

- **Context.** The earlier version overrode the model with a list of words.
- **Choice.** Removed. Lists flag insults like "idiot" or reclaimed words regardless of context, are
  hard to defend, and silently disagree with the model card's numbers. The tuned threshold is the
  only post-processing.

## 8. Freeze the token embedding matrix during fine-tuning

- **Context.** The RTX 3060 Laptop GPU has 6 GB, about 2.3 GB of which is used by the desktop, and is
  shared with two other projects.
- **Options.** Smaller batches with more accumulation; 8-bit optimisers (extra dependency);
  gradient checkpointing (saves activations, not optimiser state); freezing the embeddings.
- **Choice.** Freeze `embeddings.word_embeddings` for both MuRIL and XLM-R. It holds 151M of MuRIL's
  237M parameters and 192M of XLM-R's 278M, so freezing it removes their gradients and Adam state
  (about 2 GB). Both models get the same treatment, so the comparison stays fair. fp16, max length
  128 (1.5% of texts are longer), batch 16 with 2 accumulation steps, 3 epochs, learning rate 3e-5,
  dynamic padding with length-grouped batches.

## 9. MuRIL as the deployed model, chosen on validation

- **Context.** Four candidates on the same splits: MuRIL and XLM-R base fine-tuned with identical
  settings, TF-IDF + logistic regression, and the published CNERG abusive-speech model zero-shot.
- **Rule.** The deployed ("primary") model is the one with the best **validation** macro-F1. Test
  scores are reported, never used to choose.
- **Evidence** (`ml/reports/metrics.json`). Validation macro-F1: MuRIL 0.8825, XLM-R 0.8797, TF-IDF
  0.8617, CNERG 0.8234. On test MuRIL and XLM-R are level (0.8847 vs 0.8844 at their tuned
  thresholds; XLM-R 0.8896 vs MuRIL 0.8861 at 0.5). XLM-R is better on English (0.835 vs 0.821),
  MuRIL slightly better on Hindi (0.879 vs 0.875) and Bengali (0.894 vs 0.891). Both beat TF-IDF by
  about 2 points overall and 3 on Hindi.
- **Trade-off.** The two transformers are statistically indistinguishable here; MuRIL also needs
  fewer tokens for Indic text (median 21 vs 25), which makes inference slightly cheaper. With a
  single seed per model, a different seed could flip the order.

## 10. INT8 ONNX for serving

Filled in from `ml/reports/parity.json` once the export runs.

## 11. Public model repo on the Hub

- **Context.** The Space must be public to be viewable and downloads the model at build time.
- **Options.** (a) Private model repo plus an `HF_TOKEN` Space secret; (b) public model repo.
- **Choice.** (b). The only token available is a write token for the whole account; storing it as a
  secret in a public Space would expose every repository if the container were ever compromised. The
  model repo holds only weights, tokenizer and reports, under CC BY-NC-SA 4.0 to respect the
  non-commercial, share-alike training data.

## 12. TypeScript 6.0 in the web app

- **Context.** The Vite template pins TypeScript 7, but `typescript-eslint` supports TypeScript below
  6.1 only.
- **Choice.** TypeScript 6.0, the last release with the JavaScript compiler API that
  `typescript-eslint` parses with, so the ESLint checks the project's quality bar requires can run.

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
  1), and 3,436 rows of unknown origin. An AI first pass judged 80 of 200 sampled rows wrong (40%). The author then checked 50 of those rows, with the first pass's label preselected, and agreed with all 50; 19 of them had a wrong label in the original file (38%, 95% interval 26% to 52%). Relabelling ~10k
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

## 5. Threshold: best validation macro-F1, ties to fewer false flags, one global value

- **Context.** 0.5 is arbitrary for a model trained on a 1:1-ish but not balanced mix.
- **Options.** Maximise hate F1; maximise macro-F1; meet a recall target; per-language thresholds.
- **Choice.** One threshold per model, chosen on its validation split: the best macro-F1, and among
  cut-offs within 0.002 of the best, the highest one (fewest normal comments flagged). It is then
  frozen for the test set and serving. Decision 20 adds a second one to XLM-R v3,
  for comments in English letters.
- **History.** The first rule maximised hate-class F1. It produced low cut-offs (0.28 for MuRIL,
  0.375 for the served 8-bit model) that flagged about 12% of normal validation comments, and people
  trying the demo saw ordinary Hinglish praise flagged. Macro-F1 weighs both classes, and the near-tie
  preference picks the stricter end of a flat curve. For the served model the cut-off moved from
  0.375 to 0.575 (`ml/reports/threshold_sensitivity.json`, `served_threshold_change`): normal comments
  flagged on test fell from 12.4% to 9.6% (English 19.4% to 14.6%), hate recall fell from 0.896 to
  0.866 (English 0.837 to 0.780, Hindi 0.898 to 0.872, Marathi 0.917 to 0.897, Bengali 0.906 to
  0.876), and test macro-F1 went from 0.884 to 0.886. The test split was scored once at the new value. Per-language thresholds were rejected because serving cannot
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
- **Evidence** (`ml/reports/metrics.json`, thresholds by the rule in decision 5). Validation
  macro-F1: MuRIL 0.8826, XLM-R 0.8809, TF-IDF 0.8624, CNERG 0.8229. On test XLM-R is slightly ahead
  (0.8886 vs 0.8839); a paired bootstrap of that 0.005 gap gives a 95% interval of -0.001 to 0.010,
  so it is within noise. XLM-R is better on English (0.825 vs 0.804); Hindi (0.880 vs 0.877) and
  Marathi (0.909 vs 0.911) are level. Both beat TF-IDF by about 2 points overall.
- **Trade-off.** The two transformers are statistically indistinguishable here; MuRIL also needs
  fewer tokens for Indic text (median 21 vs 25), which makes inference slightly cheaper. With a
  single seed per model, a different seed could flip the order.

## 10. 8-bit ONNX for serving, with its own threshold

- **Context.** The fine-tuned model is 950 MB in PyTorch. The host has no GPU, limits the code
  bundle to 500 MB and bills CPU time.
- **Options.** PyTorch on CPU; ONNX fp32; dynamic INT8 (weights and activations); weight-only
  8-bit (`MatMulNBits`, 8-bit blocks of 32) with fp32 or int8 arithmetic.
- **Evidence** (`ml/reports/quantization_experiment.json`, 1,000 validation comments). Dynamic INT8
  agreed with fp32 on only 62-88% of decisions and made a comment's score depend on the other
  comments in its batch (up to 0.78), because activations are quantized with one scale per batch.
  Weight-only 8-bit agreed on 98.7% with no batch dependence. With `accuracy_level=4` the MatMul
  quantizes each row on the fly: about 7 times faster at batch 1 than the same weights with fp32
  arithmetic in that run, with the same agreement.
- **Choice.** Weight-only 8-bit, `accuracy_level=4`. On the test set (`ml/reports/parity.json`): 250
  MB (3.8 times smaller), macro-F1 0.8858 vs 0.8839 for PyTorch at their own thresholds, the same
  decision on 98.2% of comments. On a
  quiet laptop it is about as fast as PyTorch per comment, not faster; the gain is size and an image
  without PyTorch.
- **Threshold.** The 8-bit model gets its own threshold, tuned on validation by the same rule
  (decision 5): 0.575 vs 0.593 for fp32. `ml/reports/threshold_sensitivity.json` shows the curves are
  flat: validation hate-class F1 changes by at most about 0.005 anywhere between 0.2 and 0.6 for
  either model, so small differences between the two cut-offs are noise, not a shift in
  probabilities (mean probability 0.446 vs 0.440). The serving bundle's `model_meta.json` carries
  the 8-bit threshold.

## 11. Model repo visibility on the Hub: public

- **Context.** The Space must be public to be viewable and downloads the model at build time.
- **Options.** (a) Private model repo plus a read token as a Space secret; (b) public model repo.
- **Trade-off.** (b) needs no token in the Space. (a) keeps the weights private but needs a token;
  it should be a fine-grained read-only token for this one repo, never an account-wide write token.
  The model repo holds only weights, tokenizer and reports, under CC BY-NC-SA 4.0, chosen by this
  project because several training sets are non-commercial or share-alike.
- **Choice.** Public, for research and non-commercial use only. The Vercel function downloads the
  weights without a token. Both model pages quote the terms of the CONSTRAINT-2021 authors, who give
  no licence and do not state terms for trained models (decision 18).

## 12. TypeScript 6.0 in the web app

- **Context.** The Vite template pins TypeScript 7, but `typescript-eslint` supports TypeScript below
  6.1 only.
- **Choice.** TypeScript 6.0, the last release with the JavaScript compiler API that
  `typescript-eslint` parses with, so the ESLint checks the project's quality bar requires can run.

## 13. Hosting: one Vercel function after the free Space disappeared

- **Context.** The plan was one free Hugging Face Docker Space serving the API and the React
  build. When it was time to deploy, the Hub refused to create it (HTTP 402: "hosting Gradio and
  Docker Spaces on free cpu-basic requires a PRO subscription"). Static Spaces are still free.
- **Options checked, with what ruled each out.**
  - Hugging Face Gradio Space on ZeroGPU (free GPU, Gradio as host): free accounts must be at least
    30 days old (HTTP 402); this account qualifies only after the deadline.
  - Render free web service (0.1 CPU, 512 MB): measured resident memory of the API with the 8-bit
    model is about 400 MB after loading and 490-520 MB at the peak of a batch of 8, before the web
    framework, so it would be killed for running out of memory.
  - Hugging Face PRO or a paid instance: works, but costs money every month.
  - Running the model in the browser: free, but a 250 MB download per visitor and a rewrite.
  - **Vercel Hobby, one Python function** (500 MB bundle, 2 GB memory, 1 vCPU, 300 s per request,
    4 active CPU-hours a month): the same FastAPI app and React build fit. Checked again on
    2026-12-26 in Vercel's docs: memory and duration in
    [Functions limits](https://vercel.com/docs/functions/limitations) ("Hobby: 2 GB / 1 vCPU",
    Python bundles 500 MB, 300 s), Hobby fixed at 2 GB in
    [Memory and CPU](https://vercel.com/docs/functions/configuring-functions/memory), and 4 hours of
    Active CPU, 360 GB-hours of memory and 1 million invocations a month in
    [Pricing](https://vercel.com/docs/functions/usage-and-pricing); a Hobby team over a limit is
    paused. None of these pages states the size of `/tmp`; the live function writes a model of up to
    291 MB there, so at least that much is available. Linux dependencies
    measure 173 MB, so with the 250 MB model the bundle is about 430 MB.
- **Choice.** Vercel (`deploy/vercel/`), keeping the Dockerfile for local runs. The files for
  the Space were deleted on 27 December 2026.
- **Consequences.** CPU time is metered, so scans are capped by comments per day and the default
  scan size is 100 comments (`ml/reports/scan_cost.json` has the CPU cost per scan). Limits are in
  memory per function instance (see `docs/development.md`). A cold start loads the model, so the UI
  explains a slow first request.

## 14. v3 training data: v3-syn chosen; cleaning doubtful labels (v3-clean) not adopted

- **Rules, written before the runs** (`ml/src/indic_hate_ml/select_next.py`): an arm passes when,
  for MuRIL and XLM-R, its mean selection number over 3 seeds beats the model's v2 mean and no
  original language group (English original rows, Hindi, Marathi, Bengali) is more than 0.01
  macro-F1 below v2. All choices on v3 validation only.
- **Arms** (`ml/reports/v3/arm_decision.json`): v3 and v3-rom failed on English original rows
  (v3: MuRIL -0.0125, XLM-R -0.0139; v3-rom: XLM-R -0.0163). v3-syn passed for both (selection
  0.8792 and 0.8743; English -0.0047 and -0.0022) and was tuned; v3-nohx passed with a lower
  average (0.8591). Tuning picked learning rate 2e-5, 4 epochs, frozen embeddings for both models
  (`setting_decision.json`).
- **A fault in the v3-rom runs, found on 27 December 2026.** The arm has 74,335 romanised copies of
  Hindi comments, up to three spellings of each. The plan was that the copies of one comment share
  a weight of one, so together they count as about 31,207 rows
  (`ml/reports/data/split_report_v3-rom.json`). The weights were in the data, but the Transformers
  Trainer drops columns the model does not take as input, so they never reached the loss: every copy
  counted fully. The -0.0163 above therefore belongs to v3-rom with full-weight copies.
  - *Trained again the same day* with the weights in the loss, as v3-romw: same data, settings and
    seeds, 6 runs, judged by the unchanged rule (`ml/reports/v3/rom_weights_decision.json`). Means
    of 3 seeds; the English column is the change against v2:

    | Arm | MuRIL selection | English | XLM-R selection | English | Average | Rule |
    |---|---|---|---|---|---|---|
    | v3-rom, weights lost | 0.8777 | -0.0083 | 0.8754 | -0.0163 | 0.8765 | fails |
    | v3-romw, weights used | 0.8786 | -0.0096 | 0.8757 | -0.0029 | 0.8772 | passes |
    | v3-syn | 0.8792 | -0.0047 | 0.8743 | -0.0022 | 0.8767 | passes |

  - *What this means.* As planned, the arm passes, and the rule would have picked it over v3-syn by
    0.0005. That lead is too small to call it better: seeds of one arm and model differ by up to
    0.0045. MuRIL did better on v3-syn, XLM-R on v3-romw, and MuRIL's English loss on v3-romw is
    just inside the 0.01 limit. v3-romw was not tuned and has seen no test set.
  - *How the weights count.* The loss divides by the sum of the weights in each batch of 16, so the
    copies with a weight below 1 make up 18.7% of the loss instead of the planned 17.8% (34.7%
    without weights).
  - *The served models.* Not affected. Every row of v3-syn and v3-syn-nohx has weight 1, and v2 has
    no weights, so training was the same with or without this fault. They were not changed after the
    new result.
  - *Fixed.* `train.py` now sets `remove_unused_columns=False`, and a test checks that the weights
    arrive in the loss through the Trainer.
- **v3-clean, a negative result** (`clean_decision.json`). The author checked 100 more training
  comments (75 the models doubted, 25 random, labels preselected) and flipped 33 of the 75 and none
  of the 25. v3-clean applied those labels, dropped the 8 unsure rows and dropped every other row
  the models confidently doubted. By the rule written before its runs it **fails**: MuRIL's
  selection number fell (0.8757 against v3-syn's 0.8792) and its English original rows fell 0.0119
  against v2, past the 0.01 limit. XLM-R improved slightly (0.8753 against 0.8743). So the
  doubtful-row search finds real label errors (44% of the 75 checked were wrong, 47% confirmed right,
  the rest unsure), but dropping every row it doubts costs more than it gains. v3-syn stays; the 33 corrected labels are kept in
  `ml/data/v3/labels/review_answers_doubtful-1.csv` for a future, smaller change.

## 15. The v3 finalists do not pass the go-live rule (English); MuRIL v2 stayed live

- **Rule, written before any v3 result** (UPDATE-2 W4, `ml/src/indic_hate_ml/golive_check.py`): a
  v3 model replaces the live 8-bit MuRIL v2 only if fewer normal romanised comments and fewer normal
  1-5 word comments are flagged, and no original language loses more than 0.01 macro-F1 on the
  frozen v2 test. Everything else is a trade-off for the author.
- **Result** (`ml/reports/v3/golive_check.json`, 8-bit against 8-bit, each at its own
  validation threshold). Both finalists pass on romanised text (normal flagged 28.8% to 6.7% for
  MuRIL, 4.9% for XLM-R; 4,697 rows) and on short comments (14.2% to 9.3% and 7.7%; 2,745 rows),
  and Hindi, Marathi and Bengali stay within 0.01. English fails: MuRIL 0.8169 to 0.7923 (-0.0246,
  paired bootstrap 95% interval -0.0412 to -0.0074), XLM-R to 0.7881 (-0.0288, -0.0479 to -0.0094),
  on 1,514 comments. The reported mistakes improve from 7 of 8 flagged to 1 of 8 (MuRIL) and 0 of
  8 (XLM-R); four of the eight are in the synthetic training rows, so this says nothing about unseen
  sentences (`docs/data-v3.md`, "Reported mistakes").
- **Decision.** Neither finalist went live. A later one, trained without HateXplain, did
  (decision 18). Why English fell is in
  `docs/data-v3.md` ("Why English fell").

## 16. v3-syn2 (normal comments with teri/tera/tu/tum): a negative result

- **Rule** written and committed before its rows were used (`pronoun_arm.py`, commit 1c7ceb1),
  with a frozen probe set of 155 normal and 128 offensive comments.
- **Result** (`ml/reports/v3/pronoun_decision.json`, 3 seeds each against v3-syn rerun with the
  same setting). MuRIL: normal probe comments flagged 1.1% to 0.2% (interval -1.7 to -0.2 points),
  recall within 3 points, but English original rows -0.0166 against v2, past the 0.01 limit: fails.
  XLM-R: probe flags 18.9% to 13.3% (interval -8.6 to -2.8 points), but normal validation comments
  with those words flagged more (11.4% to 12.8%): fails. The arm is not adopted.
- **A wording slip, recorded.** The rule text speaks of "the 88 validation rows" (rows with
  teri/tera/tere); the code counted all five words (161 normal rows). On the teri/tera/tere rows
  alone (75 normal) XLM-R also rises (11.1% to 13.3%), so the result is the same either way.

## 17. A model chooser that needs only repo ids and revisions

- **Choice.** The API keeps a registry of models (`api/app/registry.py`); visitors pick one with
  `?model=`, the site shows a picker only when more than one is offered, and the "How good is it?"
  page compares the served model with the newer ones on the same held-out comments.
- **Why one at a time.** Vercel's writable `/tmp` is limited and an 8-bit model is 250-290 MB (the
  exact limit was not confirmed in the current Vercel docs), so the
  registry keeps one model loaded and deletes the previous download when someone switches.
- **Faults found after the switch (26 December 2026).** The live log showed the first and the
  last; replays of the serving code measured them.
  - *Memory.* The function's peak rose with every switch, from 1,082 to 1,799 MB of its 2 GB. The
    registry took the old model out with `old, _ = popitem()`, and the name `_` kept it in memory
    while the next one was downloaded and loaded. It is now deleted by key, and a test checks that
    the old model is gone before the next one loads. That was not enough alone: the C allocator
    keeps freed memory, separately for each worker thread. In a replay with 13 loads, a long scan
    after each and four threads, the peak was 2,637 MB with the old code, 2,375 MB with the fix, and
    1,429 MB with the fix and `malloc_trim` before each download (`deploy/vercel/server.py`).
  - *Two scans at once.* The API allows two, and XLM-R then peaked at 2,258 MB with long comments
    (MuRIL v2: 1,970 MB). ONNX Runtime's memory arena keeps its largest size for good; with
    `enable_cpu_mem_arena = False` the peak is 1,810 MB for two scans and 1,313 MB for one (1,716 MB
    before), the scores are identical and a scan takes about 4% longer.
  - *Cold start.* One start failed with `FileNotFoundError` on `model_meta.json`: an earlier process
    had ended during its download, `/tmp` outlived it, and the next process took the half-filled
    folder for a finished one. A download now goes to `<id>.partial` and gets its real name only
    when it is complete.
- **Fault found in review (27 December 2026).** The registry held its lock during a download and
  load, so other requests waited for the whole of it, without the 30 s limit. The lock is now free
  meanwhile. One model loads at a time, after the old one is removed, and everyone else who needs
  a model that is not loaded gets `MODEL_BUSY` after 30 s.
- **Status.** In use since 26 December 2026 with two models (decision 18). Adding a model needs its
  bundle on the Hub and an entry in the `MODELS` value in Vercel; no code changes.

## 18. XLM-R v3-syn-nohx becomes the default although it missed the rule by 0.0005

- **Context.** After decision 15, XLM-R was trained on v3-syn without HateXplain, under a rule
  written before its runs (`docs/data-v3.md`, "v3-syn-nohx"). It passed on validation and was then
  checked once on the frozen v2 test against MuRIL v2 (`ml/reports/v3/golive_nohx.json`, 8-bit
  against 8-bit).
- **Result.** It missed the go-live rule: English macro-F1 changed by -0.0105 (95% interval -0.0289
  to +0.0073) and the limit is -0.01. Hindi, Marathi and Bengali stayed inside the limit (-0.0047,
  -0.0043, +0.0099).
- **Options.** (a) Keep MuRIL v2 and offer XLM-R in the chooser; (b) make XLM-R the default and keep
  MuRIL v2 in the chooser.
- **Choice.** (b), by the author, as a trade-off. The rule and the threshold were not changed.
  - Better: normal comments flagged fall from 14.6% to 9.8% in English, 28.8% to 4.9% in Hindi/Urdu
    typed in English letters, and 14.2% to 7.5% in comments of 1 to 5 words.
  - Worse: **English hate recall falls from 78.0% to 71.5%**, so more hateful English comments are
    missed. Normal Marathi comments flagged rise from 8.0% to 9.2%. The model is larger (291 MB
    against 250 MB) and uses more memory (a peak of 1,230 MB against 954 MB for 500 comments).
- **Data terms.** The CONSTRAINT-2021 authors give no licence. Their repository allows "research
  purposes only" and the shared task's terms allow redistributing the data only "for the purpose of
  non-commercial and academic-research"; they do not state terms for trained models. The author
  chose to publish the weights, without any dataset rows, with those terms quoted on both model
  pages.
- **Going back.** Put `muril-v2` first in `MODELS` in Vercel and redeploy. Both entries pin a full
  Hub commit.


## 19. Scans give their turn away every 10 comments

- **Context.** Two inferences may run at once. A scan scored 100 comments per turn and took its slot
  back at once when it released it, so with two scans running everybody else waited until a whole
  scan was done or got `SERVER_BUSY` after 30 s.
- **Measured on the live server** (XLM-R, 1 vCPU, the same 100 real comments, 26 December 2026,
  before the change): one batch of 100 took 21.0 s. Batches of 10, sorted by length, took 16.4 s in
  total, the longest 3.9 s; batches of 25 took 19.1 s, the longest 9.3 s. No label changed.
- **Options.** (a) A slot reserved for text checks: a third scan would still starve, and three
  inferences at once need more memory; (b) a first come, first served queue with short turns.
- **Choice.** (b), with batches of 10 sorted by length (`api/app/service.py`). A text check waits for
  running batches, not for a scan, and at most two inferences run at once, as before.
- **Consequences.** With three or more scans each one takes longer. A scan that runs out of time or
  waits 30 s for a turn answers with what it has scored (`stopped_early`).

## 20. A lower cut-off for comments in English letters (XLM-R v3)

- **Context.** The author typed a hateful English sentence that MuRIL v2 flagged and the default,
  XLM-R v3, did not: it scored 0.28 against a cut-off of 0.604. That was no accident: decision 18
  had accepted lower English recall (71.5% against 78.0%).
- **Options.** (a) Make MuRIL v2 the default again: it flags 28.8% of normal comments in Hindi or
  Urdu typed in English letters. (b) Lower the cut-off for every comment: Hindi, Marathi and Bengali
  would get more false flags for a problem they do not have. (c) A separate cut-off for comments
  mostly in English letters. The script is known exactly when a comment is served; the language is
  not (decision 5).
- **Choice.** (c), by the author: 0.25. The rule: the lowest cut-off, in steps of 0.05, whose share
  of normal English validation comments flagged is not above that of MuRIL v2 (13.3%). At 0.25 it is
  13.1%, at 0.2 it is 13.7%.
- **Result on validation.** English hate found 70.6% to 80.8%, normal comments flagged 8.4% to
  13.1%. Hindi and Urdu in English letters (1,500 rows): 88.1% to 91.4%, and 3.4% to 6.3%.
- **Result on test**, read after the choice (`ml/reports/v3/latin_cutoff.json`). English macro-F1
  0.806 to 0.828, hate found 71.5% to 80.1%, normal comments flagged 9.8% to 14.4%. MuRIL v2 has
  0.817, 78.0% and 14.6%. Hindi and Urdu in English letters: macro-F1 0.904 to 0.903, found 84.4% to
  88.5%, flagged 4.9% to 7.6%.
- **Limits.** The idea came from one missed sentence, and these test rows had been read twice
  before. Romanised comments pay for the English gain with more false flags. A score of 0.25 is not
  "25% likely to be hate"; it is only a place to cut.
- **Consequences.** Every answer carries the cut-off it was judged by, the page draws its mark there,
  and flagged comments are listed first even when an unflagged one has a higher score. The value is
  tied to the model version in `api/app/model.py`, so another model does not inherit it.

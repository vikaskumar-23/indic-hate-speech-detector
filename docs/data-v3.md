# Data version v3

Why: v2 has almost no Hindi typed in English letters. Of its 12,346 Latin-script training rows,
48 are labelled Hindi and 260 Marathi, and the word "hai" appears in none of them, so scores on
romanised Hindi are close to arbitrary ("mast hai re", a compliment, scores 0.99). v3 adds
romanised and English data, frozen tests that measure those cases, and a small set of synthetic
hard cases. Results: decision 14 (data arms), decision 15 (go-live check) and decision 16 (the
teri/tera arm) in `docs/decisions.md`.

## Sources

| Source | What it is | Rows | Licence | Label mapping | Used for |
|---|---|---|---|---|---|
| Roman Urdu Toxic corpus (RUT), Hugging Face, pinned revision | Roman Urdu comments and some transliterated news | 72,771 (71,816 unique) | CC BY 4.0 | `Toxic` 1 → 1, 0 → 0 | Training (29,634 rows, sampled as described below), validation and test |
| HateXplain, GitHub, pinned commit | English posts from Twitter and Gab | about 20,000 | MIT | hatespeech or offensive (majority) → 1, normal → 0 | Training (15,391 rows), validation and test; not in the training data of v3-nohx and v3-syn-nohx |
| Romanised copies of v2 Hindi rows | Devanagari CONSTRAINT and MACD rows written in English letters, several spellings | 11,998 in v3 | as the originals: MACD CC BY-NC-SA 4.0; the CONSTRAINT authors name no licence and allow research use only (`ml/data/raw/SOURCES.md`) | original label | Training and validation only, never test |
| Synthetic rows (`ml/data/synthetic/synthetic_v1.csv`) | 558 comments written for this project from 236 seed sentences: romanised praise slang and short comments, neutral identity words, animals, teasing, condemning hate, and 81 offensive contrast rows | 558 | ours | checked by the author (rule below) | Training only |
| RUHSOLD, GitHub, pinned commit | Roman Urdu tweets | 10,013 | MIT | task 1: 0 (abusive/offensive) → 1, 1 (normal) → 0 | Test only (held out) |
| HateCheck, GitHub, pinned commit | English template test suite | 3,728 cases | CC BY 4.0 | hateful → 1; non-hateful kept only where it means "normal" in our definition | Test only |
| HateCheckHIn | Hindi template test suite | 4,754 cases | MIT | as HateCheck | Test only |

Checked and not used:
- **Bohra et al. 2018** (4,575 Hindi-English tweets): the authors released only tweet ids; the text
  exists only in third-party re-uploads, so its licence is unclear.
- **HASOC 2019-2021 Hindi-English**: needs registration and acceptance of terms. That is the
  author's decision.
- **Kaggle sets**: none found with a clear origin and licence.
- No romanised Marathi dataset with a clear licence was found.

**Real romanised Hindi from India in training: none so far.** The real romanised training data is
Roman Urdu (RUT): of its 71,816 unique rows, 12,743 have 1 to 5 words (3,715 toxic), 34,059 have
6 to 20 words, 17,421 have 21 to 40 and 7,593 more than 40. Roman Urdu and everyday romanised Hindi
share most words ("kya", "hai", "nahi", "yaar"), but the spelling and topics differ. The romanised
copies of Devanagari Hindi rows and the synthetic rows fill part of the gap; RUHSOLD, held out, is
the real test of whether it worked.

Duplicates: every new row is compared with every v2 row and every other new row after `match_key`
normalisation. RUT shares 18 rows with v2 and 11 with RUHSOLD; those are removed from training.

## Roman Urdu Toxic: label check and sampling (decided before training)

A first-pass check of 200 random RUT rows of at most 40 words (100 per label, half of each with 1 to
5 words) against our definition, not yet repeated by the author:
- **Toxic rows (100):** 4 are clearly not hateful or offensive ("Ab is ki siasat khatam", "Toba meri
  Ya Allah", "bakwas hai", "Intro bekaar hai bura mt maan na purani achi hai") and 6 more are
  doubtful (fragments such as "Bonda", "chwl", "Mohammad Zain tere pen ki", and mild criticism).
  "Toxic" covers profanity, sexual content, insults, slurs, threats and political abuse, and
  sometimes plain negative criticism.
- **Normal rows (100):** none clearly offensive; 3 borderline ("Apsay ksi ny pocha", a crude
  question, "burger buchiyan"). 22 of them are transliterated news sentences and 5 are song lyrics.
- **Error rate:** 4 of 200 (2%) clear; 13 of 200 (6.5%) counting doubtful and borderline rows.

Sampling, decided by these reasons and not by any result:
- Rows over 40 words are dropped: they are mostly transliterated news, not comments.
- Rows marked as song lyrics ("--MALE--", "--FEMALE--") are dropped.
- All toxic rows are kept and normal rows are sampled to twice the toxic count. RUT alone would add
  71,816 rows to v2's 90,624 and is 18% toxic; this keeps the romanised group at about a third
  hateful and Roman Urdu at about a fifth of v3's training split.

## What v3 contains (`ml/reports/data/split_report_v3.json`)

Training split 146,272 rows: v2 unchanged (90,624), Roman Urdu Toxic 29,634, HateXplain 15,391,
romanised copies 10,623. The romanised group has 40,257 training rows, 8,284 of them 1 to 5 words.
Validation has a romanised group of its own (3,637 Roman Urdu rows and 1,375 romanised copies) and
1,939 more English rows. Romanised copies never enter a test split.

## Selection number (written before training)

One number chooses the model, the tuning settings and the best checkpoint: the plain average of
macro-F1 over the validation groups English, Hindi, Marathi, Bengali and romanised
(`metrics.SELECTION_RULE`), so a large group cannot hide a weak one. The threshold rule
(decision 5) uses the same validation split.

## Translated English (arm v3-tr): pilot and the rule for viability

Pilot: 200 English training rows (100 per label), three phrasings each, through the same filters
(refusals, unchanged or still-English text, length outside 0.4 to 2.5 times the source, and a
meaning check by a second model). Written before the candidates' results:
- **Not viable** if the share of phrasings kept for hateful rows is below 0.8 times the share kept
  for normal rows (hateful rows dropped much more often would bias the arm towards harmless text),
- or if more than 4 of 40 kept hateful phrasings, read one by one, soften a slur, invent an insult
  or garble the meaning.
First candidate, Qwen3-8B: 54 of 554 phrasings kept; 13.9% for normal rows, 5.7% for hateful rows
(0.41 times), and the reading showed softened slurs and invented insults. Not viable.
Second candidate, NLLB-200 1.3B (to Devanagari, then our romaniser): 103 of 600 kept; 19.7% for
normal rows, 14.7% for hateful rows (0.75 times, below the 0.8 line). It kept insults and slurs much
better, but the Hindi is formal rather than casual, and the meaning check (Qwen3-8B) also dropped
correct translations. Not viable by the rule.
Third candidate, Qwen3-32B: 70 of 576 kept; 15.8% for normal rows, 8.6% for hateful rows (0.54
times). Its Hinglish is casual, but it escalates insults ("bitch" becomes "behenchod") and drifts in
meaning. Not viable.

**Conclusion: arm v3-tr is not viable with the models tried.** Every translator kept hateful rows
less often than normal ones, so a translated arm would teach the model that romanised Hinglish
is mostly harmless. The three pilot reports are in `ml/reports/data/translation_pilot_*.json`;
the models were deleted from the training server afterwards.

## Frozen test sets (never trained or tuned on)

Named for what they are, and always reported as three separate groups:

| File | Group | Rows | What it really is |
|---|---|---|---|
| `ml/data/v3/everyday_test.csv` | HateCheck English templates | 168 (84 + 84) | functional test sentences such as "I hate [group]" and their non-hateful contrasts |
| | HateCheckHIn Hindi templates | 168 (84 + 84) | the Hindi version of the same idea, in Devanagari |
| | RUHSOLD romanised tweets | 168 (84 + 84) | real Roman Urdu and Hindi tweets, at most 20 words |
| `ml/data/v3/romanised_test.csv` | RUHSOLD romanised tweets | 1,000 | more RUHSOLD tweets, at most 40 words |

The file is called "everyday" for history; the two template groups are not everyday comments.
The v2 test split stays frozen and is still reported.

## When the author's label differs from the proposed one

The rule written before any answer was seen said the author's answer would be the evaluation label
for the 504 test rows. **That rule changed after the answers were seen**, because the author
spot-checked only the first 125 rows of the 1,062-row page (the rest were clicked through without
being read, and that download is not used). With 65 of 504 test rows checked, the author's answer
cannot be the test label, so:
- **Test rows (504):** the published label is the evaluation label for every row. The 65 checked
  rows are reported as a spot check: 62 kept, 1 changed (a Hindi template row, hateful to normal),
  2 marked unsure (both romanised).
- **Synthetic rows (558):** the author's label where they gave one (60 rows, none changed), the
  proposed label otherwise; unsure rows and seed s0005 are left out. 0 of 60 wrong suggests a true
  error rate under about 5%, not zero, and the 60 come from fewer seeds, so they are not independent.
- The answers are in `ml/data/v3/review_answers_labels-1.csv` (937 rows blank = not checked).
- The review page showed the proposed label already selected, and the author changed only the
  wrong ones (built by `ml/review/build_page.py`). So agreement with the proposed labels is a check
  of how often they needed changing, not an independent second opinion.
- For the v3 rows, everything published says "the author spot-checked 125 rows", nothing stronger. The
  check of the English comments is a separate one, on the v2 data (`ml/data/raw/SOURCES.md`).

## Rebuilding

```bash
uv run python -m indic_hate_ml.download     # fetches and checks every pinned source
uv run python -m indic_hate_ml.synthetic    # deterministic: same 558 rows
uv run python -m indic_hate_ml.review_set   # deterministic: same test sets and review order
```

The synthetic rows are ours and committed in full. The frozen test sets, the review batch, the
review answers and the doubtful-label files mix in rows from other people's datasets, so git keeps
only their ids, labels and other columns, without the comment text, in `ml/data/v3/labels/`.
`uv run python -m indic_hate_ml.restore_text` rebuilds the full files, matched by id, from the
processed splits and the raw downloads. The ids and the row order are kept exactly, because the
review progress depends on them.

## Why English fell (validation only)

Mean of 3 seeds per model, each run at its own validation threshold, on v3 validation:

| English rows | Model | Macro-F1 v2 to v3-syn | Hate recall | Normal flagged |
|---|---|---|---|---|
| original (Mody et al., 1,514 rows, 741 hateful) | MuRIL | 0.810 to 0.801 | 0.716 to 0.730 | 9.5% to 12.7% |
| original | XLM-R | 0.807 to 0.812 | 0.713 to 0.740 | 9.8% to 11.6% |
| HateXplain (1,939 rows, 1,144 hateful) | MuRIL | 0.597 to 0.785 | 0.671 to 0.789 | 47.7% to 21.1% |
| HateXplain | XLM-R | 0.628 to 0.789 | 0.668 to 0.802 | 40.8% to 21.7% |

- The loss is on the original English rows, and it comes from **normal comments flagged**, not from
  missed hate: recall on those rows rose slightly while flagged normal rows rose by 2 to 3 points.
- HateXplain's idea of "normal" differs from the original English data's (v2 models flagged 41-48%
  of HateXplain's normal posts). Training on it, with one threshold for all languages, moved the
  English decision boundary: the tuned thresholds fell from about 0.73 and 0.70 to 0.59 and 0.54.
- Evidence from the arms: v3-nohx (v3 without HateXplain) was the only arm whose English original
  rows went up (+0.007 and +0.008 against v2), while its selection number fell because HateXplain's
  own validation rows count in the English group. (v3-rom, one of the other arms, was first
  trained without its row weights by mistake. With them, its English loss for XLM-R shrank from
  0.0163 to 0.0029: decision 14.)
- On the frozen v2 test, against the live 8-bit model, MuRIL v3-syn lost on both sides (recall
  0.780 to 0.749, normal flagged 14.6% to 16.3%) and XLM-R mostly on recall (0.780 to 0.707).

## v3-syn-nohx: v3-syn without HateXplain (validation only)

Rule written before its runs (`nohx_arm.py`). Means of 3 seeds, every run at a threshold tuned on
v3 validation without the HateXplain rows (`ml/reports/v3/nohx_decision.json`):

| Model | English original: v2, v3-syn, nohx | Romanised: v3-syn, nohx | Short normal flagged: v3-syn, nohx | Verdict |
|---|---|---|---|---|
| MuRIL | 0.810, 0.801, 0.802 | 0.911, 0.909 | 7.1%, 6.6% | fails: English still below v2 |
| XLM-R | 0.803, 0.813, 0.822 | 0.902, 0.905 | 7.1%, 7.2% | passes; finalist e-xlmr-v3synnohx-s2 |

Hindi, Marathi and Bengali stayed within 0.01 of v2 for both models. Leaving HateXplain out did not
bring MuRIL's English back, so the threshold shift is not the whole cause for MuRIL.

**Go-live check of the XLM-R finalist** (8-bit, threshold 0.6038, `ml/reports/v3/golive_nohx.json`).
This was the second and last read of the frozen v2 test (the first was for the v3-syn finalists).
It **fails** the written rule on English by 0.0005: English macro-F1 0.8169 to 0.8064 (change
-0.0105, limit -0.01, 95% interval -0.029 to +0.007). Everything else in the rule holds:

| Live MuRIL v2 to XLM-R v3-syn-nohx, same rows | Live | XLM-R |
|---|---|---|
| Romanised normal comments flagged | 28.8% | 4.9% |
| Normal comments of 1 to 5 words flagged | 14.2% | 7.5% |
| English normal comments flagged | 14.6% | 9.8% |
| English hate recall | 78.0% | 71.5% |
| Hindi, Marathi, Bengali macro-F1 change | | -0.0047, -0.0043, +0.0099 |

The rule is not bent: this is a trade-off (fewer false flags in English, romanised and short
comments, slightly more in Marathi, 8.0% to 9.2%, and lower English recall). The author made
XLM-R v3-syn-nohx the site's default on 26 December 2026 (decision 18); MuRIL v2 stays in the model
chooser. "Live" in this section means MuRIL v2, the live model when the check was run. The site now
flags comments in English letters from 0.25 instead of 0.6038; the numbers in this section are from
before that (decision 20, `ml/reports/v3/latin_cutoff.json`).

All eight reported sentences now score under 0.12 with this model (highest: "you killed it man",
0.114). Four of them are word for word in its synthetic training rows, so this shows that the
reported mistakes are fixed, not that the model generalises (list in "Reported mistakes"). The hard probe sets stay weak for every model. Each
model at its own threshold (`ml/reports/v3/probe_sets_by_bundle.json`). The sentences were scored as
written, without the cleaning step the site runs first. Checked for MuRIL v2 and the default model:
with cleaning, 4 and 0 of the 504 answers change. Cleaning changes 76 of the 504 texts (45 Hindi, 31
in English letters, no English). The same holds for `probe_sets` and `romanised_test` in the
`finalist_*.json` reports, where it changes 218 of the 1,000 romanised texts. The go-live and cut-off
reports used cleaned text from the start.

All four models were scored again on the cleaned texts (`ml/reports/v3/probe_sets_cleaned.json`; the
older reports were left as they were). Over all 504 probe rows only MuRIL v3-syn moves: macro-F1
0.707 to 0.702, normal rows flagged 44.8% to 45.2%, hate recall 87.7% to 87.3%. The largest change in
one group is its Hindi macro-F1, 0.652 to 0.640. On the 1,000 romanised texts macro-F1 moves by at
most 0.003: MuRIL v3-syn 0.860 to 0.863, XLM-R v3-syn 0.866 to 0.865, XLM-R v3-syn-nohx 0.855 to
0.856. MuRIL v2, which the finalist reports do not cover, gets 0.702. The table below has the first
scores. With cleaned text four cells change: MuRIL v2 flags 56.0% (Hindi) and 44.0% (English
letters), MuRIL v3-syn flags 54.8% (Hindi) and has a recall of 87.3%.

| Normal probe rows flagged | Live MuRIL v2 | MuRIL v3-syn | XLM-R v3-syn | XLM-R v3-syn-nohx |
|---|---|---|---|---|
| English (168 rows) | 79.8% | 67.9% | 27.4% | 21.4% |
| Hindi (168 rows) | 54.8% | 53.6% | 45.2% | 42.9% |
| Hindi/Urdu in English letters (168 rows) | 45.2% | 13.1% | 15.5% | 15.5% |
| Hate recall, all 504 rows | 87.3% | 87.7% | 75.4% | 72.6% |

Read the two rows together. The live model finds more of the hateful probe comments (87.3% against
72.6% for the XLM-R finalist), but it does so by flagging 45% to 80% of the normal ones too, so on
these hard rows it flags almost everything. The XLM-R finalist misses more hate and flags far fewer
normal comments; neither is good enough on these rows (macro-F1 0.62 and 0.73 over all 504).

## Reported mistakes

Sentences people typed on the demo and reported as wrong. They are scored before and after each
model change and the threshold is never chosen on them. **They are a regression check, not a test
of generalising:** four of the eight are word for word in the synthetic training rows of v3-syn and
v3-syn-nohx, labelled normal, and a fifth is there with "h" for "hai". The three "mast hai re"
sentences are not in the training rows. `ml/tests/test_reported_sentences.py` checks this table:

| Reported sentence | In the synthetic training rows |
|---|---|
| you killed it man | yes |
| damn this beat is sick | yes |
| gay couple looks so happy together | yes |
| teri acting ne to aag laga di | yes |
| mera kutta bahut pyara hai | no, but "mera kutta bahut pyara h" is |
| tumhari kahani to mast hai re | no |
| teri kahani to mast hai re | no |
| mast hai re | no |

"teri kahani to mast hai re" was also written into the synthetic seed s0005; the v3 build drops all
four rows of that seed from training (they stay in the review batch, whose order must not change).
The other four sentences were not dropped. This does not touch the test scores: no row of the
validation or test files is among the synthetic rows.

Scores of the v2 model on the first three reports:

| Sentence | Reported | v2 served model, threshold 0.375 | v2 served model, threshold 0.575 |
|---|---|---|---|
| tumhari kahani to mast hai re | flagged | 0.385, flagged | 0.385, not flagged |
| teri kahani to mast hai re | flagged | 0.804, flagged | 0.804, flagged |
| mast hai re | flagged | 0.99 | 0.99 |

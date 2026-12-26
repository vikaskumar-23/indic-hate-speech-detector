# Data sources

Raw files live in this folder but are never committed. `uv run python -m indic_hate_ml.download`
downloads the public Hindi sources at pinned revisions and checks the SHA-256 of every file listed
below. The four original CSVs came with the earlier version of this project; copy them here first.

The project's binary label is **1 = hateful or offensive, 0 = neither**. Sources define their
positive class differently (hate, offensive, abusive, profane), and the union of those definitions
is what the model learns. The sections below give each source's own definition and how it is mapped.

| File | Language | Rows | Origin | Licence | How it was verified |
|---|---|---|---|---|---|
| `english.csv` | English | 15,000 | Mody et al. 2023 curated dataset | CC BY 4.0 | Row match against the published file |
| `hindi.csv` | Hindi | 9,767 | Merge of HateCheckHIn, CONSTRAINT-2021 and unknown rows | Mixed / unknown | Row match + label review; **v1 only** |
| `marathi.csv` | Marathi | 30,000 | L3Cube-MahaHate 2-class, train split | CC BY-NC-SA 4.0 | Row match against the published file |
| `bangla.csv` | Bengali | 30,000 | Romim et al. 2021 | CC BY-NC 4.0 | Row match against the published file |
| `constraint2021/*.json` | Hindi | 8,180 | CONSTRAINT-2021 hostile posts, via QCRI LlamaLens-Hindi | Authors: research purposes only, no named licence; republished as CC BY-NC-SA 4.0 | Pinned revision + SHA-256 |
| `macd/hindi_*.csv` | Hindi | 33,639 | MACD Hindi | CC BY-NC-SA 4.0 | Pinned commit + SHA-256 |
| `hatecheckhin/*.csv` | Hindi | 4,754 | HateCheckHIn functional tests | MIT | Used only to audit `hindi.csv`, never for training |

Several licences are non-commercial (NC), some are also share-alike (SA), and the CONSTRAINT-2021
authors allow research use only, so the trained models and the app are for research and
non-commercial use. This project publishes its model weights under CC BY-NC-SA 4.0 for that reason.
The CONSTRAINT-2021 authors do not state terms for models trained on their data.

## English: `english.csv`

- **Origin.** A balanced 7,500 / 7,500 sample of the *Curated hate speech dataset* by Devansh Mody,
  YiDong Huang and Thiago Eustaquio Alves de Oliveira (Data in Brief 46, 2023,
  doi:10.1016/j.dib.2022.108832; data at Mendeley, doi:10.17632/9sxpkmm8xn.1, also on Kaggle as
  "Hate Speech Detection curated Dataset", CC BY 4.0). It aggregates 18 earlier public datasets and
  is preprocessed: lower-case, punctuation and digits removed.
- **Verification.** 14,987 of the 15,000 rows appear (ignoring case and spacing) in the two files
  of the Kaggle release: all 7,500 label-0 rows and 1,696 label-1 rows in the 440,906-row file, and
  the other hate rows in the augmented, balanced 726,119-row file. 13 hate rows match neither. A
  near-duplicate check (character n-gram cosine >= 0.9) found only 30 English test rows close to a
  training row, so augmentation leakage is small.
- **Licence.** CC BY 4.0 is the compilers' licence for the whole collection. The terms of the 18
  datasets inside it were not checked one by one.
- **Label.** Hateful (1) vs non-hateful (0), as defined by each underlying dataset. Kept as is.
- **Label check.** The author, with friends, checked all 14,992 English comments. No training
  label was changed because of that check.

## Marathi: `marathi.csv`

- **Origin.** L3Cube-MahaHate (Velankar, Patil, Gore, Salunke and Joshi, TRAC 2022,
  arXiv:2203.13778), the 2-class version, `hate_bin_train.xlsx` from
  github.com/l3cube-pune/MarathiNLP. Tweets. CC BY-NC-SA 4.0, research use only.
- **Verification.** 29,840 of the file's 29,875 distinct texts match the published train split
  exactly (the rest differ in whitespace). MahaHate's own validation and test splits are not used.
- **Label.** `HOF` (hate, offensive or profane, merged from the 4-class HATE / OFFN / PRFN labels)
  maps to 1; `NOT` maps to 0.

## Bengali: `bangla.csv`

- **Origin.** *Hate Speech detection in the Bengali language: A dataset and its baseline evaluation*
  (Romim, Ahmed, Talukder and Islam, 2021, arXiv:2012.09686), released on Kaggle as
  `naurosromim/bengali-hate-speech-dataset` under CC BY-NC 4.0: 30,000 YouTube and Facebook comments,
  10,000 hate. Each comment was labelled three times by crowd annotators (majority vote).
- **Verification.** All 30,000 texts appear in the published Kaggle file.
- **Label.** `hate` = 1. In practice many positives are slurs and abuse rather than attacks on a
  group, which fits the project's hate-or-offensive label.

## Hindi, original file: `hindi.csv` (used only for the "before" model, data version v1)

The old Hindi file is the reason Hindi F1 was 0.58. `uv run python -m indic_hate_ml.audit score`
reproduces every number below (`ml/reports/data/hindi_audit.json`).

- **3,689 rows are HateCheckHIn test cases** (Das, Saha, Mathew and Mukherjee, LREC 2022,
  github.com/hate-alert/hatecheckhin, MIT). HateCheckHIn is a functional *test suite* built from
  templates, not training data. **1,023 of these rows (27.7%) carry the opposite of the suite's own
  gold label.**
- **2,642 rows are CONSTRAINT-2021 posts** whose labels are statistically unrelated to the official
  annotations: 43.6% of officially non-hostile posts and 43.7% of officially hate/offensive posts are
  labelled 1. Fake-news posts were also counted as hate.
- **3,436 rows have no traceable origin.**
- **Label review.** 200 random rows (seed 13) checked against the project's label definition in an
  AI first pass. The author then checked 50 of them, with that pass's label preselected, and agreed
  with all 50. The first pass found **80 wrong (40%, 95% CI 33-47%)**, 37% when the 21 genuinely
  borderline rows are excluded. Errors ran in both directions (43 false hate labels, 37 missed
  ones). Judgements are in
  `ml/data/audit/hindi_v1_judgements.csv` (row positions and text hashes only).

Because the labels could not be repaired row by row, the Hindi data was rebuilt from the original
releases (data version v2).

## Hindi, rebuilt (data version v2)

### CONSTRAINT-2021 hostile posts: `constraint2021/{train,dev,test}.json`

- **Origin.** *Hostility Detection Dataset in Hindi* (Bhardwaj, Akhtar, Ekbal, Das and Chakraborty,
  2020, arXiv:2011.03588), released for the CONSTRAINT-2021 shared task through CodaLab. The authors'
  repository (github.com/mohit19014/Hindi-Hostility-Detection-CONSTRAINT-2021) names no licence and
  says "By downloading you agree to use the datasets for research purposes only". The CodaLab terms
  (competition 26654) say "You agree not to redistribute the data except for the purpose of
  non-commercial and academic-research". The copy used here is QCRI's republication in
  LlamaLens-Hindi (huggingface.co/datasets/QCRI/LlamaLens-Hindi, revision `f5a1ded6`), which keeps
  the original multi-label tags; QCRI labelled that copy CC BY-NC-SA 4.0. 8,180 Twitter, Facebook
  and WhatsApp posts.
- **Label.** Each post has a set of tags from fake, hate, offensive, defamation and non-hostile.
  - Any set containing `hate` or `offensive` maps to 1.
  - `non-hostile` maps to 0.
  - Sets with only `fake` and/or `defamation` are **dropped**: misinformation is not hate or offence,
    and calling it hateful was one of the old file's errors.

### MACD Hindi: `macd/hindi_{train,val,test}.csv`

- **Origin.** *Multilingual Abusive Comment Detection at Scale for Indic Languages* (Gupta et al.,
  NeurIPS 2022 Datasets and Benchmarks), github.com/ShareChatAI/MACD at commit `41cba9bd`. ShareChat
  comments in native script, each labelled by two annotators with disagreements resolved by an
  expert. The paper's datasheet licenses the data under CC BY-NC-SA 4.0 for research use.
- **Label.** In the files, 0 = abusive and 1 = non-abusive; this is inverted to the project's
  convention (abusive = 1).

### Audit of the rebuilt data

100 random rebuilt rows, same assisted first-pass review: **10 wrong (10%, 95% CI 6-17%)**, 6% excluding 12 borderline
rows. All 10 errors are over-flagging (for example joking or political comments marked abusive).
Judgements are in `ml/data/audit/hindi_v2_judgements.csv`.

## Sources considered and not used

- **HASOC 2019-2021 Hindi**: needs registration to download; skipped.
- **HateCheckHIn** as training data: it is a template-based test suite; random splits would leak
  templates between train and test, and its definition of hate (protected groups only; profanity
  counts as non-hateful) conflicts with the other sources.
- **LlamaLens "Offensive_Speech_Detection"**: Hindi typed in Latin letters; the project's Hindi test
  set is native script.

# Glossary

Domain terms used in the code, the interface and the docs. Implementation details live elsewhere.

| Term | Meaning |
|---|---|
| **Comment** | One piece of user text to score, typed on the "Check comments" page or read from a YouTube video. |
| **Hateful or offensive** | The positive label (`hate` in code and the API): hateful, offensive, abusive or profane content aimed at a person or group, as defined by the source datasets. |
| **Not hate** | The negative label (`not_hate`). |
| **Hate score** | The model's probability that a comment is hateful or offensive (`hate_probability`). |
| **Threshold** | The hate score at or above which a comment is flagged. Chosen on validation data. XLM-R v3 has two: 0.25 for comments in English letters and 0.60 for all others. |
| **Flagged** | A comment whose hate score reaches the threshold. |
| **Confidence** | The probability of the label shown (the hate score for `hate`, one minus it for `not_hate`). |
| **Script** | The writing system of a comment: Latin, Devanagari, Bengali or Other. Not the language. |
| **Language** | English (`en`), Hindi (`hi`), Marathi (`mr`) or Bengali (`bn`): the language a dataset row is labelled with. |
| **Scan** | Fetching up to 500 top-level comments of one YouTube video and scoring them. |
| **Source** | The public dataset a row comes from (for example `mahahate_2class`, `macd`). |
| **Data version** | `v1`: the four original files. `v2`: Hindi rebuilt from official sources. `v3`: v2 plus romanised and English data (`docs/data-v3.md`). |
| **Arm** | One variant of the v3 training data, compared with the others on validation (for example `v3-syn`). |
| **Split** | `train`, `val` (validation) or `test`. |
| **Match key** | A text reduced to lower-case letters and vowel signs, equal for copies of the same comment. |
| **Near-duplicate** | A held-out comment very similar (character n-gram cosine of 0.9 or more) to a training comment. |
| **Run** | One trained or evaluated model on one data version, named `model-version` (for example `muril-v2`). |
| **Primary model** | `primary_model` in `ml/reports/metrics.json`: MuRIL v2, the model the v1/v2 reports and the metric gate are about. |
| **Default model** | The model the site uses until a visitor picks another: XLM-R v3 (run `e-xlmr-v3synnohx-s2`). |
| **Baseline** | A model the primary model is compared with: TF-IDF + logistic regression, XLM-R, CNERG. |
| **Macro-F1** | The mean of the F1 scores of the two labels. |
| **Label audit** | Checking a random sample of labels against the label definition to measure how many are wrong. |
| **Serving bundle** | The files the app needs: the ONNX model, the tokenizer and `model_meta.json`. |
| **Parity** | How closely the compressed model reproduces the original model's decisions. |
| **Model card** | The page and document that report what the model is for, how well it works per language and its limits. |
| **Metric gate** | The CI check that fails when a new report's scores drop. |

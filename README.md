# Indic Hate Speech Detector

[![CI](https://github.com/vikaskumar-23/indic-hate-speech-detector/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/vikaskumar-23/indic-hate-speech-detector/actions/workflows/ci.yml)

A fine-tuned XLM-RoBERTa model that finds hateful and offensive comments in English, Hindi, Marathi
and Bengali, including Hindi typed in English letters. The web app checks a single comment or up to
500 comments of a YouTube video, and lists the likeliest problems first for a person to review.

**[Live demo](https://indic-hate-speech-detector.vercel.app)** ·
[Model on Hugging Face](https://huggingface.co/vbpanda/indic-hate-speech-xlmr-v3-onnx) ·
[Model card](docs/model-card.md)

![Example comments with their hate scores, the likeliest problems first](docs/images/check-comments.png)

## Key results

| What was measured | Result |
|---|---|
| Macro-F1 on 11,281 test comments in four languages | **0.83 to 0.91**, depending on the language |
| Hindi and Urdu typed in English letters | macro-F1 **0.73 → 0.90**, normal comments wrongly flagged **28.8% → 7.6%** |
| Hindi after rebuilding a mislabelled dataset | MuRIL macro-F1 **0.48 → 0.88** |
| MuRIL compressed to 8-bit ONNX | **3.8x smaller** (950 → 250 MB) with no loss in macro-F1 |

## Features

- Checks one comment and shows the answer, the hate score, the decision threshold and the script.
- Scans a YouTube video: fetches up to 500 top comments, scores them and sorts them. Comments are not
  stored in a database.
- Offers two models: XLM-RoBERTa (the default) and MuRIL.
- Has a "How good is it?" page with the accuracy per language, the baselines and the confusion matrix.

## Tech stack

| Area | Tools |
|---|---|
| Machine learning | PyTorch, Hugging Face Transformers, scikit-learn, MLflow, ONNX Runtime |
| Backend | Python 3.12, FastAPI, Pydantic, YouTube Data API |
| Frontend | React 19, TypeScript, Vite, Tailwind CSS, Recharts |
| Testing and delivery | pytest, Docker, GitHub Actions, Hugging Face Hub, Vercel |

## How it works

```mermaid
flowchart LR
  subgraph Training
    D[("Public datasets")] --> P["Clean, remove duplicates,<br/>split"]
    P --> T["Fine-tune<br/>XLM-RoBERTa, MuRIL"]
    T --> E["Evaluate, choose<br/>the threshold"]
    E --> X["Export to<br/>8-bit ONNX"]
  end
  X --> H[("Hugging Face Hub")]
  subgraph Serving
    UI["React app"] --> API["FastAPI"]
    API --> M["ONNX Runtime"]
    API --> YT["YouTube Data API"]
  end
  H --> M
```

- **One cleaning function** is shared by training and serving, so the model sees the same kind of
  text in both.
- **No leakage between the splits.** The split comes from a hash of the cleaned text, so copies of a
  comment never end up in both training and test data.
- **Thresholds are chosen on validation data only**, never on the test set.
- **A metric gate in CI** blocks a new model whose test F1 drops.

More detail: [docs/architecture.md](docs/architecture.md).

## Evaluation

Macro-F1 on held-out test comments. XLM-RoBERTa and MuRIL are the 8-bit versions that the site runs.

| Test comments | Rows | XLM-RoBERTa (default) | MuRIL | TF-IDF + logistic regression | Published abusive-speech MuRIL, not retrained |
|---|---|---|---|---|---|
| English | 1,514 | **0.828** | 0.817 | 0.761 | 0.690 |
| Hindi | 3,851 | 0.876 | **0.880** | 0.860 | 0.809 |
| Marathi | 2,960 | 0.904 | **0.909** | 0.888 | 0.824 |
| Bengali | 2,956 | 0.908 | 0.899 | 0.894 | **0.918** |
| Hindi/Urdu in English letters | 4,697 | **0.903** | 0.733 | not tested | not tested |

XLM-RoBERTa is the default because it is far better on Hindi and Urdu typed in English letters, which
MuRIL never saw enough of in training. The gain comes from the added training data as well as the
different model.

**Fixing the Hindi data.** An earlier version scored only 0.58 F1 on Hindi. The cause was the
dataset: it mixed in test templates and posts whose labels did not match their official ones. I
rebuilt it from the original releases, which raised MuRIL from 0.483 to 0.880 on the same test
comments.

**Compression.** 8-bit ONNX made MuRIL 3.8 times smaller and kept its macro-F1 (0.884 before, 0.886
after). It was not faster on my laptop's CPU; the gain is in size.

The reports and internal docs call these two models XLM-R v3 and MuRIL v2. All tables, including
hate precision and recall, are in the [model card](docs/model-card.md).

![Accuracy by language on the site](docs/images/how-good-is-it.png)

## Run it locally

You need [uv](https://docs.astral.sh/uv/) and Node.js.

1. Download `model.onnx`, `tokenizer.json` and `model_meta.json` from the
   [model page](https://huggingface.co/vbpanda/indic-hate-speech-xlmr-v3-onnx) into
   `ml/artifacts/serving/`.
2. For YouTube scans, put a `YOUTUBE_API_KEY` in `.env`.
3. Start the API, then the web app in a second terminal:

```bash
uv sync --all-packages
uv run uvicorn app.main:create_app --factory --port 8102
```

```bash
cd web && npm ci && npm run dev             # http://localhost:5182
```

To repeat the training and evaluation (needs a GPU), follow [docs/development.md](docs/development.md).

## Project structure

```
packages/indic-text/   text cleaning and script detection, shared by training and serving
ml/                    data pipeline, training, evaluation, ONNX export
ml/reports/            committed results; the model card's tables are generated from these
api/                   FastAPI service
web/                   React frontend
deploy/                Vercel and Docker deployment
dgx/                   SLURM scripts for training on a GPU server
docs/                  architecture, decisions, development, API, model card
```

## Documentation

- [Model card](docs/model-card.md): training data, all results and known weaknesses
- [Architecture](docs/architecture.md): components and the path of a YouTube scan
- [Decisions](docs/decisions.md): each technical choice, the alternatives and the evidence
- [Data sources](ml/data/raw/SOURCES.md): origin, licence and labels of every dataset
- [Development](docs/development.md) and [API](docs/api.md)

## Limitations

- It helps human moderators prioritise. It should not remove comments on its own.
- XLM-RoBERTa misses about a fifth of hateful English comments (19.9% on the test set).
- Sarcasm, reclaimed slurs, dialects and comments that only sound harsh are weak spots.
- Marathi typed in English letters is untested, because I found no dataset with a clear licence.
- "Hate" here covers what the source datasets call hateful, offensive, abusive or profane.

## License

Code: [MIT](LICENSE). Model weights: CC BY-NC-SA 4.0, for research and non-commercial use only, because
of the licences of the training data ([details](ml/data/raw/SOURCES.md)).

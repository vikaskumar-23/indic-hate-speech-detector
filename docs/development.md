# Development

## Prerequisites

- [uv](https://docs.astral.sh/uv/) (installs Python 3.12 for the project)
- Node.js 20 or newer
- For training only: an NVIDIA GPU with 6 GB or more and a recent driver (the lockfile pins the
  CUDA 13.0 build of PyTorch)

## Setup

```bash
uv sync --all-packages --all-extras   # everything, including GPU training dependencies
# or, without PyTorch (tests, API, data preparation):
uv sync --all-packages
cd web && npm ci
```

Copy `.env.example` to `.env` and fill in `YOUTUBE_API_KEY` to use the YouTube scanner locally.

## Reproduce the results

Every number in the README and the Model card comes from these commands. Steps marked GPU take the
shared-GPU lock (`../.gpu.lock.d`, override with `GPU_LOCK_DIR`).

```bash
uv run python -m indic_hate_ml.download                 # fetch + verify raw files (copy the 4 original CSVs first)
uv run python -m indic_hate_ml.prepare_data --version v1
uv run python -m indic_hate_ml.prepare_data --version v2
uv run python -m indic_hate_ml.audit score              # Hindi provenance + label-review report
uv run python -m indic_hate_ml.baseline_tfidf --data v1
uv run python -m indic_hate_ml.baseline_tfidf --data v2
uv run python -m indic_hate_ml.train --model muril --data v1     # GPU, about 1 hour
uv run python -m indic_hate_ml.train --model muril --data v2     # GPU, about 1.5 hours
uv run python -m indic_hate_ml.train --model xlmr --data v2      # GPU, about 1.5 hours
uv run python -m indic_hate_ml.eval_cnerg --data v2              # GPU, under a minute
uv run python -m indic_hate_ml.evaluate                 # -> ml/reports/metrics.json + figures
uv run python -m indic_hate_ml.export_onnx --run muril-v2   # -> ml/reports/parity.json + serving bundle
```

Training runs are logged to MLflow. Browse them with:

```bash
uv run mlflow ui --backend-store-uri sqlite:///ml/mlruns/mlflow.db --port 5002
```

## Run the app locally

```bash
# API on port 8102 (uses ml/artifacts/serving/ and ml/reports/ by default)
uv run uvicorn app.main:create_app --factory --port 8102
# Web app on port 5182, proxying /api to the API
cd web && npm run dev
```

Open http://localhost:5182. API docs are at http://localhost:8102/docs.

## Tests and checks

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest                    # text cleaning, data pipeline, metrics, metric gate, API
cd web && npm run lint && npm run format:check && npm test && npm run build
```

The API tests replace the model with a stub through FastAPI dependency overrides and replace
YouTube with `httpx.MockTransport` serving responses in the documented API format
(`api/tests/fixtures/`), so they need neither the model nor network access.

CI (`.github/workflows/ci.yml`) runs the same checks, the metric gate
(`python -m indic_hate_ml.metric_gate`, which compares `ml/reports/metrics.json` with the version on
the base branch and fails if macro-F1 or any language's F1 drops by more than 0.01), and builds and
smoke-tests the Docker image without the model.

## Deploy

```bash
uv run python scripts/deploy_hf.py --secrets-file ../.secrets.env
```

This uploads the serving bundle and reports to a public Hugging Face model repo, creates or updates
the Docker Space, sets the `MODEL_REPO` variable and the `YOUTUBE_API_KEY` secret through the Hub
API, and uploads only the serving code. The Space builds the image from the root `Dockerfile`.

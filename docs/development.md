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

The hosted demo runs on Vercel's free Hobby plan as one Python function: the FastAPI app serves
the API and the built React app, exactly as in the Docker image. The Vercel project lives in
`deploy/vercel/` (set it as the project's Root Directory):

- `pyproject.toml` lists the serving dependencies (pinned to the workspace lockfile) and points
  Vercel at `server:app`.
- `build.py` runs after the dependencies are installed. It copies `api/app`, the `indic_text`
  package and the four reports the API serves, builds `web/`, and downloads the model files from
  the Hub at the commit in `MODEL_REVISION` (`deploy/fetch_model.py`).
- `server.py` creates the app with paths next to itself.

Project environment variables: `MODEL_REPO` and `MODEL_REVISION` (plain, needed at build time) and
`YOUTUBE_API_KEY` (encrypted, server-side only; the web bundle never sees it). `COMMENTS_PER_DAY`
caps scanning to protect the plan's CPU time (see `ml/reports/scan_cost.json` for the cost per
scan).

To assemble and inspect the bundle locally without downloading the model:

```bash
cd deploy/vercel
LOCAL_MODEL_DIR=../../ml/artifacts/serving python build.py
uv run --project ../.. uvicorn server:app --port 8102
```

The scan limits are in memory (`api/app/scan_limits.py`). Each function instance keeps its own
counts, and counts reset when an instance is recycled, so they bound usage per instance, not
globally. They stop casual overuse; they are not a hard guarantee.

The model repo is uploaded with `scripts/deploy_hf.py`, which also contains the original Docker
Space deployment. Hugging Face now asks for a paid plan to run Docker Spaces; see decision 13 in
`decisions.md`.

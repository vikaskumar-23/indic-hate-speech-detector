# Development

## Prerequisites

- [uv](https://docs.astral.sh/uv/) (installs Python 3.12 for the project)
- Node.js 24
- For training, evaluation over datasets and export: the college DGX through SLURM (`dgx/`); the
  lockfile pins the CUDA 13.0 build of PyTorch. The laptop only edits, runs git, lint and tests.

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
# on the DGX (dgx/setup.sh once, then SLURM jobs; about 10 minutes per run on an A100)
sbatch --gres=gpu:1 dgx/train_grid.sbatch dgx/runs/<run list>.txt
srun --gres=gpu:1 --time=00:30:00 env HF_HUB_DISABLE_XET=1 uv run --no-sync python -m indic_hate_ml.eval_cnerg --data v2
bash dgx/fetch_results.sh                               # predictions back to the laptop (Git Bash)
uv run python -m indic_hate_ml.evaluate                 # -> ml/reports/metrics.json + figures
uv run python -m indic_hate_ml.export_onnx --run muril-v2   # on the DGX -> parity.json + serving bundle
```

Data v3 and its experiments (all choices on validation, rules in `select_next.py`,
`pronoun_arm.py` and `nohx_arm.py`; see `docs/data-v3.md` and decisions 14 to 16):

```bash
uv run python -m indic_hate_ml.review_set               # frozen probe and romanised test sets
uv run python -m indic_hate_ml.prepare_v3               # v3, then --arm v3-rom / v3-syn / ...
uv run python -m indic_hate_ml.restore_text             # full review files from ml/data/v3/labels
# on the DGX, after the runs in dgx/runs/ that each step needs:
uv run --no-sync python -m indic_hate_ml.select_next arms       # -> v3/arm_decision.json; then settings, finalists
uv run --no-sync python -m indic_hate_ml.select_next rom-weights-verdict  # -> v3/rom_weights_decision.json
uv run --no-sync python -m indic_hate_ml.score_probes <bundle>  # -> v3/probe_sets_cleaned.json
```

The chained DGX jobs (`dgx/train_grid.sbatch` with `PRE_STEP`, `dgx/finalize.sbatch`) choose the
data arm, the settings and the finalists, export them and run the go-live check.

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
smoke-tests the Docker image without the model. The gate covers MuRIL v2 only, the `primary_model`
of that file. The site's default, XLM-R v3-syn-nohx, was checked once by the go-live rule instead
(`ml/reports/v3/golive_nohx.json`, decision 18; `latin_cutoff.json` for
the cut-offs used now), so CI does not notice a change in its report.

## Deploy

The hosted demo runs on Vercel's free Hobby plan as one Python function: the FastAPI app serves
the API and the built React app, exactly as in the Docker image. The Vercel project lives in
`deploy/vercel/` (set it as the project's Root Directory):

- `pyproject.toml` lists the serving dependencies (pinned to the workspace lockfile) and points
  Vercel at `server:app`.
- `build.py` runs after the dependencies are installed. It copies `api/app`, the `indic_text`
  package and the reports the API serves, and builds `web/`.
- `server.py` creates the app with paths next to itself. The model is not in the bundle: the function
  downloads it from the Hub into `/tmp` when it starts (`deploy/fetch_model.py`).

Project environment variables: `MODELS`, a JSON list of the models offered, the default first, each
with the full Hub commit of its files (format in `api.md`); `MODEL_REPO` and `MODEL_REVISION`, the
single model served when `MODELS` is missing (without `MODELS`, the build stops unless both are
set); and `YOUTUBE_API_KEY` (encrypted, server-side only; the web bundle never sees it). `COMMENTS_PER_DAY`
caps scanning to protect the plan's CPU time (see `ml/reports/scan_cost.json` for the cost per
scan).

To assemble and inspect the bundle locally without downloading the model:

```bash
cd deploy/vercel
LOCAL_MODEL_DIR=../../ml/artifacts/serving python build.py
uv run --project ../.. uvicorn server:app --port 8102
```

The scan limits are in memory (`api/app/scan_limits.py`). A scan reserves the comments it asks for
and gives back those it did not score, so a wrong link costs nothing from the daily comments cap.
Calls to YouTube are counted too, one unit each and at most 6 per scan, against the 10,000 units a
day that YouTube allows (`YOUTUBE_UNITS_PER_DAY`). Those are not given back when a scan fails,
because YouTube has already charged them. Each function instance keeps its own counts, and counts
reset when an instance is recycled, so they bound usage per instance, not globally. They stop casual
overuse; they are not a hard guarantee.

Text checks (`/api/predict`) have no limit in the code. One request can hold 100 comments, about 13
seconds of CPU time, so a loop could use up the month and pause the site. A rule in the Vercel
dashboard (project > Firewall) limits them: path `/api/predict`, 40 requests per 10 minutes per IP
address. The free plan includes one such rule. It was tested on the live site on 27 December 2026.
The page tells the visitor to wait when the rule answers 429.

The MuRIL v2 repo is uploaded with `scripts/deploy_hf.py` and the XLM-R v3 one with
`scripts/publish_bundle.py`; its `--card-only` option updates only the page.

# Architecture

The project has an offline half (data, training, evaluation, export; the v2 models were trained on a
laptop GPU, the v3 models on a GPU server through SLURM) and an online half (the FastAPI app serving
the API and the React build: one Vercel Python function when hosted, one Docker container locally).
They meet at two places: the model bundle on the Hugging Face Hub and the JSON reports committed to
this repository.

```mermaid
flowchart TB
  subgraph Offline["Offline: laptop GPU (v2), GPU server (v3)"]
    RAW[("Raw sources<br/>en, hi, mr, bn")]
    PREP["prepare_data.py<br/>clean_text, dedupe, hash split"]
    AUDIT["audit.py<br/>Hindi label audit"]
    TFIDF["baseline_tfidf.py"]
    TRAIN["train.py<br/>MuRIL / XLM-R"]
    CNERG["eval_cnerg.py<br/>published model"]
    PRED[("Predictions<br/>val + test P(hate)")]
    EVAL["evaluate.py<br/>threshold on val, test metrics"]
    EXP["export_onnx.py<br/>ONNX + INT8, parity"]
    MLF[("MLflow<br/>local SQLite")]
    REP[("ml/reports/*.json<br/>committed")]
    RAW --> PREP --> TFIDF & TRAIN & CNERG --> PRED --> EVAL --> REP
    RAW --> AUDIT --> REP
    TFIDF & TRAIN --> MLF
    EVAL --> EXP --> REP
  end
  HUB[("Hugging Face Hub<br/>model.onnx, tokenizer.json, model_meta.json")]
  EXP --> HUB
  subgraph Online["Online: one Vercel Python function (or the Docker image locally)"]
    UI["React app<br/>Check comments, How good is it?"]
    API["FastAPI"]
    ORT["ONNX Runtime<br/>INT8 model"]
    YT["YouTube Data API v3"]
    UI -->|/api/*| API
    API --> ORT
    API --> YT
  end
  HUB -->|downloaded at start, pinned revision| ORT
  REP -->|copied at build| API
  CI["GitHub Actions<br/>lint, tests, metric gate, Docker build"] -.checks.-> REP
```

## Packages

The Python code is one [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/) with
three members, so the serving image installs only what serving needs.

| Package | Path | Depends on | Role |
|---|---|---|---|
| `indic-text` | `packages/indic-text` | nothing | `clean_text`, `match_key`, `detect_script`. The one cleaning function used by both training and serving. |
| `indic-hate-ml` | `ml/` | `indic-text`, pandas, scikit-learn; `[train]` extra: PyTorch, Transformers, MLflow, ONNX | Data preparation, audit, baselines, training, evaluation, export, metric gate. |
| `indic-hate-api` | `api/` | `indic-text`, FastAPI, ONNX Runtime, tokenizers, httpx | The web service. No PyTorch, no pandas. |

The React app in `web/` is a separate npm project. It talks to the backend only through the typed
client in `web/src/api/`, whose base URL comes from `VITE_API_BASE_URL` (empty in production, where
FastAPI serves the built app from the same origin).

## Data flow inside the ML pipeline

1. `download.py` fetches the public Hindi sources at pinned revisions and checks the SHA-256 of
   every raw file.
2. `prepare_data.py` loads a data version (`v1` = the original four CSVs, `v2` = Hindi rebuilt from
   the original releases), applies `clean_text`, drops rows with no letters, removes duplicate
   groups (dropping groups whose copies disagree on the label), and assigns each row to train, val
   or test from a salted SHA-1 of its match key. Every copy of a text therefore lands in the same
   split, and a text gets the same split in every version.
3. Each model script writes P(hate) for the validation and test rows (`predictions.py` defines the
   contract). A v1 model also scores the v2 test split, which the Hindi before/after comparison needs.
4. `evaluate.py` writes every v1 and v2 number (`ml/reports/metrics.json`): it tunes one threshold per model on its
   validation split, then reports test metrics overall and by language, source and script.
5. `export_onnx.py` exports MuRIL v2, quantizes it, measures parity and latency, and writes the
   serving bundle.
6. The v3 models have their own steps: `select_next.py` and `nohx_arm.py` choose on validation,
   `finalize_v3.py` exports the finalists, and `golive_check.py` and `latin_cutoff.py` score the
   8-bit models. Their reports are in `ml/reports/v3/`.

## Request flow: scanning a YouTube video

```mermaid
sequenceDiagram
  participant U as User
  participant W as React app
  participant A as FastAPI
  participant C as Scan cache
  participant Y as YouTube Data API
  participant M as ONNX model
  U->>W: paste a video link
  W->>A: POST /api/youtube {url, max_comments}
  A->>A: extract and validate the 11-character video id
  A->>C: recent scan of this video?
  alt cached (10 minutes)
    C-->>A: stored response
  else not cached
    A->>Y: videos.list (title, 1 unit)
    loop up to 5 pages of 100
      A->>Y: commentThreads.list (pageToken)
      Y-->>A: comments + nextPageToken
    end
    A->>A: clean_text and detect_script for each comment
    A->>M: batches of 10, shortest first
    M-->>A: P(hate)
    A->>A: apply the cut-off for its script, build the summary
    A->>C: store
  end
  A-->>W: {summary, comments: [text, label, confidence, script]}
  W-->>U: counts + list to filter, likeliest problems first
```

YouTube errors (invalid link, video not found, comments disabled, quota exhausted, timeouts, missing
key) become `{"error": {"code", "message"}}` responses with a matching HTTP status; the UI shows
the message plus a hint.

The YouTube API's developer policies ask for a link to YouTube's terms and an open privacy page. The
line under the scan form and `/privacy` (`web/src/pages/PrivacyPage.tsx`) cover both. That page
states what the server keeps: a scan result in memory, reused for 10 minutes and removed when a later scan
is saved, the visitor's address in memory for the scan limit, and a log line with the video id and
counts. Change the page when one of these changes.

ONNX Runtime 1.32 reports its use to Microsoft unless it is told not to: facts about the machine, the
model file and the run times, not the comments (its own `Privacy.md`). `api/app/__init__.py` sets
`ORT_DISABLE_TELEMETRY=1` before the library loads, so the API sends none of this however it is
started. `api/tests/test_telemetry.py` checks the order.

## Pages

The API also serves the built website. Any path that is not an API route or a file answers with
`index.html`, for `GET` and for `HEAD`: link checkers and uptime monitors send `HEAD`, and a refusal
makes a working site look dead to them.

Both pages keep room for what is still loading (the models, the example answers, the reports), so
nothing moves under the reader when it arrives. A page opened from a link starts at its top.

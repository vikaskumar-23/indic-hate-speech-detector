# API

FastAPI also serves interactive docs at `/docs` and the OpenAPI schema at `/openapi.json`.

All errors share one shape:

```json
{ "error": { "code": "COMMENTS_DISABLED", "message": "Comments are turned off for this video." } }
```

| Code | HTTP | When |
|---|---|---|
| `INVALID_REQUEST` | 422 | The body fails validation (for example more than 100 texts) |
| `INVALID_URL` | 400 | Not a YouTube video link |
| `VIDEO_NOT_FOUND` | 404 | No public video with that id |
| `COMMENTS_DISABLED` | 422 | The video has comments turned off |
| `QUOTA_EXCEEDED` | 429 | The YouTube API daily quota is used up (by YouTube's answer or the server's own count), or the scan asks for more comments than the server's daily cap has left |
| `YOUTUBE_NOT_CONFIGURED` | 503 | The server's YouTube API key is missing or invalid |
| `UPSTREAM_TIMEOUT` | 504 | YouTube did not answer within 10 s |
| `UPSTREAM_ERROR` | 502 | Any other YouTube failure |
| `MODEL_UNAVAILABLE` | 503 | The server has no model bundle, or the chosen model could not be downloaded (two tries) |
| `SERVER_BUSY` | 503 | No inference slot came free within 30 s, or the 200 s for one request ran out, before anything was scored |
| `RATE_LIMITED` | 429 | Too many video scans from one address in a few minutes |
| `NOT_FOUND` | 404 | No API endpoint at this address |
| `UNKNOWN_MODEL` | 400 | `?model=` names no model on this server |
| `MODEL_BUSY` | 503 | After 30 s, another request still used the loaded model or a model was still loading |

Every answer carries `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
`Content-Security-Policy: frame-ancestors 'none'` and
`Referrer-Policy: strict-origin-when-cross-origin`, so no other site can show the page in a frame.

## `GET /health`

```json
{ "status": "ok", "model_version": "muril-v2-int8-1a2b3c4d" }
```

It also answers `HEAD`, which uptime monitors send. `status` is `degraded` and `model_version` is `null` when no model is loaded.

## `POST /api/predict`

Request: `{"texts": ["...", "..."]}`, 1 to 100 texts of up to 5,000 characters each.

```json
{
  "results": [
    {
      "text": "तू एकदम मूर्ख आहेस",
      "label": "hate",
      "confidence": 0.93,
      "hate_probability": 0.93,
      "threshold": 0.41,
      "script": "Devanagari"
    }
  ],
  "model_version": "muril-v2-int8-1a2b3c4d",
  "threshold": 0.41
}
```

- Each text is cleaned with the same `clean_text` used in training before it is scored.
- `label` is `hate` when `hate_probability` is at least the comment's own `threshold`, chosen on
  validation data. XLM-R v3 uses 0.25 for comments in English letters and 0.604 for all others
  (decision 20); MuRIL v2 uses one cut-off. The `threshold` next to `model_version` is the model's
  main one.
- `confidence` is the probability of the predicted label (`hate_probability` or `1 - hate_probability`).
- A text with no letters is not scored: `label` is `no_text`, and `confidence`, `hate_probability`
  and `threshold` are `null`.
- `script` is `Latin`, `Devanagari`, `Bengali` or `Other`, from Unicode ranges. It is the script, not
  the language: Hindi and Marathi share Devanagari.

## `POST /api/youtube`

Request: `{"url": "https://youtu.be/dQw4w9WgXcQ", "max_comments": 500}` (`max_comments` 1 to 500,
default 500). Accepts `watch?v=`, `youtu.be/`, `shorts/`, `embed/` and `live/` links and bare ids.

```json
{
  "video_id": "dQw4w9WgXcQ",
  "title": "…",
  "summary": {
    "total": 500,
    "no_text_count": 12,
    "hate_count": 40,
    "hate_pct": 8.2,
    "by_script": { "Latin": 431, "Devanagari": 60, "Other": 9 },
    "fetch_ms": 2100,
    "inference_ms": 1400
  },
  "comments": [{ "text": "…", "label": "not_hate", "confidence": 0.98, "hate_probability": 0.02, "threshold": 0.41, "script": "Latin" }],
  "model_version": "muril-v2-int8-1a2b3c4d",
  "threshold": 0.41,
  "stopped_early": false,
  "cached": false
}
```

`no_text_count` counts the comments with no letters; `hate_pct` is the share of the others.

Top-level comments are fetched by relevance, 100 per page (one quota unit each, plus one unit for
the title). Results for the same video and limit are cached for 10 minutes (`cached: true`).

`stopped_early: true` means that the time budget ran out or the server was too busy to go on; the
answer then holds the comments scored so far. Two batches of 10 texts are scored at a time, and
whoever asks first goes first, so a text check waits for a running batch, not for a whole scan.

## `GET /api/examples`

The example comments of the "Check comments" page, scored by the loaded model on the first request
and reused after that: `results`, `model_version` and `threshold` as in `/api/predict`, and `note`,
which says that they were written for this demo.

## `GET /api/model-card`

Returns the committed reports the "How good is it?" page renders:

```json
{ "metrics": { … }, "parity": { … }, "split_report": { … }, "hindi_audit": { … } }
```

Each key is `null` if its report is missing. The files are `ml/reports/metrics.json`,
`ml/reports/parity.json`, `ml/reports/data/split_report_v2.json` and
`ml/reports/data/hindi_audit.json`.

## `GET /api/models` and choosing a model

Lists the models this server offers, the default first, and their scores on the same held-out
comments when the go-live reports in `ml/reports/v3/` are bundled (each 8-bit model at the cut-offs
it is served with):

```json
{"models": [{"id": "xlmr-v3", "label": "XLM-R v3", "version": "e-xlmr-v3synnohx-s2-int8-d2d1ee87",
             "default": true, "loaded": true},
            {"id": "muril-v2", "label": "MuRIL v2", "version": "muril-v2-int8-38e951f0",
             "default": false, "loaded": false}],
 "scores": {"muril-v2-int8-38e951f0": {"threshold": 0.5751,
            "v2_test_en": {"rows": 1514, "macro_f1": 0.8169, "hate_recall": 0.7804,
                           "normal_flagged_pct": 14.55}}}}
```

`POST /api/predict`, `POST /api/youtube` and `GET /api/examples` take an optional `?model=<id>`;
without it the default model answers, and an unknown id gives `UNKNOWN_MODEL` (400). The models come
from the `MODELS` setting (a JSON list of `{id, label, version}` plus either `dir`, a local bundle,
or `repo` and `revision` on the Hub). At most `MAX_LOADED_MODELS` (default 1) stay loaded: on Vercel
choosing another model replaces the loaded one: `/tmp` is limited and a bundle is 250 to 290 MB.
A model is replaced only when no request is still using it, because a running scan would keep it in
memory next to the new one (peaks of about 0.95 and 1.23 GB for 500 comments, in a 2 GB function).
A request for a model that is not loaded waits up to 30 s for its turn and then answers `MODEL_BUSY`
(503); requests for a loaded model go ahead meanwhile.
Without `MODELS` the server serves the single bundle in `MODEL_DIR`, as before.

# API

FastAPI also serves interactive docs at `/docs` and the OpenAPI schema at `/openapi.json`.

All errors share one shape:

```json
{ "error": { "code": "COMMENTS_DISABLED", "message": "Comments are turned off for this video." } }
```

| Code | HTTP | When |
|---|---|---|
| `INVALID_REQUEST` | 422 | Body fails validation (for example more than 100 texts) |
| `INVALID_URL` | 400 | Not a YouTube video link |
| `VIDEO_NOT_FOUND` | 404 | No public video with that id |
| `COMMENTS_DISABLED` | 422 | The video has comments turned off |
| `QUOTA_EXCEEDED` | 429 | The YouTube API daily quota is used up |
| `YOUTUBE_NOT_CONFIGURED` | 503 | The server's YouTube API key is missing or invalid |
| `UPSTREAM_TIMEOUT` | 504 | YouTube did not answer within 10 s |
| `UPSTREAM_ERROR` | 502 | Any other YouTube failure |
| `MODEL_UNAVAILABLE` | 503 | The server started without a model bundle |

## `GET /health`

```json
{ "status": "ok", "model_version": "muril-v2-int8-1a2b3c4d" }
```

`status` is `degraded` and `model_version` is `null` when no model is loaded.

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
      "script": "Devanagari"
    }
  ],
  "model_version": "muril-v2-int8-1a2b3c4d",
  "threshold": 0.41
}
```

- Each text is cleaned with the same `clean_text` used in training before it is scored.
- `label` is `hate` when `hate_probability >= threshold` (tuned on validation data).
- `confidence` is the probability of the predicted label (`hate_probability` or `1 - hate_probability`).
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
    "hate_count": 41,
    "hate_pct": 8.2,
    "by_script": { "Latin": 431, "Devanagari": 60, "Other": 9 },
    "fetch_ms": 2100,
    "inference_ms": 1400
  },
  "comments": [{ "text": "…", "label": "not_hate", "confidence": 0.98, "hate_probability": 0.02, "script": "Latin" }],
  "model_version": "muril-v2-int8-1a2b3c4d",
  "threshold": 0.41,
  "cached": false
}
```

Top-level comments are fetched by relevance, 100 per page (one quota unit each, plus one unit for
the title). Results for the same video and limit are cached for 10 minutes (`cached: true`).

## `GET /api/model-card`

Returns the committed reports the Model card page renders:

```json
{ "metrics": { … }, "parity": { … }, "split_report": { … }, "hindi_audit": { … } }
```

Each key is `null` if its report is missing. The files are `ml/reports/metrics.json`,
`ml/reports/parity.json`, `ml/reports/data/split_report_v2.json` and
`ml/reports/data/hindi_audit.json`.

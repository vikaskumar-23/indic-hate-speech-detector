"""Errors the UI turns into readable messages. Every error response has the shape
``{"error": {"code": ..., "message": ...}}``."""

from typing import Literal

ErrorCode = Literal[
    "INVALID_REQUEST",
    "INVALID_URL",
    "VIDEO_NOT_FOUND",
    "COMMENTS_DISABLED",
    "QUOTA_EXCEEDED",
    "YOUTUBE_NOT_CONFIGURED",
    "UPSTREAM_TIMEOUT",
    "UPSTREAM_ERROR",
    "MODEL_UNAVAILABLE",
    "SERVER_BUSY",
    "RATE_LIMITED",
    "NOT_FOUND",
    "UNKNOWN_MODEL",
    "MODEL_BUSY",
]

_DETAILS: dict[str, tuple[int, str]] = {
    "INVALID_REQUEST": (422, "The request is not valid."),
    "INVALID_URL": (400, "That does not look like a YouTube video link."),
    "VIDEO_NOT_FOUND": (404, "No public YouTube video was found for that link."),
    "COMMENTS_DISABLED": (422, "Comments are turned off for this video."),
    "QUOTA_EXCEEDED": (429, "The daily YouTube API quota is used up. Try again tomorrow."),
    "YOUTUBE_NOT_CONFIGURED": (
        503,
        "YouTube scanning is switched off on this server: it has no working YouTube API key.",
    ),
    "UPSTREAM_TIMEOUT": (504, "YouTube took too long to answer. Try again."),
    "UPSTREAM_ERROR": (502, "YouTube returned an unexpected error. Try again."),
    "MODEL_UNAVAILABLE": (503, "The model is not loaded on the server."),
    "SERVER_BUSY": (503, "The server is busy with other requests. Try again in a moment."),
    "RATE_LIMITED": (429, "Too many video scans from your network. Try again in a few minutes."),
    "NOT_FOUND": (404, "There is no API endpoint at this address."),
    "UNKNOWN_MODEL": (400, "There is no model with that name on this server."),
    "MODEL_BUSY": (
        503,
        "The model is busy: another scan uses it or it is loading. Try again soon.",
    ),
}


class ApiError(Exception):
    def __init__(self, code: ErrorCode, message: str | None = None) -> None:
        self.code = code
        self.status_code, default = _DETAILS[code]
        self.message = message or default
        super().__init__(self.message)

    def body(self) -> dict:
        return {"error": {"code": self.code, "message": self.message}}

"""Errors the UI turns into readable messages. Every error response has the shape
``{"error": {"code": ..., "message": ...}}``."""

from typing import Literal

ErrorCode = Literal[
    "INVALID_REQUEST",
    "MODEL_UNAVAILABLE",
    "SERVER_BUSY",
    "NOT_FOUND",
]

_DETAILS: dict[str, tuple[int, str]] = {
    "INVALID_REQUEST": (422, "The request is not valid."),
    "MODEL_UNAVAILABLE": (503, "The model is not loaded on the server."),
    "SERVER_BUSY": (503, "The server is busy with other requests. Try again in a moment."),
    "NOT_FOUND": (404, "There is no API endpoint at this address."),
}


class ApiError(Exception):
    def __init__(self, code: ErrorCode, message: str | None = None) -> None:
        self.code = code
        self.status_code, default = _DETAILS[code]
        self.message = message or default
        super().__init__(self.message)

    def body(self) -> dict:
        return {"error": {"code": self.code, "message": self.message}}

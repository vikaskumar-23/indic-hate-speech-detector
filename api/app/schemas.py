from typing import Annotated, Literal

from indic_text import Script
from pydantic import BaseModel, Field, StringConstraints

Label = Literal["hate", "not_hate"]
CommentText = Annotated[str, StringConstraints(max_length=5000)]


class Prediction(BaseModel):
    text: str
    label: Label
    confidence: float = Field(description="Probability of the predicted label.")
    hate_probability: float
    script: Script


class PredictRequest(BaseModel):
    texts: list[CommentText] = Field(min_length=1, max_length=100)


class PredictResponse(BaseModel):
    results: list[Prediction]
    model_version: str
    threshold: float


class YouTubeRequest(BaseModel):
    url: str = Field(min_length=1, max_length=500)
    max_comments: int = Field(default=500, ge=1, le=500)


class ScanSummary(BaseModel):
    total: int
    hate_count: int
    hate_pct: float
    by_script: dict[Script, int]
    fetch_ms: int
    inference_ms: int


class YouTubeResponse(BaseModel):
    video_id: str
    title: str
    summary: ScanSummary
    comments: list[Prediction]
    model_version: str
    threshold: float
    cached: bool = False


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_version: str | None

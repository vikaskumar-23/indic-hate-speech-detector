from typing import Annotated, Literal

from indic_text import Script
from pydantic import BaseModel, Field, StringConstraints

# "hate" means hateful OR offensive (the training label); "no_text" means nothing to judge.
Label = Literal["hate", "not_hate", "no_text"]
CommentText = Annotated[str, StringConstraints(max_length=5000)]


class Prediction(BaseModel):
    text: str
    label: Label
    confidence: float | None = Field(
        description="Probability of the predicted label; null when there was nothing to judge."
    )
    hate_probability: float | None
    threshold: float | None = Field(
        description="The cut-off this comment was judged by; it can depend on the script."
    )
    script: Script


class PredictRequest(BaseModel):
    texts: list[CommentText] = Field(min_length=1, max_length=100)


class PredictResponse(BaseModel):
    results: list[Prediction]
    model_version: str
    threshold: float = Field(description="The model's own cut-off; each comment has the one used.")


class YouTubeRequest(BaseModel):
    url: str = Field(min_length=1, max_length=500)
    max_comments: int = Field(default=500, ge=1, le=500)


class ScanSummary(BaseModel):
    total: int
    no_text_count: int = Field(0, description="Comments with no letters (emoji, links, digits).")
    hate_count: int
    hate_pct: float = Field(description="Share of the scored comments (total - no_text_count).")
    by_script: dict[Script, int]
    fetch_ms: int
    inference_ms: int


class YouTubeResponse(BaseModel):
    video_id: str
    title: str
    summary: ScanSummary
    comments: list[Prediction]
    model_version: str
    threshold: float = Field(description="The model's own cut-off; each comment has the one used.")
    stopped_early: bool = Field(
        False, description="Scoring stopped at the time budget; only the first comments are here."
    )
    cached: bool = False


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_version: str | None

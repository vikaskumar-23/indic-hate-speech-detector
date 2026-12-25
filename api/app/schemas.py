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
    script: Script


class PredictRequest(BaseModel):
    texts: list[CommentText] = Field(min_length=1, max_length=100)


class PredictResponse(BaseModel):
    results: list[Prediction]
    model_version: str
    threshold: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_version: str | None

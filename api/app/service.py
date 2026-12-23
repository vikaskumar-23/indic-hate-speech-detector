"""Turning raw comments into predictions, shared by the predict and YouTube routes."""

import time
from collections import Counter
from collections.abc import Sequence

from indic_text import clean_text, detect_script

from app.model import Classifier
from app.schemas import Prediction, ScanSummary, YouTubeResponse
from app.youtube import VideoComments


def classify(texts: Sequence[str], classifier: Classifier) -> list[Prediction]:
    """Clean with the same function used in training, score, then apply the
    validation-tuned threshold."""
    cleaned = [clean_text(text) for text in texts]
    probs = classifier.predict_proba(cleaned) if cleaned else []
    results = []
    for text, clean, prob in zip(texts, cleaned, probs, strict=True):
        is_hate = prob >= classifier.threshold
        results.append(
            Prediction(
                text=text,
                label="hate" if is_hate else "not_hate",
                confidence=round(prob if is_hate else 1 - prob, 4),
                hate_probability=round(prob, 4),
                script=detect_script(clean),
            )
        )
    return results


def scan_response(video: VideoComments, classifier: Classifier, fetch_ms: int) -> YouTubeResponse:
    started = time.perf_counter()
    predictions = classify(video.comments, classifier)
    inference_ms = round((time.perf_counter() - started) * 1000)
    hate_count = sum(p.label == "hate" for p in predictions)
    total = len(predictions)
    return YouTubeResponse(
        video_id=video.video_id,
        title=video.title,
        summary=ScanSummary(
            total=total,
            hate_count=hate_count,
            hate_pct=round(100 * hate_count / total, 1) if total else 0.0,
            by_script=dict(Counter(p.script for p in predictions)),
            fetch_ms=fetch_ms,
            inference_ms=inference_ms,
        ),
        comments=predictions,
        model_version=classifier.version,
        threshold=classifier.threshold,
    )

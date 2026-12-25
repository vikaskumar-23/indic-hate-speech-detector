"""Helpers shared by the API tests: a stub model."""

from collections.abc import Sequence


class StubClassifier:
    """Scores a text as hateful when it contains the word "hate"."""

    version = "stub-1"
    threshold = 0.4

    def predict_proba(self, texts: Sequence[str]) -> list[float]:
        return [0.9 if "hate" in text.lower() else 0.1 for text in texts]

"""The reported sentences are a regression list, not unseen data: some are in the training rows.
docs/data-v3.md must name every one that is."""

import re
from pathlib import Path

from indic_hate_ml.sources import load_synthetic
from indic_text import match_key

ROOT = Path(__file__).resolve().parents[2]


def test_the_docs_name_every_reported_sentence_that_is_in_the_training_rows() -> None:
    rows = load_synthetic(
        ROOT / "ml/data/synthetic/synthetic_v1.csv",
        ROOT / "ml/data/v3/labels/review_answers_labels-1.csv",
    )
    trained = {match_key(text) for text in rows["raw"]}
    section = (ROOT / "docs/data-v3.md").read_text("utf-8").split("## Reported mistakes")[1]
    documented = dict(re.findall(r"^\| ([^|]+?) \| (yes|no)\b", section, re.MULTILINE))

    assert len(documented) == 8
    assert documented == {s: "yes" if match_key(s) in trained else "no" for s in documented}
    assert sum(answer == "yes" for answer in documented.values()) == 4

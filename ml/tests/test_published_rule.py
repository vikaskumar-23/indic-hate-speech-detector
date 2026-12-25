"""The threshold rule is stated in the reports the site serves; it must be the code's own text."""

import json

import pytest
from indic_hate_ml.metrics import THRESHOLD_RULE
from indic_hate_ml.paths import REPORTS_DIR


@pytest.mark.parametrize("report", ["metrics.json", "parity.json"])
def test_committed_reports_state_the_rule_the_code_applies(report: str) -> None:
    path = REPORTS_DIR / report
    if not path.exists():
        pytest.skip(f"{report} not generated")
    assert json.loads(path.read_text("utf-8"))["threshold_rule"] == THRESHOLD_RULE

import pandas as pd
import pytest
from indic_hate_ml import audit


@pytest.fixture
def pool(tmp_path, monkeypatch):
    raw = pd.DataFrame(
        {"raw": [f"comment {i}" for i in range(80)], "label": [i % 2 for i in range(80)]}
    )
    judged = pd.DataFrame(
        {
            "row": range(80),
            "text_sha1": raw["raw"].map(audit.text_sha1),
            "my_label": [1] * 80,
            "reason": "hate",
            "borderline": 0,
        }
    )
    (tmp_path / "audit").mkdir()
    judged.to_csv(tmp_path / "audit" / "hindi_v1_judgements.csv", index=False)
    monkeypatch.setattr(audit, "AUDIT_DIR", tmp_path / "audit")
    monkeypatch.setattr(audit, "ARTIFACTS_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(audit, "hindi_pool", lambda version: raw.assign(source="v1"))
    return tmp_path


def test_wilson_interval_brackets_the_observed_rate():
    low, high = audit.wilson_interval(80, 200)
    assert low < 0.4 < high
    assert audit.wilson_interval(0, 0) == (0.0, 0.0)


def test_recheck_sheet_has_the_first_pass_label_preselected_and_saved_answers_have_no_text(pool):
    sheet = pd.read_csv(audit.recheck_sheet())
    assert len(sheet) == audit.RECHECK_ROWS
    assert set(sheet["proposed_label"]) == {"hateful"}
    # the page leaves reviewer_label blank on screens never confirmed
    download = sheet.assign(reviewer_label=["normal"] * 10 + ["hateful"] * 38 + ["unsure", ""])
    download.to_csv(pool / "download.csv", index=False)
    saved = pd.read_csv(audit.save_recheck(pool / "download.csv"))
    assert list(saved.columns) == ["row", "text_sha1", "reviewer_label"]
    summary = audit.score_recheck()
    assert summary["n"] == 48  # the unsure and the blank row are left out
    assert summary["unsure_or_blank"] == 2
    assert summary["disagrees_with_first_pass"] == 10

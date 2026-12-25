import json

import pytest

finalize_v3 = pytest.importorskip("indic_hate_ml.finalize_v3")  # needs the train extra


def test_a_finished_finalist_is_reused_not_scored_again(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(finalize_v3, "CHAIN_DIR", tmp_path)
    monkeypatch.setattr(finalize_v3, "finalist", lambda run: calls.append(run) or {"run": run})
    assert finalize_v3.finalist_once("muril", "c-muril-x") == {"run": "c-muril-x"}
    assert finalize_v3.finalist_once("muril", "c-muril-x") == {"run": "c-muril-x"}
    assert calls == ["c-muril-x"]
    assert json.loads((tmp_path / "finalist_muril.json").read_text()) == {"run": "c-muril-x"}

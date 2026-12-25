import pandas as pd
import pytest
from indic_hate_ml import restore_text


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    labels = tmp_path / "labels"
    labels.mkdir()
    monkeypatch.setattr(restore_text, "V3_DIR", tmp_path)
    monkeypatch.setattr(restore_text, "LABELS_DIR", labels)
    monkeypatch.setattr(restore_text, "FILES", ("x.csv",))
    monkeypatch.setattr(restore_text, "text_by_id", lambda: {"a": "first", "b": "second"})
    return tmp_path, labels


def test_strip_then_restore_gives_back_the_same_rows(dirs):
    v3, _ = dirs
    full = pd.DataFrame({"id": ["a", "b"], "text": ["first", "second"], "label": ["1", "0"]})
    full.to_csv(v3 / "x.csv", index=False)
    restore_text.strip()
    (v3 / "x.csv").unlink()
    restore_text.restore()
    assert pd.read_csv(v3 / "x.csv", dtype=str).equals(full)


def test_restore_refuses_ids_it_cannot_find(dirs):
    _, labels = dirs
    pd.DataFrame({"id": ["a", "zz"], "label": ["1", "0"]}).to_csv(labels / "x.csv", index=False)
    with pytest.raises(SystemExit, match="1 ids not found"):
        restore_text.restore()

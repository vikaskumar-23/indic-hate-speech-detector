import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "publish_bundle.py"
spec = importlib.util.spec_from_file_location("publish_bundle", SCRIPT)
publish_bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publish_bundle)

META = {
    "version": "v",
    "threshold": 0.6,
    "max_len": 128,
    "pad_id": 0,
    "pad_token": "[PAD]",
    "labels": ["normal", "hate_or_offensive"],
}


def bundle(tmp_path: Path, meta: dict, extra: str | None = None) -> Path:
    for name in ("model.onnx", "tokenizer.json"):
        (tmp_path / name).write_text("x")
    (tmp_path / "model_meta.json").write_text(json.dumps(meta))
    if extra:
        (tmp_path / extra).write_text("text,label")
    return tmp_path


def test_a_clean_bundle_passes(tmp_path):
    assert publish_bundle.check_bundle(bundle(tmp_path, META))["version"] == "v"


def test_a_bundle_with_data_rows_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        publish_bundle.check_bundle(bundle(tmp_path, META, extra="test.csv"))


def test_metadata_with_a_path_or_extra_key_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        publish_bundle.check_bundle(bundle(tmp_path, {**META, "version": "/home/x/run"}))
    with pytest.raises(SystemExit):
        publish_bundle.check_bundle(bundle(tmp_path, {**META, "source": "a"}))


def card_text() -> str:
    path = Path(__file__).resolve().parents[1] / "reports" / "v3" / "latin_cutoff.json"
    card = publish_bundle.model_card(META, json.loads(path.read_text("utf-8")), "xlmr", "base")
    return " ".join(card.split())


def test_the_card_states_both_cutoffs_the_missed_rule_and_the_english_recall():
    text = card_text()
    assert "0.25 for comments mostly in English letters" in text
    assert "found: 78.0% by the previous default, 80.1% by this model" in text
    assert "0.0105 below the previous default" in text
    assert "it missed the rule" in text
    assert "| 28.8% | 7.6% |" in text
    assert "checked all 14,992 English comments" in text


def test_the_card_quotes_the_constraint_terms_and_names_no_licence_for_them():
    text = card_text()
    assert "you agree to use the datasets for research purposes only" in text
    assert (
        "not to redistribute the data except for the purpose of non-commercial and "
        "academic-research" in text
    )
    assert "Its authors give no licence" in text
    assert "do not state terms for models trained on the data" in text
    assert "For research and non-commercial use only" in text
    assert "terms of the 18 datasets inside it were not checked one by one" in text

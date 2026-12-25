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

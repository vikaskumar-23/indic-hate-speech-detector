from pathlib import Path

import pytest
from app.errors import ApiError
from app.registry import ModelEntry, ModelRegistry


class Fake:
    def __init__(self, folder: Path) -> None:
        self.version = folder.name
        self.threshold = 0.5

    def predict_proba(self, texts):
        return [0.1 for _ in texts]


def entries(tmp_path: Path) -> list[ModelEntry]:
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
    return [
        ModelEntry(id="a", label="Model A", version="a", dir=tmp_path / "a"),
        ModelEntry(id="b", label="Model B", version="b", dir=tmp_path / "b"),
    ]


def test_the_first_model_is_the_default_and_unknown_ids_are_refused(tmp_path: Path) -> None:
    registry = ModelRegistry(entries(tmp_path), load=Fake)
    assert registry.get(None).version == "a"
    assert registry.get("b").version == "b"
    with pytest.raises(ApiError) as error:
        registry.get("c")
    assert error.value.code == "UNKNOWN_MODEL"


def test_only_max_loaded_models_stay_in_memory(tmp_path: Path) -> None:
    loads = []
    registry = ModelRegistry(entries(tmp_path), load=lambda d: loads.append(d.name) or Fake(d))
    registry.get("a")
    registry.get("b")
    registry.get("a")
    assert loads == ["a", "b", "a"]  # one at a time: switching back loads again
    assert [m["loaded"] for m in registry.describe()] == [True, False]


def test_a_hub_model_is_downloaded_once_into_the_cache(tmp_path: Path) -> None:
    fetched = []

    def fetch(repo: str, revision: str, target: Path) -> None:
        fetched.append((repo, revision))
        target.mkdir(parents=True)

    hub = ModelEntry(id="h", label="Hub model", version="h1", repo="me/model", revision="abc")
    registry = ModelRegistry([hub], load=Fake, fetch=fetch, cache_dir=tmp_path / "cache")
    assert registry.get("h").version == "h"
    assert fetched == [("me/model", "abc")]


def test_predict_uses_the_chosen_model_and_lists_the_choices(
    settings, tmp_path, monkeypatch
) -> None:
    from app import main
    from fastapi.testclient import TestClient

    monkeypatch.setattr(main, "OnnxClassifier", lambda folder, threads=0: Fake(folder))
    for name in ("live", "v3"):
        (tmp_path / name).mkdir()
    chosen = settings.model_copy(
        update={
            "models": [
                {
                    "id": "live",
                    "label": "MuRIL v2",
                    "version": "live",
                    "dir": str(tmp_path / "live"),
                },
                {"id": "v3", "label": "MuRIL v3", "version": "v3", "dir": str(tmp_path / "v3")},
            ]
        }
    )
    with TestClient(main.create_app(chosen)) as client:
        assert client.post("/api/predict", json={"texts": ["hi"]}).json()["model_version"] == "live"
        assert (
            client.post("/api/predict?model=v3", json={"texts": ["hi"]}).json()["model_version"]
            == "v3"
        )
        assert (
            client.post("/api/predict?model=x", json={"texts": ["hi"]}).json()["error"]["code"]
            == "UNKNOWN_MODEL"
        )
        listed = client.get("/api/models").json()["models"]
    assert [(m["id"], m["default"]) for m in listed] == [("live", True), ("v3", False)]


def test_an_interrupted_download_is_retried_next_time(tmp_path: Path) -> None:
    calls = []

    def fetch(repo: str, revision: str, target: Path) -> None:
        target.mkdir(parents=True, exist_ok=True)  # the real fetch creates the folder first
        (target / "model.onnx.partial").write_text("half")
        calls.append(target)
        if len(calls) == 1:
            raise TimeoutError("connection dropped")

    hub = ModelEntry(id="h", label="Hub model", version="h1", repo="me/model", revision="abc")
    registry = ModelRegistry([hub], load=Fake, fetch=fetch, cache_dir=tmp_path / "cache")
    with pytest.raises(TimeoutError):
        registry.get("h")
    assert not (tmp_path / "cache" / "h").exists()  # nothing half-downloaded is left behind
    assert registry.get("h").version == "h"
    assert len(calls) == 2


def test_scores_come_from_every_go_live_report(settings, tmp_path: Path) -> None:
    import json

    from app import main
    from fastapi.testclient import TestClient

    def side(version: str) -> dict:
        return {"version": version, "threshold": 0.6, "groups": {"romanised": {"rows": 1}}}

    (tmp_path / "v3").mkdir()
    for name, finalist in (("golive_check.json", "v3syn"), ("golive_nohx.json", "nohx")):
        report = {"live": side("live"), "finalists": {"xlmr": side(finalist)}}
        (tmp_path / "v3" / name).write_text(json.dumps(report), "utf-8")
    with TestClient(main.create_app(settings.model_copy(update={"reports_dir": tmp_path}))) as c:
        assert sorted(c.get("/api/models").json()["scores"]) == ["live", "nohx", "v3syn"]

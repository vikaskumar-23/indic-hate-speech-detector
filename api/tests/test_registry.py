import weakref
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


def test_the_old_model_is_freed_before_the_new_one_loads(tmp_path: Path) -> None:
    alive, seen = weakref.WeakSet(), []

    def load(folder: Path) -> Fake:
        seen.append(len(alive))  # models still in memory when the next one starts to load
        model = Fake(folder)
        alive.add(model)
        return model

    registry = ModelRegistry(entries(tmp_path), load=load)
    for model_id in ("a", "b", "a"):
        registry.get(model_id)
    assert seen == [0, 0, 0]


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
    with pytest.raises(ApiError) as error:
        registry.get("h")
    assert error.value.code == "MODEL_UNAVAILABLE"
    assert not (tmp_path / "cache" / "h").exists()  # nothing half-downloaded is left behind
    assert registry.get("h").version == "h"
    assert len(calls) == 2


def test_a_download_cut_off_by_a_killed_process_is_not_used(tmp_path: Path) -> None:
    class Killed(BaseException):
        """The process dies: no clean-up code runs."""

    def fetch(repo: str, revision: str, target: Path) -> None:
        target.mkdir(parents=True)
        (target / "model.onnx").write_text("whole")
        if not killed:
            killed.append(True)
            raise Killed
        (target / "model_meta.json").write_text("{}")

    def load(folder: Path) -> Fake:
        assert (folder / "model_meta.json").exists()
        return Fake(folder)

    killed, cache = [], tmp_path / "cache"
    hub = ModelEntry(id="h", label="Hub model", version="h1", repo="me/model", revision="abc")
    first = ModelRegistry([hub], load=load, fetch=fetch, cache_dir=cache)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("app.registry.shutil.rmtree", lambda *args, **kwargs: None)
        with pytest.raises(Killed):
            first.get("h")
    # a new process on the same disk: it downloads again and leaves one folder
    assert ModelRegistry([hub], load=load, fetch=fetch, cache_dir=cache).get("h").version == "h"
    assert [folder.name for folder in cache.iterdir()] == ["h"]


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

    # the report made after a cut-off changed replaces the older scores of the same model
    newer = {"live": side("live"), "finalists": {"xlmr": side("nohx") | {"threshold": 0.7}}}
    (tmp_path / "v3" / "latin_cutoff.json").write_text(json.dumps(newer), "utf-8")
    with TestClient(main.create_app(settings.model_copy(update={"reports_dir": tmp_path}))) as c:
        assert c.get("/api/models").json()["scores"]["nohx"]["threshold"] == 0.7


def test_a_switch_waits_until_the_loaded_model_is_free(tmp_path: Path) -> None:
    import threading

    loads = []
    registry = ModelRegistry(entries(tmp_path), load=lambda f: loads.append(f.name) or Fake(f))
    got_b = threading.Event()

    def switch() -> None:
        with registry.using("b"):
            got_b.set()

    with registry.using("a"):
        switcher = threading.Thread(target=switch)
        switcher.start()
        assert not got_b.wait(0.3)  # B is not loaded while a scan still uses A
        with registry.using("a") as again:  # the loaded model is not blocked
            assert again.version == "a"
        assert loads == ["a"]
    switcher.join(5)
    assert got_b.is_set()
    assert loads == ["a", "b"]


def test_a_switch_gives_up_with_model_busy(tmp_path: Path) -> None:
    registry = ModelRegistry(entries(tmp_path), load=Fake, wait_seconds=0.2)
    with registry.using("a"), pytest.raises(ApiError) as error:
        registry.get("b")
    assert error.value.code == "MODEL_BUSY"
    assert registry.get("b").version == "b"  # once A is free the switch works


def test_a_scan_that_raises_still_frees_its_model(tmp_path: Path) -> None:
    registry = ModelRegistry(entries(tmp_path), load=Fake, wait_seconds=0.2)
    with pytest.raises(RuntimeError), registry.using("a"):
        raise RuntimeError("scan failed")
    assert registry.get("b").version == "b"


def test_after_a_switch_the_app_keeps_no_old_model_alive(settings, tmp_path, monkeypatch) -> None:
    import gc
    import weakref

    from app import main
    from fastapi.testclient import TestClient

    made = []
    monkeypatch.setattr(
        main, "OnnxClassifier", lambda folder, threads=0: made.append(Fake(folder)) or made[-1]
    )
    for name in ("live", "v3"):
        (tmp_path / name).mkdir()
    models = [{"id": n, "label": n, "version": n, "dir": str(tmp_path / n)} for n in ("live", "v3")]
    with TestClient(main.create_app(settings.model_copy(update={"models": models}))) as client:
        first = weakref.ref(made.pop(0))
        client.post("/api/predict?model=v3", json={"texts": ["hi"]})
        made.clear()
        gc.collect()
        assert first() is None  # only the registry held the default model
        assert client.get("/health").json()["model_version"] == "live"


def _hub_app(settings, tmp_path, monkeypatch, fetch):
    from app import main

    monkeypatch.setattr(main, "OnnxClassifier", lambda folder, threads=0: Fake(folder))
    models = [
        {"id": n, "label": n, "version": n, "repo": "me/" + n, "revision": "abc"}
        for n in ("live", "v3")
    ]
    update = {"models": models, "model_cache_dir": tmp_path / "cache"}
    return main.create_app(settings.model_copy(update=update), fetch=fetch)


def test_a_failed_download_answers_in_the_api_error_shape(settings, tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    broken = True

    def fetch(repo: str, revision: str, target: Path) -> None:
        if broken:
            raise OSError("model.onnx: got 2000 of 5000 bytes")
        target.mkdir(parents=True)

    with TestClient(_hub_app(settings, tmp_path, monkeypatch, fetch)) as client:  # still starts
        assert client.get("/health").json()["status"] == "degraded"
        response = client.post("/api/predict", json={"texts": ["hi"]})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "MODEL_UNAVAILABLE"
        broken = False
        assert client.post("/api/predict", json={"texts": ["hi"]}).status_code == 200
        assert client.get("/health").json() == {"status": "ok", "model_version": "live"}


def test_a_bad_request_does_not_switch_the_loaded_model(settings, tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    fetched = []

    def fetch(repo: str, revision: str, target: Path) -> None:
        fetched.append(repo)
        target.mkdir(parents=True)

    with TestClient(_hub_app(settings, tmp_path, monkeypatch, fetch)) as client:
        bad_link = client.post("/api/youtube?model=v3", json={"url": "https://vimeo.com/1"})
        bad_body = client.post("/api/predict?model=v3", json={"texts": []})
    assert (bad_link.status_code, bad_body.status_code) == (400, 422)
    assert fetched == ["me/live"]


def test_a_slow_load_neither_blocks_the_loaded_model_nor_waits_forever(tmp_path: Path) -> None:
    import threading

    loading, finish = threading.Event(), threading.Event()
    (tmp_path / "c").mkdir()
    models = [*entries(tmp_path), ModelEntry(id="c", label="C", version="c", dir=tmp_path / "c")]
    loads = []

    def load(folder: Path) -> Fake:
        loads.append(folder.name)
        if folder.name == "b":
            loading.set()
            finish.wait(10)
        return Fake(folder)

    registry = ModelRegistry(models, load=load, max_loaded=2, wait_seconds=0.2)
    registry.get("a")
    results: dict[str, str] = {}

    def ask(model_id: str) -> None:
        try:
            results[model_id] = registry.get(model_id).version
        except ApiError as error:
            results[model_id] = error.code

    slow = threading.Thread(target=ask, args=("b",))
    slow.start()
    assert loading.wait(5)
    others = [threading.Thread(target=ask, args=(m,)) for m in ("a", "c")]
    for thread in others:
        thread.start()
    for thread in others:
        thread.join(3)
    during = dict(results)
    finish.set()
    for thread in (slow, *others):
        thread.join(5)
    # A is loaded, so it answers; C may not load next to B and gives up after the limit
    assert during == {"a": "a", "c": "MODEL_BUSY"}
    assert results["b"] == "b"
    assert loads == ["a", "b"]
    assert registry.get("c").version == "c"  # a later try works

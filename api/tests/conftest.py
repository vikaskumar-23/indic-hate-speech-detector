import json
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from app.config import Settings
from app.main import create_app, get_classifier, get_youtube
from fastapi.testclient import TestClient

from tests.support import Handler, StubClassifier, youtube_client


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    # The test app never reads the developer's own .env or MODELS.
    monkeypatch.delenv("MODELS", raising=False)
    reports = tmp_path / "reports"
    (reports / "data").mkdir(parents=True)
    (reports / "metrics.json").write_text(json.dumps({"primary_model": "muril-v2"}))
    return Settings(
        _env_file=None, model_dir=tmp_path / "no-model", reports_dir=reports, web_dist_dir=None
    )


@pytest.fixture
def make_client(settings: Settings) -> Iterator[Callable[[Handler | None], TestClient]]:
    clients: list[TestClient] = []

    def build(handler: Handler | None = None) -> TestClient:
        app = create_app(settings)
        app.dependency_overrides[get_classifier] = StubClassifier
        if handler is not None:
            app.dependency_overrides[get_youtube] = lambda: youtube_client(handler)
        client = TestClient(app)
        clients.append(client)
        return client

    yield build
    for client in clients:
        client.close()

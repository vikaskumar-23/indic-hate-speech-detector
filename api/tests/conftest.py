import json
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from app.config import Settings
from app.main import create_app, get_classifier
from fastapi.testclient import TestClient

from tests.support import StubClassifier


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    reports = tmp_path / "reports"
    (reports / "data").mkdir(parents=True)
    (reports / "metrics.json").write_text(json.dumps({"primary_model": "muril-v2"}))
    return Settings(model_dir=tmp_path / "no-model", reports_dir=reports, web_dist_dir=None)


@pytest.fixture
def make_client(settings: Settings) -> Iterator[Callable[[], TestClient]]:
    clients: list[TestClient] = []

    def build() -> TestClient:
        app = create_app(settings)
        app.dependency_overrides[get_classifier] = StubClassifier
        client = TestClient(app)
        clients.append(client)
        return client

    yield build
    for client in clients:
        client.close()

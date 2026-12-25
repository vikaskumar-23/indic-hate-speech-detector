"""The model download (deploy/fetch_model.py), against a local server that can hang up early."""

import importlib.util
import threading
import urllib.request
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "deploy" / "fetch_model.py"
BODY = b"x" * 5000


@pytest.fixture
def fetch(monkeypatch) -> Callable:
    spec = importlib.util.spec_from_file_location("fetch_model", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.fetch


@pytest.fixture
def hub(monkeypatch) -> Iterator[dict]:
    """Answers every file with BODY; the first `short` answers stop after 2000 bytes."""
    state = {"short": 0, "requests": 0}

    class Hub(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            state["requests"] += 1
            self.send_response(200)
            self.send_header("Content-Length", str(len(BODY)))
            self.end_headers()
            self.wfile.write(BODY[:2000] if state["requests"] <= state["short"] else BODY)

        def log_message(self, *args) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    real = urllib.request.urlopen
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda request, timeout: real(f"http://127.0.0.1:{server.server_port}/", timeout=timeout),
    )
    yield state
    server.shutdown()
    server.server_close()


def test_a_download_cut_short_is_tried_once_more(fetch, hub, tmp_path: Path) -> None:
    hub["short"] = 1
    fetch("me/model", "abc", tmp_path)
    assert {f.name: f.stat().st_size for f in tmp_path.iterdir()} == {
        "model.onnx": 5000,
        "tokenizer.json": 5000,
        "model_meta.json": 5000,
    }
    assert hub["requests"] == 4


def test_a_download_cut_short_twice_fails_and_leaves_no_model(fetch, hub, tmp_path: Path) -> None:
    hub["short"] = 2
    with pytest.raises(OSError, match="2000 of 5000 bytes"):
        fetch("me/model", "abc", tmp_path)
    assert not (tmp_path / "model.onnx").exists()
    assert hub["requests"] == 2

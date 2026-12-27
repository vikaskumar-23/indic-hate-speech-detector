"""The settings check of the Vercel build step (deploy/vercel/build.py)."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "deploy" / "vercel" / "build.py"
SETTINGS = ("LOCAL_MODEL_DIR", "MODELS", "MODEL_REPO", "MODEL_REVISION")


@pytest.mark.parametrize(
    ("env", "missing"),
    [
        ({}, "MODEL_REPO and MODEL_REVISION not set"),
        ({"MODEL_REPO": "me/model"}, "MODEL_REVISION not set"),
        ({"MODEL_REPO": "me/model", "MODEL_REVISION": "abc"}, None),
        ({"MODELS": '[{"id": "a"}]'}, None),
        ({"LOCAL_MODEL_DIR": "bundle"}, None),
    ],
)
def test_the_build_stops_when_no_model_is_set(env, missing, monkeypatch) -> None:
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    spec = importlib.util.spec_from_file_location("vercel_build", SCRIPT)
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    if missing is None:
        build.check_settings()
    else:
        with pytest.raises(SystemExit, match=missing):
            build.check_settings()

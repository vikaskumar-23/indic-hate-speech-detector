"""Vercel entrypoint: the same FastAPI app as the Docker image, with paths next to this file."""

from pathlib import Path

from app.config import Settings
from app.main import create_app

HERE = Path(__file__).resolve().parent

app = create_app(
    Settings(model_dir=HERE / "model", reports_dir=HERE / "reports", web_dist_dir=HERE / "web_dist")
)

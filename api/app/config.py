from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Read from environment variables (or a local ``.env``); see ``.env.example``."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", protected_namespaces=())

    model_dir: Path = REPO_DIR / "ml" / "artifacts" / "serving"
    reports_dir: Path = REPO_DIR / "ml" / "reports"
    web_dist_dir: Path | None = REPO_DIR / "web" / "dist"
    youtube_api_key: str = ""
    cors_origins: list[str] = ["http://localhost:5182"]
    # Models a visitor can choose (JSON list of {id, label, version, and dir or repo + revision});
    # empty means the single bundle in model_dir. The first entry is the default.
    models: list[dict] = []
    model_cache_dir: Path = Path("/tmp/models")
    max_loaded_models: int = 1
    onnx_threads: int = 0
    scan_cache_seconds: int = 600
    scans_per_client: int = 10
    scan_window_seconds: int = 600
    # Daily cap on comments scanned (uncached), shared by all visitors: inference CPU time
    # grows with comments, and some hosts bill CPU time.
    comments_per_day: int = 750_000
    # YouTube's own daily limit for one key; every API call a scan makes costs one unit.
    youtube_units_per_day: int = 10_000
    # A scan stops scoring and answers with what it has before the host's request limit
    # (300 s on Vercel), so a visitor never waits on a request that then times out.
    scan_time_budget_seconds: float = 200.0
    scan_chunk_size: int = 100

from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = ML_DIR.parent
RAW_DIR = ML_DIR / "data" / "raw"
PROCESSED_DIR = ML_DIR / "data" / "processed"
AUDIT_DIR = ML_DIR / "data" / "audit"
ARTIFACTS_DIR = ML_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
SERVING_DIR = ARTIFACTS_DIR / "serving"
REPORTS_DIR = ML_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MLRUNS_DIR = ML_DIR / "mlruns"

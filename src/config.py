import inspect
import json
import os
from pathlib import Path
from sqlalchemy import create_engine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "src"
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
METRICS_PATH = MODELS_DIR / "model_metrics.json"


def _load_dotenv(env_path: Path) -> None:
    """Load simple KEY=VALUE pairs from a local .env file without extra dependencies."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_DATABASE_URL = "postgresql+psycopg2://criciq_user:criciq_pass@localhost:5432/criciq_db"


def get_database_url() -> str:
    env_url = os.getenv("DATABASE_URL", "").strip()
    if env_url:
        return env_url
    try:
        import streamlit as st
        if "DATABASE_URL" in st.secrets:
            return str(st.secrets["DATABASE_URL"]).strip()
    except Exception:
        pass
    return DEFAULT_DATABASE_URL


def get_engine():
    url = get_database_url()
    # Normalize postgres:// URIs (used by some cloud providers) to SQLAlchemy psycopg2 dialect
    if url.startswith("postgres://"):
        url = "postgresql+psycopg2://" + url[len("postgres://"):]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg2://" + url[len("postgresql://"):]
    return create_engine(url, pool_pre_ping=True, pool_recycle=300)


# Canonical mapping consolidating renamed/split IPL stadiums across ETL, ML, and UI
VENUE_ALIAS_MAP = {
    "Feroz Shah Kotla": "Arun Jaitley Stadium",
    "Sardar Patel Stadium": "Narendra Modi Stadium",
    "Punjab Cricket Association Stadium": "IS Bindra Stadium, Mohali",
    "Punjab Cricket Association IS Bindra Stadium": "IS Bindra Stadium, Mohali",
    "Subrata Roy Sahara Stadium": "Maharashtra Cricket Association Stadium",
    "Zayed Cricket Stadium": "Sheikh Zayed Stadium",
}


def canonical_venue(name: str) -> str:
    if not isinstance(name, str):
        return name
    clean = name.strip()
    return VENUE_ALIAS_MAP.get(clean, clean)


def infer_chasing_winner(toss_winner: str, toss_decision: str, winner: str) -> bool:
    """Return True if the chasing team won, using toss winner + decision."""
    dec = str(toss_decision).strip().lower()
    if toss_winner == winner:
        return dec == "field"
    return dec == "bat"


def load_model_metrics() -> dict:
    if not METRICS_PATH.is_file():
        return {}
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save_model_metrics(model_key: str, metrics: dict) -> None:
    data = load_model_metrics()
    data[model_key] = metrics
    METRICS_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def make_logistic_regression(alpha: float = 1.0, **kwargs):
    """Build LogisticRegression compatible with both scikit-learn 1.10+ (alpha) and <=1.9 (C)."""
    from sklearn.linear_model import LogisticRegression
    if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
        return LogisticRegression(alpha=alpha, **kwargs)
    return LogisticRegression(C=1.0 / alpha, **kwargs)

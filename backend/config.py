"""Centralized configuration and logging setup for PredictX."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MANUALS_DIR = DATA_DIR / "manuals"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
EDA_DIR = REPORTS_DIR / "eda"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"

for directory in (DATA_DIR, MANUALS_DIR, MODELS_DIR, REPORTS_DIR, EDA_DIR, VECTORSTORE_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# Database configuration (SQLite for dev, PostgreSQL for production)
DEFAULT_SQLITE_URL = f"sqlite:///{(DATA_DIR / 'predictx.db').as_posix()}"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_SQLITE_URL)

# Dataset & Model artifact paths
DATASET_PATH = DATA_DIR / "industrial_telemetry.csv"
RUL_DATASET_PATH = DATA_DIR / "rul_sequences.csv"
BEST_CLASSIFIER_PATH = MODELS_DIR / "best_classifier.joblib"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
FEATURE_INFO_PATH = MODELS_DIR / "feature_info.json"
LSTM_MODEL_PATH = MODELS_DIR / "lstm_rul.keras"
LSTM_SCALER_PATH = MODELS_DIR / "lstm_scaler.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

# LLM / RAG configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
RAG_SIMILARITY_THRESHOLD = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.22"))

# API settings
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")


def setup_logging(name: str = "predictx", level: int = logging.INFO) -> logging.Logger:
    """Configure and return a structured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    return logger

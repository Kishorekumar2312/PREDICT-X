"""Bootstrap utility to initialize datasets, trained models, RAG index, and DB."""

from __future__ import annotations

from backend.config import (
    BEST_CLASSIFIER_PATH,
    LSTM_MODEL_PATH,
    setup_logging,
)
from backend.data_generator import ensure_datasets_exist
from backend.database import SessionLocal, init_db
from backend.fleet_service import seed_fleet_if_empty
from backend.ml_pipeline import PredictiveMaintenancePipeline
from backend.rul_model import LSTMRemainingUsefulLife
from rag.rag_engine import ManualRAGEngine

logger = setup_logging("predictx.bootstrap")


def bootstrap_system(force_retrain: bool = False) -> dict:
    """Ensure datasets, models, manuals, and initial DB fleet exist."""
    init_db()
    ensure_datasets_exist()

    ml_pipeline = PredictiveMaintenancePipeline()
    if force_retrain or not BEST_CLASSIFIER_PATH.exists():
        logger.info("Training Failure Classification Pipeline...")
        ml_metrics = ml_pipeline.train()
    else:
        ml_pipeline.load_artifacts()
        ml_metrics = ml_pipeline.metrics_summary

    rul_model = LSTMRemainingUsefulLife()
    if force_retrain or not LSTM_MODEL_PATH.exists():
        logger.info("Training LSTM Remaining Useful Life Model...")
        lstm_metrics = rul_model.train(epochs=10)
    else:
        rul_model.load_artifacts()
        lstm_metrics = ml_metrics.get("lstm_metrics", {})

    rag_engine = ManualRAGEngine()
    if not rag_engine.list_manuals():
        rag_engine.ingest_directory()

    db = SessionLocal()
    try:
        seed_fleet_if_empty(db, ml_pipeline, rul_model)
    finally:
        db.close()

    return {
        "ml_metrics": ml_metrics,
        "lstm_metrics": lstm_metrics,
        "manuals": rag_engine.list_manuals(),
    }


if __name__ == "__main__":
    summary = bootstrap_system(force_retrain=True)
    logger.info("Bootstrap completed! Best Classifier: %s", summary["ml_metrics"].get("best_classifier"))

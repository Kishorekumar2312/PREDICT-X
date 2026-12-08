"""FastAPI REST API for PredictX – Industrial Predictive Maintenance System."""

from __future__ import annotations

import json
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from backend.bootstrap import bootstrap_system
from backend.config import (
    BASE_DIR,
    DATA_DIR,
    DATASET_PATH,
    EDA_DIR,
    MANUALS_DIR,
    METRICS_PATH,
    REPORTS_DIR,
    setup_logging,
)
from backend.database import (
    Machine,
    MaintenanceTask,
    ModelRun,
    PredictionRecord,
    SensorReading,
    UploadedManual,
    get_db,
    init_db,
)
from backend.fleet_service import get_fleet_snapshot
from backend.health_engine import HealthScoreEngine
from backend.maintenance_engine import MaintenanceRecommendationEngine
from backend.ml_pipeline import PredictiveMaintenancePipeline
from backend.report_generator import ReportGenerator
from backend.rul_model import LSTMRemainingUsefulLife
from backend.schemas import (
    AskRequest,
    AskResponse,
    FailurePredictionResponse,
    HealthScoreResponse,
    MaintenanceResponse,
    ReportRequest,
    RULInput,
    RULPredictionResponse,
    SensorInput,
    TrainRequest,
    TrainResponse,
)
from rag.rag_engine import ManualRAGEngine

logger = setup_logging("predictx.api")

ml_pipeline = PredictiveMaintenancePipeline()
rul_model = LSTMRemainingUsefulLife()
rag_engine = ManualRAGEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize DB, load or train ML/LSTM models, and index manuals at startup."""
    init_db()
    if not ml_pipeline.load_artifacts() or not rul_model.load_artifacts():
        bootstrap_system(force_retrain=False)
        ml_pipeline.load_artifacts()
        rul_model.load_artifacts()
    if not rag_engine.list_manuals():
        rag_engine.ingest_directory()
    logger.info("PredictX FastAPI backend ready.")
    yield


app = FastAPI(
    title="PredictX – Industrial Predictive Maintenance API",
    description=(
        "Production-ready REST API for Equipment Failure Classification, LSTM Remaining Useful Life (RUL), "
        "Health Scoring, Maintenance Scheduling, Report Exports, and Manual-Grounded RAG AI Assistant."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", tags=["System"])
def health_check() -> Dict[str, Any]:
    """System health check endpoint."""
    return {
        "status": "healthy",
        "classifier_loaded": ml_pipeline.best_model is not None,
        "classifier_name": ml_pipeline.best_model_name,
        "lstm_loaded": rul_model.model is not None,
        "indexed_manuals": rag_engine.list_manuals(),
    }


@app.get("/api/machines", tags=["Fleet"])
def list_machines(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    """Return all monitored machines and their latest telemetry."""
    return get_fleet_snapshot(db)


@app.get("/api/machines/{machine_id}/history", tags=["Fleet"])
def machine_history(machine_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Return historical sensor readings and maintenance tasks for a machine."""
    machine = db.query(Machine).filter(Machine.machine_id == machine_id).first()
    if not machine:
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not found.")

    readings = (
        db.query(SensorReading)
        .filter(SensorReading.machine_id == machine_id)
        .order_by(SensorReading.timestamp.asc())
        .all()
    )
    tasks = (
        db.query(MaintenanceTask)
        .filter(MaintenanceTask.machine_id == machine_id)
        .order_by(MaintenanceTask.created_at.desc())
        .all()
    )
    return {
        "machine": {
            "machine_id": machine.machine_id,
            "name": machine.name,
            "machine_type": machine.machine_type,
            "location": machine.location,
            "status": machine.status,
            "health_score": machine.health_score,
            "failure_probability": machine.failure_probability,
            "rul_days": machine.rul_days,
        },
        "readings": [
            {
                "timestamp": r.timestamp.isoformat() if r.timestamp else "",
                "air_temperature": r.air_temperature,
                "process_temperature": r.process_temperature,
                "rotational_speed": r.rotational_speed,
                "torque": r.torque,
                "tool_wear": r.tool_wear,
                "vibration": r.vibration,
                "pressure": r.pressure,
            }
            for r in readings
        ],
        "maintenance_tasks": [
            {
                "priority": t.priority,
                "issue": t.issue,
                "recommendation": t.recommendation,
                "scheduled_date": t.scheduled_date,
                "estimated_downtime_hours": t.estimated_downtime_hours,
                "status": t.status,
            }
            for t in tasks
        ],
    }


@app.post("/api/dataset/upload", tags=["Dataset & Training"])
async def upload_dataset(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Upload a CSV predictive maintenance dataset for training."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv dataset files are supported.")

    dest_path = DATA_DIR / "uploaded_dataset.csv"
    with dest_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        df = pd.read_csv(dest_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc

    # Copy as active training dataset if it contains target label
    shutil.copy(dest_path, DATASET_PATH)
    return {
        "status": "uploaded",
        "filename": file.filename,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "saved_to": str(DATASET_PATH),
    }


@app.post("/api/models/train", response_model=TrainResponse, tags=["Dataset & Training"])
def train_models(req: TrainRequest, db: Session = Depends(get_db)) -> TrainResponse:
    """Train failure classification models, select the best one, generate EDA charts, and optionally retrain LSTM."""
    try:
        cls_summary = ml_pipeline.train()
        lstm_metrics = cls_summary.get("lstm_metrics", {})
        if req.retrain_lstm:
            lstm_metrics = rul_model.train(epochs=req.epochs)

        best_name = cls_summary["best_classifier"]
        best_stats = cls_summary["models"][best_name]
        run_record = ModelRun(
            best_classifier=best_name,
            accuracy=best_stats["accuracy"],
            precision=best_stats["precision"],
            recall=best_stats["recall"],
            f1_score=best_stats["f1_score"],
            roc_auc=best_stats["roc_auc"],
            lstm_rmse=lstm_metrics.get("rmse", 0.0),
            lstm_mae=lstm_metrics.get("mae", 0.0),
            lstm_r2=lstm_metrics.get("r2_score", 0.0),
        )
        db.add(run_record)
        db.commit()

        return TrainResponse(
            status="completed",
            best_classifier=best_name,
            classification_metrics=cls_summary,
            lstm_metrics=lstm_metrics,
            eda_charts=cls_summary.get("eda_charts", []),
        )
    except Exception as exc:
        logger.exception("Model training failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Training error: {exc}") from exc


@app.get("/api/models/metrics", tags=["Dataset & Training"])
def get_model_metrics() -> Dict[str, Any]:
    """Return latest model comparison metrics and feature importances."""
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Model metrics not found. Run /api/models/train first.")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.post("/api/predict/failure", response_model=FailurePredictionResponse, tags=["Inference"])
def predict_failure(payload: SensorInput, db: Session = Depends(get_db)) -> FailurePredictionResponse:
    """Predict binary equipment failure (Yes/No) and probability."""
    try:
        data = payload.model_dump()
        result = ml_pipeline.predict_single(data)

        # Log prediction if machine exists in DB
        machine = db.query(Machine).filter(Machine.machine_id == payload.machine_id).first()
        if machine:
            machine.failure_probability = result["failure_probability"]
            db.commit()

        return FailurePredictionResponse(**result)
    except Exception as exc:
        logger.exception("Failure prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/predict/rul", response_model=RULPredictionResponse, tags=["Inference"])
def predict_rul(payload: RULInput) -> RULPredictionResponse:
    """Predict Remaining Useful Life (days) using the trained LSTM model."""
    try:
        seq = [item.model_dump() for item in payload.sequence] if payload.sequence else None
        curr = payload.current_reading.model_dump() if payload.current_reading else None
        result = rul_model.predict_rul(machine_id=payload.machine_id, sequence=seq, current_reading=curr)
        return RULPredictionResponse(**result)
    except Exception as exc:
        logger.exception("RUL prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/health-score", response_model=HealthScoreResponse, tags=["Inference"])
def compute_health_score(payload: SensorInput, db: Session = Depends(get_db)) -> HealthScoreResponse:
    """Compute machine health score (0-100), tier, failure probability, and RUL."""
    data = payload.model_dump()
    fail_res = ml_pipeline.predict_single(data)
    rul_res = rul_model.predict_rul(machine_id=payload.machine_id, current_reading=data)
    health_res = HealthScoreEngine.calculate_health_score(
        sensor_data=data,
        failure_probability=fail_res["failure_probability"],
        rul_days=rul_res["remaining_useful_life_days"],
    )

    machine = db.query(Machine).filter(Machine.machine_id == payload.machine_id).first()
    if machine:
        machine.health_score = health_res["health_score"]
        machine.status = health_res["category"]
        machine.failure_probability = health_res["failure_probability"]
        machine.rul_days = health_res["rul_days"]
        db.add(
            PredictionRecord(
                machine_id=payload.machine_id,
                predicted_failure=(fail_res["failure_flag"] == 1),
                failure_probability=fail_res["failure_probability"],
                rul_days=health_res["rul_days"],
                health_score=health_res["health_score"],
                health_status=health_res["category"],
                model_used=fail_res["model_used"],
            )
        )
        db.commit()

    return HealthScoreResponse(**health_res)


@app.post("/api/maintenance/recommend", response_model=MaintenanceResponse, tags=["Maintenance"])
def recommend_maintenance(payload: SensorInput) -> MaintenanceResponse:
    """Generate automated prioritized maintenance recommendations for a machine reading."""
    data = payload.model_dump()
    fail_res = ml_pipeline.predict_single(data)
    rul_res = rul_model.predict_rul(machine_id=payload.machine_id, current_reading=data)
    health_res = HealthScoreEngine.calculate_health_score(
        sensor_data=data,
        failure_probability=fail_res["failure_probability"],
        rul_days=rul_res["remaining_useful_life_days"],
    )
    rec = MaintenanceRecommendationEngine.recommend(
        sensor_data=data,
        failure_probability=fail_res["failure_probability"],
        rul_days=rul_res["remaining_useful_life_days"],
        health_score=health_res["health_score"],
    )
    return MaintenanceResponse(**rec)


@app.get("/api/maintenance/calendar", tags=["Maintenance"])
def maintenance_calendar(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    """Return scheduled maintenance tasks across the fleet."""
    tasks = db.query(MaintenanceTask).order_by(MaintenanceTask.scheduled_date.asc()).all()
    return [
        {
            "id": t.id,
            "machine_id": t.machine_id,
            "priority": t.priority,
            "issue": t.issue,
            "recommendation": t.recommendation,
            "scheduled_date": t.scheduled_date,
            "estimated_downtime_hours": t.estimated_downtime_hours,
            "status": t.status,
        }
        for t in tasks
    ]


@app.post("/api/rag/upload-manual", tags=["RAG Assistant"])
async def upload_manual(
    file: UploadFile = File(...), db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """Upload and index a PDF, DOCX, or TXT maintenance manual into the RAG vector store."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    ext = Path(file.filename).suffix.lower()
    if ext not in {".pdf", ".docx", ".txt"}:
        raise HTTPException(status_code=400, detail="Only .pdf, .docx, and .txt manuals are allowed.")

    dest = MANUALS_DIR / Path(file.filename).name
    with dest.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    chunk_count = rag_engine.ingest_file(dest)
    existing = db.query(UploadedManual).filter(UploadedManual.filename == dest.name).first()
    if existing:
        existing.chunk_count = chunk_count
        existing.file_type = ext.lstrip(".")
    else:
        db.add(
            UploadedManual(
                filename=dest.name,
                file_type=ext.lstrip("."),
                chunk_count=chunk_count,
            )
        )
    db.commit()

    return {
        "status": "indexed",
        "filename": dest.name,
        "chunks_indexed": chunk_count,
        "total_manuals": rag_engine.list_manuals(),
    }


@app.post("/api/rag/ask", response_model=AskResponse, tags=["RAG Assistant"])
def ask_assistant(req: AskRequest) -> AskResponse:
    """Ask a maintenance question grounded strictly in uploaded manuals."""
    result = rag_engine.ask(req.question, top_k=req.top_k)
    return AskResponse(**result)


@app.get("/api/rag/manuals", tags=["RAG Assistant"])
def list_manuals() -> Dict[str, Any]:
    """List all manuals currently indexed in the RAG vector store."""
    return {"manuals": rag_engine.list_manuals(), "total_chunks": len(rag_engine.chunks)}


@app.post("/api/reports/generate", tags=["Reports"])
def generate_report(req: ReportRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Generate a PDF, CSV, or Excel maintenance report and return download metadata."""
    machines = get_fleet_snapshot(db)
    tasks = maintenance_calendar(db)
    out_path = ReportGenerator.generate(
        fmt=req.format,
        machines=machines,
        maintenance_tasks=tasks,
        machine_id=req.machine_id,
    )
    return {
        "status": "generated",
        "format": req.format,
        "filename": out_path.name,
        "download_url": f"/api/reports/download/{out_path.name}",
    }


@app.get("/api/reports/download/{filename}", tags=["Reports"])
def download_report(filename: str) -> FileResponse:
    """Download a generated report file."""
    safe_name = Path(filename).name
    target = REPORTS_DIR / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Report file not found.")
    return FileResponse(path=target, filename=safe_name)


@app.get("/api/eda/charts", tags=["EDA"])
def list_eda_charts() -> Dict[str, List[str]]:
    """List available generated EDA chart filenames."""
    charts = sorted(p.name for p in EDA_DIR.glob("*.png"))
    return {"charts": charts}


@app.get("/api/eda/charts/{chart_name}", tags=["EDA"])
def get_eda_chart(chart_name: str) -> FileResponse:
    """Serve an EDA PNG chart."""
    safe_name = Path(chart_name).name
    target = EDA_DIR / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="EDA chart not found.")
    return FileResponse(path=target, media_type="image/png")


WEB_DIR = BASE_DIR / "frontend" / "web"
if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")

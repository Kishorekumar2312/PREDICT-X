"""SQLAlchemy database configuration and ORM models for PredictX."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Generator

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker

from backend.config import DATABASE_URL, setup_logging

logger = setup_logging("predictx.database")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def utc_now() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(timezone.utc)


class Machine(Base):
    """Represents an industrial machine on the factory floor."""

    __tablename__ = "machines"

    id = Column(Integer, primary_key=True, index=True)
    machine_id = Column(String(32), unique=True, index=True, nullable=False)
    name = Column(String(128), nullable=False)
    machine_type = Column(String(16), nullable=False, default="M")  # L, M, H
    location = Column(String(64), nullable=False, default="Line A")
    status = Column(String(32), nullable=False, default="Operational")
    health_score = Column(Float, nullable=False, default=95.0)
    failure_probability = Column(Float, nullable=False, default=0.02)
    rul_days = Column(Float, nullable=False, default=45.0)
    last_updated = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)

    readings = relationship("SensorReading", back_populates="machine", cascade="all, delete-orphan")
    predictions = relationship("PredictionRecord", back_populates="machine", cascade="all, delete-orphan")
    maintenance_tasks = relationship("MaintenanceTask", back_populates="machine", cascade="all, delete-orphan")


class SensorReading(Base):
    """Time-series telemetry reading for a machine."""

    __tablename__ = "sensor_readings"

    id = Column(Integer, primary_key=True, index=True)
    machine_id = Column(String(32), ForeignKey("machines.machine_id"), index=True, nullable=False)
    timestamp = Column(DateTime(timezone=True), default=utc_now, index=True)
    air_temperature = Column(Float, nullable=False)
    process_temperature = Column(Float, nullable=False)
    rotational_speed = Column(Float, nullable=False)
    torque = Column(Float, nullable=False)
    tool_wear = Column(Float, nullable=False)
    vibration = Column(Float, nullable=False)
    pressure = Column(Float, nullable=False)
    machine_failure = Column(Boolean, default=False)

    machine = relationship("Machine", back_populates="readings")


class PredictionRecord(Base):
    """Audit log of failure, RUL, and health predictions."""

    __tablename__ = "prediction_records"

    id = Column(Integer, primary_key=True, index=True)
    machine_id = Column(String(32), ForeignKey("machines.machine_id"), index=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, index=True)
    predicted_failure = Column(Boolean, nullable=False)
    failure_probability = Column(Float, nullable=False)
    rul_days = Column(Float, nullable=False)
    health_score = Column(Float, nullable=False)
    health_status = Column(String(32), nullable=False)
    model_used = Column(String(64), nullable=False)

    machine = relationship("Machine", back_populates="predictions")


class MaintenanceTask(Base):
    """Scheduled or recommended maintenance action."""

    __tablename__ = "maintenance_tasks"

    id = Column(Integer, primary_key=True, index=True)
    machine_id = Column(String(32), ForeignKey("machines.machine_id"), index=True, nullable=False)
    priority = Column(String(16), nullable=False)  # Critical, High, Medium, Low
    issue = Column(String(128), nullable=False)
    recommendation = Column(Text, nullable=False)
    scheduled_date = Column(String(32), nullable=False)
    estimated_downtime_hours = Column(Float, nullable=False, default=2.0)
    status = Column(String(32), nullable=False, default="Scheduled")
    created_at = Column(DateTime(timezone=True), default=utc_now)

    machine = relationship("Machine", back_populates="maintenance_tasks")


class UploadedManual(Base):
    """Metadata for manuals indexed in the RAG system."""

    __tablename__ = "uploaded_manuals"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(256), unique=True, nullable=False)
    file_type = Column(String(16), nullable=False)
    chunk_count = Column(Integer, nullable=False, default=0)
    uploaded_at = Column(DateTime(timezone=True), default=utc_now)


class ModelRun(Base):
    """Tracks model training runs and performance metrics."""

    __tablename__ = "model_runs"

    id = Column(Integer, primary_key=True, index=True)
    run_at = Column(DateTime(timezone=True), default=utc_now)
    best_classifier = Column(String(64), nullable=False)
    accuracy = Column(Float, nullable=False)
    precision = Column(Float, nullable=False)
    recall = Column(Float, nullable=False)
    f1_score = Column(Float, nullable=False)
    roc_auc = Column(Float, nullable=False)
    lstm_rmse = Column(Float, nullable=False)
    lstm_mae = Column(Float, nullable=False)
    lstm_r2 = Column(Float, nullable=False)


def init_db() -> None:
    """Create database tables if they do not exist."""
    Base.metadata.create_all(bind=engine)
    logger.info("Database initialized successfully (%s).", DATABASE_URL.split("://")[0])


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

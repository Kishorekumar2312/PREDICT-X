"""Pydantic request and response schemas for PredictX REST API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SensorInput(BaseModel):
    """Single machine sensor payload for inference."""

    machine_id: str = Field(default="M104", description="Unique machine identifier")
    machine_type: str = Field(default="M", description="Quality/load type: L, M, or H")
    air_temperature: Optional[float] = Field(default=298.5, description="Air temperature [K]")
    process_temperature: Optional[float] = Field(default=309.2, description="Process temperature [K]")
    rotational_speed: Optional[float] = Field(default=1480.0, description="Rotational speed [rpm]")
    torque: Optional[float] = Field(default=42.5, description="Torque [Nm]")
    tool_wear: Optional[float] = Field(default=120.0, description="Tool wear [min]")
    vibration: Optional[float] = Field(default=2.8, description="Vibration RMS [mm/s]")
    pressure: Optional[float] = Field(default=6.2, description="Hydraulic/operating pressure [bar]")


class FailurePredictionResponse(BaseModel):
    machine_id: str
    failure_prediction: str
    failure_flag: int
    failure_probability: float
    model_used: str
    imputed_fields: List[str] = []


class RULInput(BaseModel):
    machine_id: str = Field(default="M104")
    sequence: Optional[List[SensorInput]] = None
    current_reading: Optional[SensorInput] = None


class RULPredictionResponse(BaseModel):
    machine_id: str
    remaining_useful_life_days: float
    display_text: str
    model_used: str


class HealthScoreResponse(BaseModel):
    machine_id: str
    health_score: float
    category: str
    color: str
    failure_probability: float
    rul_days: float


class MaintenanceRecommendationItem(BaseModel):
    trigger: str
    severity: str
    action: str
    subsystem: str
    estimated_downtime_hours: float
    recommended_within_days: int


class MaintenanceResponse(BaseModel):
    machine_id: str
    health_score: float
    overall_priority: str
    recommendations: List[MaintenanceRecommendationItem]
    scheduled_date: str


class TrainRequest(BaseModel):
    retrain_lstm: bool = Field(default=True, description="Whether to also retrain the LSTM RUL model")
    epochs: int = Field(default=12, ge=3, le=50)


class TrainResponse(BaseModel):
    status: str
    best_classifier: str
    classification_metrics: Dict[str, Any]
    lstm_metrics: Dict[str, float]
    eda_charts: List[str]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2)
    top_k: int = Field(default=4, ge=1, le=10)


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: List[Dict[str, Any]]
    found_in_manuals: bool


class ReportRequest(BaseModel):
    format: str = Field(default="pdf", pattern="^(pdf|csv|excel)$")
    machine_id: Optional[str] = None
    include_predictions: bool = True
    include_maintenance: bool = True

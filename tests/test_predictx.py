"""Comprehensive Pytest Suite covering 10+ Industrial Predictive Maintenance Scenarios & APIs."""

from __future__ import annotations

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.bootstrap import bootstrap_system
from backend.health_engine import HealthScoreEngine
from backend.main import app
from backend.maintenance_engine import MaintenanceRecommendationEngine
from backend.ml_pipeline import PredictiveMaintenancePipeline
from backend.rul_model import LSTMRemainingUsefulLife
from rag.rag_engine import ManualRAGEngine, NOT_FOUND_MESSAGE


@pytest.fixture(scope="session")
def trained_engines():
    """Ensure datasets, models, manuals, and DB are bootstrapped once for tests."""
    bootstrap_system(force_retrain=False)
    ml = PredictiveMaintenancePipeline()
    assert ml.load_artifacts()
    rul = LSTMRemainingUsefulLife()
    assert rul.load_artifacts()
    rag = ManualRAGEngine()
    if not rag.list_manuals():
        rag.ingest_directory()
    return ml, rul, rag


@pytest.fixture(scope="session")
def api_client(trained_engines):
    with TestClient(app) as client:
        yield client


def test_01_high_temperature(trained_engines):
    ml, rul, _ = trained_engines
    payload = {
        "machine_id": "M101",
        "machine_type": "H",
        "air_temperature": 302.5,
        "process_temperature": 318.0,
        "rotational_speed": 1480.0,
        "torque": 45.0,
        "tool_wear": 120.0,
        "vibration": 2.4,
        "pressure": 6.2,
    }
    fail_res = ml.predict_single(payload)
    rul_res = rul.predict_rul("M101", current_reading=payload)
    health = HealthScoreEngine.calculate_health_score(payload, fail_res["failure_probability"], rul_res["remaining_useful_life_days"])
    maint = MaintenanceRecommendationEngine.recommend(payload, fail_res["failure_probability"], rul_res["remaining_useful_life_days"], health["health_score"])
    actions = " ".join(r["action"].lower() for r in maint["recommendations"])
    assert "lubrication" in actions


def test_02_high_vibration(trained_engines):
    ml, rul, _ = trained_engines
    payload = {
        "machine_id": "M102",
        "machine_type": "M",
        "air_temperature": 299.0,
        "process_temperature": 309.5,
        "rotational_speed": 1500.0,
        "torque": 42.0,
        "tool_wear": 110.0,
        "vibration": 7.6,
        "pressure": 6.3,
    }
    fail_res = ml.predict_single(payload)
    rul_res = rul.predict_rul("M102", current_reading=payload)
    health = HealthScoreEngine.calculate_health_score(payload, fail_res["failure_probability"], rul_res["remaining_useful_life_days"])
    maint = MaintenanceRecommendationEngine.recommend(payload, fail_res["failure_probability"], rul_res["remaining_useful_life_days"], health["health_score"])
    actions = " ".join(r["action"].lower() for r in maint["recommendations"])
    assert "bearings" in actions
    assert health["health_score"] < 90.0


def test_03_missing_sensor_values(trained_engines):
    ml, _, _ = trained_engines
    payload = {
        "machine_id": "M103",
        "machine_type": "M",
        "air_temperature": None,
        "process_temperature": 310.0,
        "rotational_speed": 1500.0,
        "torque": None,
        "tool_wear": 90.0,
        "vibration": None,
        "pressure": None,
    }
    res = ml.predict_single(payload)
    assert set(res["imputed_fields"]) == {"air_temperature", "torque", "vibration", "pressure"}
    assert res["failure_prediction"] in {"Yes", "No"}


def test_04_sensor_drift(trained_engines):
    _, rul, _ = trained_engines
    healthy_seq = [
        {"air_temperature": 298.0, "process_temperature": 308.0, "rotational_speed": 1580.0, "torque": 35.0, "tool_wear": 25.0 + i, "vibration": 1.5, "pressure": 6.7}
        for i in range(15)
    ]
    drifting_seq = [
        {
            "air_temperature": 299.0 + i * 0.15,
            "process_temperature": 310.0 + i * 0.4,
            "rotational_speed": 1500.0 - i * 20.0,
            "torque": 42.0 + i * 1.4,
            "tool_wear": 160.0 + i * 4.5,
            "vibration": 2.8 + i * 0.28,
            "pressure": 6.1 - i * 0.16,
        }
        for i in range(15)
    ]
    r_healthy = rul.predict_rul("M101", sequence=healthy_seq)
    r_drift = rul.predict_rul("M104", sequence=drifting_seq)
    assert r_drift["remaining_useful_life_days"] < r_healthy["remaining_useful_life_days"]


def test_05_critical_failure(trained_engines):
    ml, rul, _ = trained_engines
    payload = {
        "machine_id": "M104",
        "machine_type": "H",
        "air_temperature": 302.5,
        "process_temperature": 318.2,
        "rotational_speed": 1010.0,
        "torque": 72.0,
        "tool_wear": 235.0,
        "vibration": 8.1,
        "pressure": 3.0,
    }
    fail_res = ml.predict_single(payload)
    rul_res = rul.predict_rul("M104", current_reading=payload)
    health = HealthScoreEngine.calculate_health_score(payload, fail_res["failure_probability"], rul_res["remaining_useful_life_days"])
    assert fail_res["failure_prediction"] == "Yes"
    assert health["category"] == "Critical"
    assert health["health_score"] < 50.0


def test_06_healthy_machine(trained_engines):
    ml, rul, _ = trained_engines
    payload = {
        "machine_id": "M108",
        "machine_type": "L",
        "air_temperature": 298.0,
        "process_temperature": 308.0,
        "rotational_speed": 1590.0,
        "torque": 35.0,
        "tool_wear": 30.0,
        "vibration": 1.4,
        "pressure": 6.8,
    }
    fail_res = ml.predict_single(payload)
    rul_res = rul.predict_rul("M108", current_reading=payload)
    health = HealthScoreEngine.calculate_health_score(payload, fail_res["failure_probability"], rul_res["remaining_useful_life_days"])
    assert fail_res["failure_prediction"] == "No"
    assert health["health_score"] >= 80.0


def test_07_false_alarm_nominal_jitter(trained_engines):
    ml, rul, _ = trained_engines
    payload = {
        "machine_id": "M105",
        "machine_type": "M",
        "air_temperature": 299.2,
        "process_temperature": 309.4,
        "rotational_speed": 1520.0,
        "torque": 40.5,
        "tool_wear": 65.0,
        "vibration": 2.3,
        "pressure": 6.4,
    }
    fail_res = ml.predict_single(payload)
    rul_res = rul.predict_rul("M105", current_reading=payload)
    health = HealthScoreEngine.calculate_health_score(payload, fail_res["failure_probability"], rul_res["remaining_useful_life_days"])
    maint = MaintenanceRecommendationEngine.recommend(payload, fail_res["failure_probability"], rul_res["remaining_useful_life_days"], health["health_score"])
    assert fail_res["failure_prediction"] == "No"
    assert maint["overall_priority"] in {"Low", "Medium"}


def test_08_multiple_sensor_faults(trained_engines):
    ml, rul, _ = trained_engines
    payload = {
        "machine_id": "M109",
        "machine_type": "H",
        "air_temperature": 302.0,
        "process_temperature": 316.5,
        "rotational_speed": 1080.0,
        "torque": 66.0,
        "tool_wear": 215.0,
        "vibration": 6.9,
        "pressure": 3.4,
    }
    fail_res = ml.predict_single(payload)
    rul_res = rul.predict_rul("M109", current_reading=payload)
    health = HealthScoreEngine.calculate_health_score(payload, fail_res["failure_probability"], rul_res["remaining_useful_life_days"])
    maint = MaintenanceRecommendationEngine.recommend(payload, fail_res["failure_probability"], rul_res["remaining_useful_life_days"], health["health_score"])
    actions_text = " ".join(r["action"].lower() for r in maint["recommendations"])
    assert len(maint["recommendations"]) >= 4
    assert "bearings" in actions_text
    assert "lubrication" in actions_text
    assert "hydraulic" in actions_text
    assert "motor" in actions_text


def test_09_low_rpm(trained_engines):
    ml, rul, _ = trained_engines
    payload = {
        "machine_id": "M106",
        "machine_type": "L",
        "air_temperature": 299.0,
        "process_temperature": 309.0,
        "rotational_speed": 980.0,
        "torque": 42.0,
        "tool_wear": 95.0,
        "vibration": 2.4,
        "pressure": 6.2,
    }
    fail_res = ml.predict_single(payload)
    rul_res = rul.predict_rul("M106", current_reading=payload)
    health = HealthScoreEngine.calculate_health_score(payload, fail_res["failure_probability"], rul_res["remaining_useful_life_days"])
    maint = MaintenanceRecommendationEngine.recommend(payload, fail_res["failure_probability"], rul_res["remaining_useful_life_days"], health["health_score"])
    actions = " ".join(r["action"].lower() for r in maint["recommendations"])
    assert "motor" in actions


def test_10_pressure_drop(trained_engines):
    ml, rul, _ = trained_engines
    payload = {
        "machine_id": "M103",
        "machine_type": "H",
        "air_temperature": 299.5,
        "process_temperature": 309.5,
        "rotational_speed": 1490.0,
        "torque": 44.0,
        "tool_wear": 100.0,
        "vibration": 2.5,
        "pressure": 3.1,
    }
    fail_res = ml.predict_single(payload)
    rul_res = rul.predict_rul("M103", current_reading=payload)
    health = HealthScoreEngine.calculate_health_score(payload, fail_res["failure_probability"], rul_res["remaining_useful_life_days"])
    maint = MaintenanceRecommendationEngine.recommend(payload, fail_res["failure_probability"], rul_res["remaining_useful_life_days"], health["health_score"])
    actions = " ".join(r["action"].lower() for r in maint["recommendations"])
    assert "hydraulic system" in actions


def test_11_rag_grounded_and_out_of_scope(trained_engines):
    _, _, rag = trained_engines
    ans_valid = rag.ask("What causes high vibration?")
    assert ans_valid["found_in_manuals"] is True
    assert "bearing" in ans_valid["answer"].lower() or "imbalance" in ans_valid["answer"].lower()

    ans_missing = rag.ask("What is the current Bitcoin market capitalization?")
    assert ans_missing["found_in_manuals"] is False
    assert ans_missing["answer"] == NOT_FOUND_MESSAGE


def test_12_api_endpoints_and_reports(api_client):
    r_ui = api_client.get("/")
    assert r_ui.status_code == 200
    assert "PredictX" in r_ui.text

    r_health = api_client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"

    r_machines = api_client.get("/api/machines")
    assert r_machines.status_code == 200
    assert len(r_machines.json()) >= 12

    sample = {
        "machine_id": "M104",
        "machine_type": "H",
        "air_temperature": 301.2,
        "process_temperature": 315.4,
        "rotational_speed": 1140.0,
        "torque": 64.0,
        "tool_wear": 218.0,
        "vibration": 6.7,
        "pressure": 3.5,
    }
    assert api_client.post("/api/predict/failure", json=sample).status_code == 200
    assert api_client.post("/api/predict/rul", json={"machine_id": "M104", "current_reading": sample}).status_code == 200
    assert api_client.post("/api/health-score", json=sample).status_code == 200
    assert api_client.post("/api/maintenance/recommend", json=sample).status_code == 200
    assert api_client.post("/api/rag/ask", json={"question": "What is the replacement interval for spindle bearings?"}).status_code == 200

    for fmt in ("pdf", "csv", "excel"):
        rep = api_client.post("/api/reports/generate", json={"format": fmt})
        assert rep.status_code == 200
        dl_url = rep.json()["download_url"]
        dl_resp = api_client.get(dl_url)
        assert dl_resp.status_code == 200
        assert len(dl_resp.content) > 100

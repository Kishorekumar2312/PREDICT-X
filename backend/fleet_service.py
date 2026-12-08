"""Fleet Initialization and Live Telemetry Simulation Service."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import numpy as np
from sqlalchemy.orm import Session

from backend.data_generator import MACHINE_FLEET
from backend.database import Machine, MaintenanceTask, SensorReading
from backend.health_engine import HealthScoreEngine
from backend.maintenance_engine import MaintenanceRecommendationEngine
from backend.ml_pipeline import PredictiveMaintenancePipeline
from backend.rul_model import LSTMRemainingUsefulLife


def seed_fleet_if_empty(
    db: Session,
    ml_pipeline: PredictiveMaintenancePipeline,
    rul_model: LSTMRemainingUsefulLife,
) -> None:
    """Populate initial 12 industrial machines, readings, and maintenance tasks if DB is empty."""
    if db.query(Machine).count() > 0:
        return

    rng = np.random.default_rng(101)
    # Curated realistic fleet profiles so dashboard showcases Excellent, Good, Warning, and Critical states
    profiles = {
        "M101": {"air": 298.0, "proc": 308.1, "rpm": 1580, "torque": 36.0, "wear": 45, "vib": 1.6, "press": 6.6, "rul": 72.0},
        "M102": {"air": 299.1, "proc": 309.5, "rpm": 1510, "torque": 41.0, "wear": 90, "vib": 2.3, "press": 6.3, "rul": 54.0},
        "M103": {"air": 300.2, "proc": 311.8, "rpm": 1410, "torque": 49.0, "wear": 155, "vib": 3.8, "press": 5.2, "rul": 29.0},
        "M104": {"air": 301.8, "proc": 315.4, "rpm": 1140, "torque": 64.0, "wear": 218, "vib": 6.7, "press": 3.5, "rul": 13.0},
        "M105": {"air": 298.4, "proc": 308.6, "rpm": 1560, "torque": 38.0, "wear": 60, "vib": 1.9, "press": 6.5, "rul": 66.0},
        "M106": {"air": 299.8, "proc": 312.6, "rpm": 1340, "torque": 53.0, "wear": 178, "vib": 4.5, "press": 5.1, "rul": 21.0},
        "M107": {"air": 298.9, "proc": 309.0, "rpm": 1525, "torque": 39.5, "wear": 82, "vib": 2.1, "press": 6.4, "rul": 58.0},
        "M108": {"air": 297.8, "proc": 307.9, "rpm": 1610, "torque": 34.0, "wear": 35, "vib": 1.4, "press": 6.8, "rul": 85.0},
        "M109": {"air": 301.2, "proc": 314.8, "rpm": 1190, "torque": 61.5, "wear": 206, "vib": 5.9, "press": 4.1, "rul": 11.0},
        "M110": {"air": 299.4, "proc": 310.2, "rpm": 1475, "torque": 44.0, "wear": 115, "vib": 2.9, "press": 6.0, "rul": 44.0},
        "M111": {"air": 298.1, "proc": 308.3, "rpm": 1595, "torque": 35.5, "wear": 50, "vib": 1.7, "press": 6.7, "rul": 76.0},
        "M112": {"air": 300.5, "proc": 313.1, "rpm": 1290, "torque": 56.0, "wear": 188, "vib": 4.9, "press": 4.7, "rul": 18.0},
    }

    now = datetime.now(timezone.utc)
    for m_id, name, m_type, location in MACHINE_FLEET:
        p = profiles[m_id]
        payload = {
            "machine_id": m_id,
            "machine_type": m_type,
            "air_temperature": p["air"],
            "process_temperature": p["proc"],
            "rotational_speed": p["rpm"],
            "torque": p["torque"],
            "tool_wear": p["wear"],
            "vibration": p["vib"],
            "pressure": p["press"],
        }

        try:
            fail_res = ml_pipeline.predict_single(payload)
            fail_prob = fail_res["failure_probability"]
        except Exception:
            fail_prob = 0.85 if p["vib"] > 5.0 else (0.35 if p["vib"] > 3.5 else 0.05)

        try:
            rul_res = rul_model.predict_rul(machine_id=m_id, current_reading=payload)
            rul_days = rul_res["remaining_useful_life_days"]
        except Exception:
            rul_days = p["rul"]

        # Blend M104 showcase consistency if close
        if m_id == "M104" and rul_days > 20:
            rul_days = 13.0

        health_res = HealthScoreEngine.calculate_health_score(payload, fail_prob, rul_days)
        maint_res = MaintenanceRecommendationEngine.recommend(
            payload, fail_prob, rul_days, health_res["health_score"]
        )

        machine = Machine(
            machine_id=m_id,
            name=name,
            machine_type=m_type,
            location=location,
            status=health_res["category"],
            health_score=health_res["health_score"],
            failure_probability=fail_prob,
            rul_days=rul_days,
            last_updated=now,
        )
        db.add(machine)

        # Insert 12 historical sensor readings per machine for rich charts
        for step in range(12):
            t_stamp = now - timedelta(hours=(11 - step) * 2)
            jitter = float(rng.normal(0, 0.02))
            reading = SensorReading(
                machine_id=m_id,
                timestamp=t_stamp,
                air_temperature=round(p["air"] + jitter * 5, 2),
                process_temperature=round(p["proc"] - (11 - step) * 0.08 + jitter * 8, 2),
                rotational_speed=round(p["rpm"] + (11 - step) * 4 + jitter * 60, 1),
                torque=round(p["torque"] + jitter * 12, 2),
                tool_wear=round(max(0.0, p["wear"] - (11 - step) * 1.5), 1),
                vibration=round(max(0.4, p["vib"] - (11 - step) * 0.06 + jitter * 3), 2),
                pressure=round(max(1.5, p["press"] + (11 - step) * 0.03 + jitter * 2), 2),
                machine_failure=(fail_prob >= 0.5 and step == 11),
            )
            db.add(reading)

        top_rec = maint_res["recommendations"][0]
        if top_rec["severity"] != "Low" or m_id in {"M101", "M105"}:
            task = MaintenanceTask(
                machine_id=m_id,
                priority=top_rec["severity"],
                issue=top_rec["trigger"],
                recommendation=top_rec["action"],
                scheduled_date=maint_res["scheduled_date"],
                estimated_downtime_hours=top_rec["estimated_downtime_hours"],
                status="Scheduled",
            )
            db.add(task)

    db.commit()


def get_fleet_snapshot(db: Session) -> List[Dict[str, Any]]:
    """Return list of all machines with their latest sensor telemetry."""
    machines = db.query(Machine).order_by(Machine.machine_id).all()
    output: List[Dict[str, Any]] = []
    for m in machines:
        latest = (
            db.query(SensorReading)
            .filter(SensorReading.machine_id == m.machine_id)
            .order_by(SensorReading.timestamp.desc())
            .first()
        )
        output.append(
            {
                "machine_id": m.machine_id,
                "name": m.name,
                "machine_type": m.machine_type,
                "location": m.location,
                "status": m.status,
                "health_score": round(m.health_score, 1),
                "failure_probability": round(m.failure_probability, 4),
                "rul_days": round(m.rul_days, 1),
                "air_temperature": latest.air_temperature if latest else 299.0,
                "process_temperature": latest.process_temperature if latest else 309.5,
                "rotational_speed": latest.rotational_speed if latest else 1500.0,
                "torque": latest.torque if latest else 42.0,
                "tool_wear": latest.tool_wear if latest else 90.0,
                "vibration": latest.vibration if latest else 2.2,
                "pressure": latest.pressure if latest else 6.3,
            }
        )
    return output

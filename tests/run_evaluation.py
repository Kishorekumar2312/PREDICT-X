"""Generates the PredictX Testing Evaluation Report in Markdown and JSON."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.bootstrap import bootstrap_system
from backend.config import REPORTS_DIR
from backend.health_engine import HealthScoreEngine
from backend.maintenance_engine import MaintenanceRecommendationEngine
from backend.ml_pipeline import PredictiveMaintenancePipeline
from backend.rul_model import LSTMRemainingUsefulLife
from rag.rag_engine import ManualRAGEngine


SCENARIOS = [
    ("High Temperature", {"machine_id": "M101", "machine_type": "H", "air_temperature": 302.5, "process_temperature": 318.0, "rotational_speed": 1480, "torque": 45, "tool_wear": 120, "vibration": 2.4, "pressure": 6.2}),
    ("High Vibration", {"machine_id": "M102", "machine_type": "M", "air_temperature": 299.0, "process_temperature": 309.5, "rotational_speed": 1500, "torque": 42, "tool_wear": 110, "vibration": 7.6, "pressure": 6.3}),
    ("Missing Sensor Values", {"machine_id": "M103", "machine_type": "M", "air_temperature": None, "process_temperature": 310.0, "rotational_speed": 1500, "torque": None, "tool_wear": 90, "vibration": None, "pressure": None}),
    ("Sensor Drift", {"machine_id": "M104", "machine_type": "H", "air_temperature": 301.0, "process_temperature": 314.0, "rotational_speed": 1280, "torque": 55, "tool_wear": 195, "vibration": 5.1, "pressure": 4.6}),
    ("Critical Failure", {"machine_id": "M104", "machine_type": "H", "air_temperature": 302.5, "process_temperature": 318.2, "rotational_speed": 1010, "torque": 72, "tool_wear": 235, "vibration": 8.1, "pressure": 3.0}),
    ("Healthy Machine", {"machine_id": "M108", "machine_type": "L", "air_temperature": 298.0, "process_temperature": 308.0, "rotational_speed": 1590, "torque": 35, "tool_wear": 30, "vibration": 1.4, "pressure": 6.8}),
    ("False Alarm", {"machine_id": "M105", "machine_type": "M", "air_temperature": 299.2, "process_temperature": 309.4, "rotational_speed": 1520, "torque": 40.5, "tool_wear": 65, "vibration": 2.3, "pressure": 6.4}),
    ("Multiple Sensor Faults", {"machine_id": "M109", "machine_type": "H", "air_temperature": 302.0, "process_temperature": 316.5, "rotational_speed": 1080, "torque": 66, "tool_wear": 215, "vibration": 6.9, "pressure": 3.4}),
    ("Low RPM", {"machine_id": "M106", "machine_type": "L", "air_temperature": 299.0, "process_temperature": 309.0, "rotational_speed": 980, "torque": 42, "tool_wear": 95, "vibration": 2.4, "pressure": 6.2}),
    ("Pressure Drop", {"machine_id": "M103", "machine_type": "H", "air_temperature": 299.5, "process_temperature": 309.5, "rotational_speed": 1490, "torque": 44, "tool_wear": 100, "vibration": 2.5, "pressure": 3.1}),
]


def generate_evaluation_report() -> Path:
    bootstrap_system(force_retrain=False)
    ml = PredictiveMaintenancePipeline()
    ml.load_artifacts()
    rul = LSTMRemainingUsefulLife()
    rul.load_artifacts()
    rag = ManualRAGEngine()

    results = []
    for name, payload in SCENARIOS:
        fail_res = ml.predict_single(payload)
        rul_res = rul.predict_rul(payload["machine_id"], current_reading=payload)
        health = HealthScoreEngine.calculate_health_score(
            payload, fail_res["failure_probability"], rul_res["remaining_useful_life_days"]
        )
        maint = MaintenanceRecommendationEngine.recommend(
            payload, fail_res["failure_probability"], rul_res["remaining_useful_life_days"], health["health_score"]
        )
        results.append(
            {
                "scenario": name,
                "machine_id": payload["machine_id"],
                "failure_prediction": fail_res["failure_prediction"],
                "failure_probability": fail_res["failure_probability"],
                "rul_days": rul_res["remaining_useful_life_days"],
                "health_score": health["health_score"],
                "health_category": health["category"],
                "top_priority": maint["overall_priority"],
                "top_action": maint["recommendations"][0]["action"],
                "imputed_fields": fail_res["imputed_fields"],
            }
        )

    rag_valid = rag.ask("What causes high vibration?")
    rag_unknown = rag.ask("What is the current Bitcoin market capitalization?")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "testing_evaluation_report.json"
    json_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "scenarios": results,
                "rag_tests": {
                    "grounded_query_found": rag_valid["found_in_manuals"],
                    "out_of_scope_response": rag_unknown["answer"],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    md_lines = [
        "# PredictX – Automated Testing & Scenario Evaluation Report",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## 1. Ten Industrial Fault & Edge-Case Scenarios",
        "",
        "| # | Scenario | Machine | Failure | Prob | RUL (Days) | Health | Tier | Priority | Top Recommendation |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(results, 1):
        md_lines.append(
            f"| {i} | {r['scenario']} | {r['machine_id']} | {r['failure_prediction']} | "
            f"{r['failure_probability']*100:.1f}% | {r['rul_days']} | {r['health_score']} | "
            f"{r['health_category']} | {r['top_priority']} | {r['top_action']} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. RAG AI Assistant Grounding Tests",
            "",
            f"- **Grounded Manual Question (`What causes high vibration?`)**: Found = `{rag_valid['found_in_manuals']}`",
            f"- **Out-of-Scope Question (`What is the current Bitcoin market capitalization?`)**: Response = `{rag_unknown['answer']}`",
        ]
    )

    md_path = REPORTS_DIR / "testing_evaluation_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return md_path


if __name__ == "__main__":
    out = generate_evaluation_report()
    print(f"Evaluation report generated at: {out}")

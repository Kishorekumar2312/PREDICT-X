"""Machine Health Score Calculator (0-100) with Status Tiers and Color Indicators."""

from __future__ import annotations

from typing import Any, Dict


def classify_health_tier(score: float) -> tuple[str, str]:
    """Map numeric health score (0-100) to (category, hex_color)."""
    if score >= 90.0:
        return "Excellent", "#16A34A"
    if score >= 75.0:
        return "Good", "#2563EB"
    if score >= 50.0:
        return "Warning", "#D97706"
    return "Critical", "#DC2626"


class HealthScoreEngine:
    """Computes normalized 0-100 health scores from telemetry, failure probability, and RUL."""

    @staticmethod
    def calculate_health_score(
        sensor_data: Dict[str, Any],
        failure_probability: float,
        rul_days: float,
    ) -> Dict[str, Any]:
        """Return health score (0-100), category label, and color indicator."""
        machine_id = str(sensor_data.get("machine_id", "M104"))

        # 1. Failure probability component (max 42 pts penalty)
        prob_penalty = min(42.0, max(0.0, failure_probability) * 42.0)

        # 2. RUL component (max 28 pts penalty as RUL drops below 60 days)
        rul_clamped = max(0.0, min(60.0, float(rul_days)))
        rul_penalty = ((60.0 - rul_clamped) / 60.0) * 28.0

        # 3. Sensor threshold anomaly penalties (max 35 pts penalty)
        sensor_penalty = 0.0
        vibration = float(sensor_data.get("vibration") or 2.2)
        proc_temp = float(sensor_data.get("process_temperature") or 309.0)
        pressure = float(sensor_data.get("pressure") or 6.4)
        rpm = float(sensor_data.get("rotational_speed") or 1500.0)
        tool_wear = float(sensor_data.get("tool_wear") or 80.0)
        torque = float(sensor_data.get("torque") or 40.0)

        if vibration > 4.0:
            sensor_penalty += min(12.0, (vibration - 4.0) * 3.0)
        if proc_temp > 312.5:
            sensor_penalty += min(10.0, (proc_temp - 312.5) * 2.5)
        if pressure < 4.8:
            sensor_penalty += min(10.0, (4.8 - pressure) * 4.0)
        if rpm < 1200.0:
            sensor_penalty += min(8.0, (1200.0 - rpm) / 50.0)
        if tool_wear > 180.0:
            sensor_penalty += min(7.0, (tool_wear - 180.0) / 10.0)
        if torque > 58.0:
            sensor_penalty += min(6.0, (torque - 58.0) * 0.4)

        raw_score = 100.0 - prob_penalty - rul_penalty - min(35.0, sensor_penalty)
        score = round(max(0.0, min(100.0, raw_score)), 1)
        category, color = classify_health_tier(score)

        return {
            "machine_id": machine_id,
            "health_score": score,
            "category": category,
            "color": color,
            "failure_probability": round(float(failure_probability), 4),
            "rul_days": round(float(rul_days), 1),
        }

"""Automated Maintenance Recommendation & Priority Scheduling Engine."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List


SEVERITY_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}


class MaintenanceRecommendationEngine:
    """Translates sensor anomalies, failure probability, and RUL into prioritized actions."""

    @staticmethod
    def recommend(
        sensor_data: Dict[str, Any],
        failure_probability: float,
        rul_days: float,
        health_score: float,
    ) -> Dict[str, Any]:
        """Generate prioritized maintenance recommendations and suggested due date."""
        machine_id = str(sensor_data.get("machine_id", "M104"))
        vibration = float(sensor_data.get("vibration") or 2.2)
        proc_temp = float(sensor_data.get("process_temperature") or 309.0)
        air_temp = float(sensor_data.get("air_temperature") or 299.0)
        pressure = float(sensor_data.get("pressure") or 6.4)
        rpm = float(sensor_data.get("rotational_speed") or 1500.0)
        tool_wear = float(sensor_data.get("tool_wear") or 80.0)
        torque = float(sensor_data.get("torque") or 40.0)

        recs: List[Dict[str, Any]] = []

        # High vibration -> Inspect bearings
        if vibration >= 5.5:
            recs.append(
                {
                    "trigger": f"High vibration ({vibration:.2f} mm/s)",
                    "severity": "Critical",
                    "action": "Inspect bearings, check shaft alignment, and perform rotor balancing.",
                    "subsystem": "Bearings & Spindle Assembly",
                    "estimated_downtime_hours": 4.0,
                    "recommended_within_days": 1,
                }
            )
        elif vibration >= 4.2:
            recs.append(
                {
                    "trigger": f"Elevated vibration ({vibration:.2f} mm/s)",
                    "severity": "High",
                    "action": "Inspect bearings and verify mounting bolt torque.",
                    "subsystem": "Bearings & Spindle Assembly",
                    "estimated_downtime_hours": 2.5,
                    "recommended_within_days": 3,
                }
            )

        # High temperature -> Check lubrication
        if proc_temp >= 314.5 or (proc_temp - air_temp) >= 14.0:
            recs.append(
                {
                    "trigger": f"High temperature ({proc_temp:.1f} K)",
                    "severity": "Critical",
                    "action": "Check lubrication oil level/viscosity and inspect heat exchanger cooling flow.",
                    "subsystem": "Lubrication & Thermal Management",
                    "estimated_downtime_hours": 3.0,
                    "recommended_within_days": 1,
                }
            )
        elif proc_temp >= 312.0:
            recs.append(
                {
                    "trigger": f"Elevated process temperature ({proc_temp:.1f} K)",
                    "severity": "Medium",
                    "action": "Check lubrication pump pressure and clean cooling fins.",
                    "subsystem": "Lubrication & Thermal Management",
                    "estimated_downtime_hours": 1.5,
                    "recommended_within_days": 5,
                }
            )

        # Low pressure -> Inspect hydraulic system
        if pressure <= 3.8:
            recs.append(
                {
                    "trigger": f"Critical pressure drop ({pressure:.2f} bar)",
                    "severity": "Critical",
                    "action": "Inspect hydraulic system for line leaks, seal wear, and relief valve failure.",
                    "subsystem": "Hydraulic System",
                    "estimated_downtime_hours": 4.5,
                    "recommended_within_days": 1,
                }
            )
        elif pressure <= 4.9:
            recs.append(
                {
                    "trigger": f"Low pressure ({pressure:.2f} bar)",
                    "severity": "High",
                    "action": "Inspect hydraulic system filters, accumulator pre-charge, and pump intake.",
                    "subsystem": "Hydraulic System",
                    "estimated_downtime_hours": 2.0,
                    "recommended_within_days": 3,
                }
            )

        # Low RPM -> Inspect motor
        if rpm <= 1100.0:
            recs.append(
                {
                    "trigger": f"Severe RPM drop ({rpm:.0f} rpm)",
                    "severity": "Critical",
                    "action": "Inspect motor windings, VFD inverter output, and drive belt tension.",
                    "subsystem": "Drive Motor & Transmission",
                    "estimated_downtime_hours": 3.5,
                    "recommended_within_days": 1,
                }
            )
        elif rpm <= 1250.0:
            recs.append(
                {
                    "trigger": f"Low RPM ({rpm:.0f} rpm)",
                    "severity": "High",
                    "action": "Inspect motor brushes/stator current and check mechanical load drag.",
                    "subsystem": "Drive Motor & Transmission",
                    "estimated_downtime_hours": 2.0,
                    "recommended_within_days": 4,
                }
            )

        # Tool wear & torque overload
        if tool_wear >= 200.0 or torque >= 62.0:
            recs.append(
                {
                    "trigger": f"High wear/torque (Wear: {tool_wear:.0f} min, Torque: {torque:.1f} Nm)",
                    "severity": "High" if tool_wear >= 210.0 else "Medium",
                    "action": "Replace worn cutting tool insert and recalibrate gearbox torque limiter.",
                    "subsystem": "Tooling & Gearbox",
                    "estimated_downtime_hours": 1.5,
                    "recommended_within_days": 2 if tool_wear >= 210.0 else 5,
                }
            )

        # Model-level risk trigger
        if (failure_probability >= 0.70 or rul_days <= 14.0) and not any(
            r["severity"] == "Critical" for r in recs
        ):
            recs.append(
                {
                    "trigger": f"Elevated ML failure risk ({failure_probability*100:.1f}%, RUL {rul_days:.1f} days)",
                    "severity": "High",
                    "action": "Schedule comprehensive preventive diagnostics and prepare spare parts kit.",
                    "subsystem": "Full Assembly",
                    "estimated_downtime_hours": 3.0,
                    "recommended_within_days": max(1, int(min(7, rul_days // 2))),
                }
            )

        if not recs:
            recs.append(
                {
                    "trigger": "All parameters within nominal operating envelope",
                    "severity": "Low",
                    "action": "Continue routine condition monitoring and scheduled preventive inspection.",
                    "subsystem": "General",
                    "estimated_downtime_hours": 0.5,
                    "recommended_within_days": 30,
                }
            )

        recs.sort(key=lambda x: (SEVERITY_ORDER.get(x["severity"], 9), x["recommended_within_days"]))
        overall_priority = recs[0]["severity"]
        min_days = recs[0]["recommended_within_days"]
        scheduled_date = (datetime.now(timezone.utc) + timedelta(days=min_days)).strftime("%Y-%m-%d")

        return {
            "machine_id": machine_id,
            "health_score": round(float(health_score), 1),
            "overall_priority": overall_priority,
            "recommendations": recs,
            "scheduled_date": scheduled_date,
        }

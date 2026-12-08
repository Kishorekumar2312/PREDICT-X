"""Synthetic Industrial Dataset Generator modeled on AI4I 2020 & NASA C-MAPSS."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from backend.config import DATASET_PATH, RUL_DATASET_PATH, setup_logging

logger = setup_logging("predictx.data_generator")

MACHINE_FLEET = [
    ("M101", "CNC Milling Spindle A1", "H", "Line A - Machining"),
    ("M102", "CNC Lathe Drive A2", "M", "Line A - Machining"),
    ("M103", "Hydraulic Press B1", "H", "Line B - Forming"),
    ("M104", "Heavy Stamping Press B2", "H", "Line B - Forming"),
    ("M105", "Robotic Weld Arm C1", "M", "Line C - Assembly"),
    ("M106", "Conveyor Gearbox C2", "L", "Line C - Assembly"),
    ("M107", "Air Compressor Unit D1", "M", "Line D - Utilities"),
    ("M108", "Chiller Pump D2", "L", "Line D - Utilities"),
    ("M109", "Turbofan Test Rig E1", "H", "Line E - Propulsion"),
    ("M110", "Precision Grinder E2", "M", "Line E - Propulsion"),
    ("M111", "Packaging Sealer F1", "L", "Line F - Packaging"),
    ("M112", "Injection Molder F2", "H", "Line F - Packaging"),
]


def generate_ai4i_industrial_dataset(
    output_path: Path = DATASET_PATH,
    n_samples: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate an AI4I 2020-compatible industrial predictive maintenance dataset.

    Includes standard AI4I columns plus vibration, pressure, Machine ID, timestamp,
    and realistic missing values/duplicates/outliers to exercise data cleaning.
    """
    rng = np.random.default_rng(seed)
    logger.info("Generating AI4I-style industrial telemetry dataset (%d rows)...", n_samples)

    machine_indices = rng.integers(0, len(MACHINE_FLEET), size=n_samples)
    machine_ids = [MACHINE_FLEET[i][0] for i in machine_indices]
    types = [MACHINE_FLEET[i][2] for i in machine_indices]

    air_temp = rng.normal(loc=300.0, scale=2.2, size=n_samples)
    process_temp = air_temp + 10.0 + rng.normal(loc=0.0, scale=1.1, size=n_samples)
    rpm = rng.normal(loc=1520.0, scale=180.0, size=n_samples).clip(900, 2900)
    torque = (40.0 + (1520.0 - rpm) * 0.015 + rng.normal(0.0, 8.5, size=n_samples)).clip(5.0, 85.0)
    tool_wear = rng.uniform(0, 245, size=n_samples)

    # Vibration [mm/s] and Pressure [bar] correlated with operating stress
    vibration = (
        1.8
        + 0.008 * tool_wear
        + 0.02 * np.maximum(0, torque - 45)
        + rng.normal(0, 0.55, size=n_samples)
    ).clip(0.4, 15.0)

    pressure = (6.5 - 0.004 * tool_wear + rng.normal(0, 0.45, size=n_samples)).clip(2.0, 9.5)

    # Inject realistic failure modes aligned with AI4I physics
    temp_diff = process_temp - air_temp
    power = torque * (rpm * 2 * np.pi / 60.0)

    twf = ((tool_wear > 205) & (rng.random(n_samples) < 0.45)).astype(int)
    hdf = ((temp_diff < 8.6) & (rpm < 1380) | (process_temp > 314.5)).astype(int)
    pwf = ((power < 3500) | (power > 9000)).astype(int)
    osf = ((tool_wear * torque > 11200) | (vibration > 6.5) | (pressure < 3.8)).astype(int)
    rnf = (rng.random(n_samples) < 0.003).astype(int)

    machine_failure = ((twf | hdf | pwf | osf | rnf) > 0).astype(int)

    # Add realistic failure signal reinforcement so models learn strong patterns
    fail_mask = machine_failure == 1
    vibration[fail_mask] += rng.uniform(1.8, 4.5, size=fail_mask.sum())
    process_temp[fail_mask] += rng.uniform(1.2, 4.0, size=fail_mask.sum())
    pressure[fail_mask] -= rng.uniform(0.6, 1.8, size=fail_mask.sum())
    pressure = pressure.clip(1.5, 9.5)

    base_time = datetime.now(timezone.utc) - timedelta(hours=n_samples // 4)
    timestamps = [
        (base_time + timedelta(minutes=15 * i)).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(n_samples)
    ]

    df = pd.DataFrame(
        {
            "UDI": np.arange(1, n_samples + 1),
            "Machine ID": machine_ids,
            "Product ID": [f"{t}{10000 + i}" for i, t in enumerate(types)],
            "Type": types,
            "Timestamp": timestamps,
            "Air temperature [K]": np.round(air_temp, 2),
            "Process temperature [K]": np.round(process_temp, 2),
            "Rotational speed [rpm]": np.round(rpm, 1),
            "Torque [Nm]": np.round(torque, 2),
            "Tool wear [min]": np.round(tool_wear, 1),
            "Vibration [mm/s]": np.round(vibration, 2),
            "Pressure [bar]": np.round(pressure, 2),
            "Machine failure": machine_failure,
            "TWF": twf,
            "HDF": hdf,
            "PWF": pwf,
            "OSF": osf,
            "RNF": rnf,
        }
    )

    # Inject small controlled missing values (~0.6%) & duplicates (~15 rows) for pipeline robustness
    for col in ["Vibration [mm/s]", "Pressure [bar]", "Torque [Nm]"]:
        miss_idx = rng.choice(df.index, size=int(0.006 * n_samples), replace=False)
        df.loc[miss_idx, col] = np.nan

    dups = df.sample(n=15, random_state=seed)
    df = pd.concat([df, dups], ignore_index=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved telemetry dataset to %s (%d rows, failure rate %.2f%%)",
                output_path, len(df), 100.0 * df["Machine failure"].mean())
    return df


def generate_cmapss_rul_dataset(
    output_path: Path = RUL_DATASET_PATH,
    n_units: int = 80,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a NASA C-MAPSS-inspired run-to-failure degradation dataset for LSTM RUL."""
    rng = np.random.default_rng(seed)
    logger.info("Generating C-MAPSS-style RUL degradation trajectories (%d units)...", n_units)

    rows = []
    for unit_id in range(1, n_units + 1):
        max_cycles = int(rng.integers(55, 130))
        machine_id = MACHINE_FLEET[(unit_id - 1) % len(MACHINE_FLEET)][0]
        wear_rate = rng.uniform(0.85, 1.25)

        for cycle in range(1, max_cycles + 1):
            progress = cycle / max_cycles  # 0 -> 1 degradation progression
            rul_days = float(max(0, max_cycles - cycle))

            # Exponential degradation curves as unit approaches end-of-life
            deg = progress ** 2.2 * wear_rate
            air_temp = 298.5 + 2.5 * deg + rng.normal(0, 0.5)
            process_temp = air_temp + 9.5 + 6.5 * deg + rng.normal(0, 0.6)
            rpm = 1580.0 - 240.0 * deg + rng.normal(0, 22.0)
            torque = 36.0 + 26.0 * deg + rng.normal(0, 1.8)
            tool_wear = 15.0 + 225.0 * progress + rng.normal(0, 3.0)
            vibration = 1.6 + 6.8 * deg + rng.normal(0, 0.25)
            pressure = 6.8 - 2.9 * deg + rng.normal(0, 0.18)

            rows.append(
                {
                    "unit_id": unit_id,
                    "machine_id": machine_id,
                    "cycle": cycle,
                    "air_temperature": round(air_temp, 2),
                    "process_temperature": round(process_temp, 2),
                    "rotational_speed": round(max(600.0, rpm), 1),
                    "torque": round(max(10.0, torque), 2),
                    "tool_wear": round(max(0.0, tool_wear), 1),
                    "vibration": round(max(0.3, vibration), 2),
                    "pressure": round(max(1.2, pressure), 2),
                    "RUL_days": round(rul_days, 1),
                }
            )

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved RUL sequence dataset to %s (%d rows)", output_path, len(df))
    return df


def ensure_datasets_exist() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ensure both telemetry and RUL datasets exist on disk, generating them if needed."""
    if not DATASET_PATH.exists():
        df_tele = generate_ai4i_industrial_dataset(DATASET_PATH)
    else:
        df_tele = pd.read_csv(DATASET_PATH)

    if not RUL_DATASET_PATH.exists():
        df_rul = generate_cmapss_rul_dataset(RUL_DATASET_PATH)
    else:
        df_rul = pd.read_csv(RUL_DATASET_PATH)

    return df_tele, df_rul

"""TensorFlow/Keras LSTM Model for Remaining Useful Life (RUL) Prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from backend.config import (
    LSTM_MODEL_PATH,
    LSTM_SCALER_PATH,
    METRICS_PATH,
    RUL_DATASET_PATH,
    setup_logging,
)

logger = setup_logging("predictx.rul_model")

RUL_SENSOR_COLS = [
    "air_temperature",
    "process_temperature",
    "rotational_speed",
    "torque",
    "tool_wear",
    "vibration",
    "pressure",
]


class LSTMRemainingUsefulLife:
    """LSTM neural network for estimating Remaining Useful Life (RUL) in days."""

    def __init__(self, seq_length: int = 15) -> None:
        self.seq_length = seq_length
        self.scaler: MinMaxScaler | None = None
        self.model: Any = None
        self.metrics: Dict[str, float] = {}

    def _build_sequences(
        self, df: pd.DataFrame, fit_scaler: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Construct sliding-window 3D tensors (samples, seq_length, features)."""
        values = df[RUL_SENSOR_COLS].values.astype(np.float32)
        if fit_scaler or self.scaler is None:
            self.scaler = MinMaxScaler()
            scaled = self.scaler.fit_transform(values)
        else:
            scaled = self.scaler.transform(values)

        df_scaled = df.copy()
        df_scaled[RUL_SENSOR_COLS] = scaled

        X_seq, y_seq = [], []
        for _, group in df_scaled.groupby("unit_id"):
            group = group.sort_values("cycle")
            feat_arr = group[RUL_SENSOR_COLS].values
            rul_arr = group["RUL_days"].values
            if len(group) <= self.seq_length:
                continue
            for idx in range(len(group) - self.seq_length):
                X_seq.append(feat_arr[idx : idx + self.seq_length])
                y_seq.append(rul_arr[idx + self.seq_length])

        return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32)

    @staticmethod
    def _create_keras_model(seq_length: int, n_features: int) -> Any:
        """Build a 2-layer LSTM regression model using TensorFlow/Keras."""
        import tensorflow as tf
        from tensorflow import keras

        tf.keras.utils.set_random_seed(42)
        model = keras.Sequential(
            [
                keras.layers.Input(shape=(seq_length, n_features)),
                keras.layers.LSTM(64, return_sequences=True),
                keras.layers.Dropout(0.2),
                keras.layers.LSTM(32, return_sequences=False),
                keras.layers.Dropout(0.15),
                keras.layers.Dense(16, activation="relu"),
                keras.layers.Dense(1, activation="linear"),
            ]
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.002),
            loss="mse",
            metrics=["mae"],
        )
        return model

    def train(self, dataset_path: Path = RUL_DATASET_PATH, epochs: int = 12) -> Dict[str, float]:
        """Train LSTM RUL estimator on C-MAPSS-style unit trajectories and evaluate."""
        df = pd.read_csv(dataset_path)
        logger.info("Training LSTM RUL model from %s (%d rows)...", dataset_path, len(df))

        # Split by unit_id to avoid sequence leakage between train and test
        units = df["unit_id"].unique()
        train_units, test_units = train_test_split(units, test_size=0.2, random_state=42)

        train_df = df[df["unit_id"].isin(train_units)].copy()
        test_df = df[df["unit_id"].isin(test_units)].copy()

        X_train, y_train = self._build_sequences(train_df, fit_scaler=True)
        X_test, y_test = self._build_sequences(test_df, fit_scaler=False)

        self.model = self._create_keras_model(self.seq_length, len(RUL_SENSOR_COLS))
        self.model.fit(
            X_train,
            y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=32,
            verbose=0,
        )

        y_pred = self.model.predict(X_test, verbose=0).flatten()
        y_pred = np.maximum(0.0, y_pred)

        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))

        self.metrics = {
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "r2_score": round(r2, 4),
            "epochs": epochs,
            "sequence_length": self.seq_length,
        }
        logger.info("LSTM RUL Evaluation -> RMSE=%.3f, MAE=%.3f, R2=%.4f", rmse, mae, r2)

        # Save model and scaler
        self.model.save(LSTM_MODEL_PATH)
        joblib.dump({"scaler": self.scaler, "seq_length": self.seq_length}, LSTM_SCALER_PATH)

        # Update metrics JSON
        metrics_data: Dict[str, Any] = {}
        if METRICS_PATH.exists():
            try:
                metrics_data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            except Exception:
                metrics_data = {}
        metrics_data["lstm_metrics"] = self.metrics
        METRICS_PATH.write_text(json.dumps(metrics_data, indent=2), encoding="utf-8")

        return self.metrics

    def load_artifacts(self) -> bool:
        """Load trained LSTM model and scaler from disk."""
        if not (LSTM_MODEL_PATH.exists() and LSTM_SCALER_PATH.exists()):
            return False
        from tensorflow import keras

        self.model = keras.models.load_model(LSTM_MODEL_PATH)
        bundle = joblib.load(LSTM_SCALER_PATH)
        self.scaler = bundle["scaler"]
        self.seq_length = bundle.get("seq_length", 15)
        return True

    def predict_rul(
        self,
        machine_id: str = "M104",
        sequence: List[Dict[str, Any]] | None = None,
        current_reading: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Predict Remaining Useful Life in days from sequence or single snapshot."""
        if self.model is None and not self.load_artifacts():
            raise RuntimeError("Trained LSTM RUL model not found. Please run training first.")

        defaults = {
            "air_temperature": 298.5,
            "process_temperature": 309.2,
            "rotational_speed": 1480.0,
            "torque": 42.5,
            "tool_wear": 120.0,
            "vibration": 2.8,
            "pressure": 6.2,
        }

        def extract_row(item: Dict[str, Any]) -> List[float]:
            return [
                float(item.get(col) if item.get(col) is not None else defaults[col])
                for col in RUL_SENSOR_COLS
            ]

        if sequence and len(sequence) >= 2:
            rows = [extract_row(r) for r in sequence[-self.seq_length :]]
            while len(rows) < self.seq_length:
                rows.insert(0, rows[0])
        else:
            snap = current_reading or defaults
            base_row = extract_row(snap)
            # Synthesize a realistic recent trend window ending in the current snapshot
            rows = []
            for step in range(self.seq_length):
                factor = 1.0 - 0.04 * (self.seq_length - 1 - step) / max(1, self.seq_length - 1)
                step_row = [
                    base_row[0],
                    base_row[1] - (1.0 - factor) * 1.5,
                    base_row[2] + (1.0 - factor) * 35.0,
                    base_row[3] * (0.94 + 0.06 * factor),
                    max(0.0, base_row[4] - (1.0 - factor) * 15.0),
                    max(0.4, base_row[5] * (0.85 + 0.15 * factor)),
                    base_row[6] + (1.0 - factor) * 0.25,
                ]
                rows.append(step_row)

        arr = np.array(rows, dtype=np.float32)
        arr_scaled = self.scaler.transform(arr)
        tensor = np.expand_dims(arr_scaled, axis=0)

        pred_days = float(self.model.predict(tensor, verbose=0)[0][0])
        pred_days = round(max(0.5, min(140.0, pred_days)), 1)

        return {
            "machine_id": machine_id,
            "remaining_useful_life_days": pred_days,
            "display_text": f"Machine ID: {machine_id} | Remaining Useful Life: {int(round(pred_days))} Days",
            "model_used": "TensorFlow/Keras LSTM",
        }

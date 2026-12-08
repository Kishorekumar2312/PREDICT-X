"""End-to-End Machine Learning Pipeline for Equipment Failure Prediction and EDA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from backend.config import (
    BEST_CLASSIFIER_PATH,
    DATASET_PATH,
    EDA_DIR,
    FEATURE_INFO_PATH,
    METRICS_PATH,
    SCALER_PATH,
    setup_logging,
)

logger = setup_logging("predictx.ml_pipeline")

RAW_SENSOR_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Vibration [mm/s]",
    "Pressure [bar]",
]

ENGINEERED_FEATURES = [
    "Temp_Diff_K",
    "Mechanical_Power_W",
    "Wear_Torque_Strain",
    "Vibration_Temp_Index",
    "Pressure_Deviation",
    "Type_Encoded",
]

ALL_MODEL_FEATURES = RAW_SENSOR_COLUMNS + ENGINEERED_FEATURES


class PredictiveMaintenancePipeline:
    """Object-oriented ML pipeline for cleaning, EDA, feature engineering, training, and inference."""

    def __init__(self, dataset_path: Path = DATASET_PATH) -> None:
        self.dataset_path = dataset_path
        self.scaler: StandardScaler | None = None
        self.best_model: Any = None
        self.best_model_name: str = ""
        self.selected_features: List[str] = ALL_MODEL_FEATURES.copy()
        self.feature_medians: Dict[str, float] = {}
        self.metrics_summary: Dict[str, Any] = {}

    def load_data(self, path: Path | None = None) -> pd.DataFrame:
        """Load dataset from CSV."""
        target = path or self.dataset_path
        df = pd.read_csv(target)
        logger.info("Loaded dataset from %s: shape=%s", target, df.shape)
        return df

    def clean_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Remove duplicates, impute missing values, and cap extreme outliers via IQR."""
        initial_rows = len(df)
        df = df.copy()

        # Standardize column aliases if user uploads custom CSV
        rename_map = {
            "air_temperature": "Air temperature [K]",
            "process_temperature": "Process temperature [K]",
            "rotational_speed": "Rotational speed [rpm]",
            "torque": "Torque [Nm]",
            "tool_wear": "Tool wear [min]",
            "vibration": "Vibration [mm/s]",
            "pressure": "Pressure [bar]",
            "machine_failure": "Machine failure",
            "machine_id": "Machine ID",
            "type": "Type",
        }
        df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)

        # Ensure optional vibration/pressure exist if pure AI4I CSV is uploaded
        if "Vibration [mm/s]" not in df.columns:
            df["Vibration [mm/s]"] = 2.0 + 0.01 * df.get("Tool wear [min]", 50.0)
        if "Pressure [bar]" not in df.columns:
            df["Pressure [bar]"] = 6.2
        if "Type" not in df.columns:
            df["Type"] = "M"

        # 1. Duplicate removal
        df = df.drop_duplicates()
        duplicates_removed = initial_rows - len(df)

        # 2. Missing value handling
        missing_before = int(df[RAW_SENSOR_COLUMNS].isna().sum().sum())
        for col in RAW_SENSOR_COLUMNS:
            median_val = float(df[col].median()) if not df[col].dropna().empty else 0.0
            self.feature_medians[col] = median_val
            df[col] = df[col].fillna(median_val)
        df["Type"] = df["Type"].fillna("M")

        # 3. Outlier detection & IQR capping (preserve failure signals by using 3.0 * IQR)
        outlier_counts: Dict[str, int] = {}
        for col in RAW_SENSOR_COLUMNS:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                lower = q1 - 3.0 * iqr
                upper = q3 + 3.0 * iqr
                outliers = int(((df[col] < lower) | (df[col] > upper)).sum())
                outlier_counts[col] = outliers
                df[col] = df[col].clip(lower=lower, upper=upper)
            else:
                outlier_counts[col] = 0

        cleaning_report = {
            "initial_rows": initial_rows,
            "final_rows": len(df),
            "duplicates_removed": duplicates_removed,
            "missing_values_imputed": missing_before,
            "outliers_capped": outlier_counts,
        }
        logger.info("Data cleaning complete: %s", cleaning_report)
        return df, cleaning_report

    @staticmethod
    def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
        """Create domain-specific physics and wear features."""
        df = df.copy()
        type_map = {"L": 0.0, "M": 1.0, "H": 2.0}

        df["Temp_Diff_K"] = df["Process temperature [K]"] - df["Air temperature [K]"]
        df["Mechanical_Power_W"] = df["Torque [Nm]"] * (df["Rotational speed [rpm]"] * 2.0 * np.pi / 60.0)
        df["Wear_Torque_Strain"] = df["Tool wear [min]"] * df["Torque [Nm]"]
        df["Vibration_Temp_Index"] = df["Vibration [mm/s]"] * (df["Process temperature [K]"] / 300.0)
        df["Pressure_Deviation"] = np.abs(6.5 - df["Pressure [bar]"])
        df["Type_Encoded"] = df["Type"].map(type_map).fillna(1.0)
        return df

    def generate_eda_charts(self, df: pd.DataFrame, feature_importances: Dict[str, float]) -> List[str]:
        """Generate and save all 7 required EDA charts into reports/eda/."""
        EDA_DIR.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid", palette="Blues_d")
        chart_paths: List[str] = []

        numeric_cols = RAW_SENSOR_COLUMNS + ["Temp_Diff_K", "Mechanical_Power_W", "Machine failure"]

        # 1. Correlation Heatmap
        plt.figure(figsize=(11, 8))
        corr = df[numeric_cols].corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True)
        plt.title("PredictX – Sensor & Failure Correlation Heatmap", fontsize=14, fontweight="bold")
        plt.tight_layout()
        p1 = EDA_DIR / "correlation_heatmap.png"
        plt.savefig(p1, dpi=150)
        plt.close()
        chart_paths.append(str(p1))

        # 2. Sensor Trends (First 200 readings)
        sample_df = df.head(200).reset_index(drop=True)
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        axes[0].plot(sample_df.index, sample_df["Process temperature [K]"], color="#1D4ED8", label="Process Temp (K)")
        axes[0].set_ylabel("Temp (K)")
        axes[0].legend(loc="upper right")
        axes[1].plot(sample_df.index, sample_df["Vibration [mm/s]"], color="#DC2626", label="Vibration (mm/s)")
        axes[1].set_ylabel("Vibration")
        axes[1].legend(loc="upper right")
        axes[2].plot(sample_df.index, sample_df["Pressure [bar]"], color="#0EA5E9", label="Pressure (bar)")
        axes[2].set_ylabel("Pressure")
        axes[2].set_xlabel("Telemetry Sample Index")
        axes[2].legend(loc="upper right")
        fig.suptitle("PredictX – Industrial Sensor Telemetry Trends", fontsize=14, fontweight="bold")
        plt.tight_layout()
        p2 = EDA_DIR / "sensor_trends.png"
        plt.savefig(p2, dpi=150)
        plt.close()
        chart_paths.append(str(p2))

        # 3. Failure Distribution
        plt.figure(figsize=(8, 5))
        counts = df["Machine failure"].value_counts().sort_index()
        bars = plt.bar(["Healthy (0)", "Failure (1)"], [counts.get(0, 0), counts.get(1, 0)], color=["#2563EB", "#DC2626"])
        for bar in bars:
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20, f"{int(bar.get_height())}", ha="center", fontweight="bold")
        plt.title("PredictX – Equipment Failure Class Distribution", fontsize=13, fontweight="bold")
        plt.ylabel("Record Count")
        plt.tight_layout()
        p3 = EDA_DIR / "failure_distribution.png"
        plt.savefig(p3, dpi=150)
        plt.close()
        chart_paths.append(str(p3))

        # 4. Feature Importance
        plt.figure(figsize=(10, 6))
        sorted_imp = sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)
        names = [x[0] for x in sorted_imp]
        vals = [x[1] for x in sorted_imp]
        sns.barplot(x=vals, y=names, color="#2563EB")
        plt.title("PredictX – Feature Importance Ranking", fontsize=13, fontweight="bold")
        plt.xlabel("Relative Importance Score")
        plt.tight_layout()
        p4 = EDA_DIR / "feature_importance.png"
        plt.savefig(p4, dpi=150)
        plt.close()
        chart_paths.append(str(p4))

        # 5. Pair Plots (subset for readability and speed)
        pair_cols = [
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Vibration [mm/s]",
            "Machine failure",
        ]
        pair_sample = df[pair_cols].sample(n=min(600, len(df)), random_state=42)
        pair_grid = sns.pairplot(pair_sample, hue="Machine failure", palette={0: "#2563EB", 1: "#DC2626"}, corner=True)
        pair_grid.fig.suptitle("PredictX – Multivariate Sensor Pair Plot", y=1.02, fontweight="bold")
        p5 = EDA_DIR / "pair_plots.png"
        pair_grid.savefig(p5, dpi=120)
        plt.close("all")
        chart_paths.append(str(p5))

        # 6. Histograms
        df[RAW_SENSOR_COLUMNS].hist(figsize=(14, 9), bins=25, color="#3B82F6", edgecolor="white")
        plt.suptitle("PredictX – Sensor Value Histograms", fontsize=14, fontweight="bold")
        plt.tight_layout()
        p6 = EDA_DIR / "histograms.png"
        plt.savefig(p6, dpi=140)
        plt.close()
        chart_paths.append(str(p6))

        # 7. Boxplots by Failure State
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        box_cols = [
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
            "Vibration [mm/s]",
            "Pressure [bar]",
        ]
        for ax, col in zip(axes.flatten(), box_cols):
            sns.boxplot(data=df, x="Machine failure", y=col, ax=ax, hue="Machine failure", palette={0: "#60A5FA", 1: "#EF4444"}, legend=False)
            ax.set_title(col, fontsize=10, fontweight="bold")
        fig.suptitle("PredictX – Sensor Boxplots by Failure State", fontsize=14, fontweight="bold")
        plt.tight_layout()
        p7 = EDA_DIR / "boxplots.png"
        plt.savefig(p7, dpi=140)
        plt.close()
        chart_paths.append(str(p7))

        logger.info("Generated %d EDA charts in %s", len(chart_paths), EDA_DIR)
        return chart_paths

    def train(self, df_raw: pd.DataFrame | None = None) -> Dict[str, Any]:
        """Execute full ML pipeline: clean, engineer, select, scale, train, evaluate, persist."""
        if df_raw is None:
            df_raw = self.load_data()

        df_clean, cleaning_report = self.clean_data(df_raw)
        df_feat = self.engineer_features(df_clean)

        X = df_feat[ALL_MODEL_FEATURES]
        y = df_feat["Machine failure"].astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Feature selection scoring via ANOVA F-value
        selector = SelectKBest(score_func=f_classif, k=min(10, len(ALL_MODEL_FEATURES)))
        selector.fit(X_train, y_train)
        selected_mask = selector.get_support()
        top_selected = [col for col, keep in zip(ALL_MODEL_FEATURES, selected_mask) if keep]
        # Keep all engineered + raw features for full predictive signal while recording selection scores
        self.selected_features = ALL_MODEL_FEATURES.copy()

        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train[self.selected_features])
        X_test_scaled = self.scaler.transform(X_test[self.selected_features])

        scale_pos = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))

        candidates = {
            "Random Forest": RandomForestClassifier(
                n_estimators=200, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
            ),
            "XGBoost": XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.08,
                scale_pos_weight=scale_pos,
                eval_metric="logloss",
                random_state=42,
            ),
            "LightGBM": LGBMClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.08,
                class_weight="balanced",
                random_state=42,
                verbose=-1,
            ),
            "Logistic Regression": LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=42
            ),
        }

        comparison: Dict[str, Dict[str, Any]] = {}
        best_score = -1.0
        best_name = ""
        best_estimator = None

        for name, clf in candidates.items():
            clf.fit(X_train_scaled, y_train)
            y_pred = clf.predict(X_test_scaled)
            y_prob = clf.predict_proba(X_test_scaled)[:, 1]

            acc = float(accuracy_score(y_test, y_pred))
            prec = float(precision_score(y_test, y_pred, zero_division=0))
            rec = float(recall_score(y_test, y_pred, zero_division=0))
            f1 = float(f1_score(y_test, y_pred, zero_division=0))
            roc = float(roc_auc_score(y_test, y_prob))
            cm = confusion_matrix(y_test, y_pred).tolist()

            comparison[name] = {
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(roc, 4),
                "confusion_matrix": cm,
            }
            logger.info("%s -> Acc=%.4f, F1=%.4f, ROC_AUC=%.4f", name, acc, f1, roc)

            composite = 0.6 * f1 + 0.4 * roc
            if composite > best_score:
                best_score = composite
                best_name = name
                best_estimator = clf

        self.best_model = best_estimator
        self.best_model_name = best_name

        # Compute feature importances from tree-based best model or RF fallback
        rf_ref = candidates["Random Forest"]
        imp_source = self.best_model if hasattr(self.best_model, "feature_importances_") else rf_ref
        importances = {
            feat: round(float(val), 4)
            for feat, val in zip(self.selected_features, imp_source.feature_importances_)
        }

        eda_charts = self.generate_eda_charts(df_feat, importances)

        # Persist artifacts
        joblib.dump(self.best_model, BEST_CLASSIFIER_PATH)
        joblib.dump(self.scaler, SCALER_PATH)
        feature_meta = {
            "selected_features": self.selected_features,
            "kbest_top_features": top_selected,
            "feature_medians": self.feature_medians,
            "best_model_name": self.best_model_name,
            "feature_importances": importances,
        }
        FEATURE_INFO_PATH.write_text(json.dumps(feature_meta, indent=2), encoding="utf-8")

        self.metrics_summary = {
            "best_classifier": self.best_model_name,
            "models": comparison,
            "cleaning_report": cleaning_report,
            "kbest_top_features": top_selected,
            "feature_importances": importances,
            "eda_charts": [Path(p).name for p in eda_charts],
        }
        # Merge with existing LSTM metrics if present
        if METRICS_PATH.exists():
            try:
                existing = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
                if "lstm_metrics" in existing:
                    self.metrics_summary["lstm_metrics"] = existing["lstm_metrics"]
            except Exception:
                pass

        METRICS_PATH.write_text(json.dumps(self.metrics_summary, indent=2), encoding="utf-8")
        logger.info("Best classifier selected: %s", self.best_model_name)
        return self.metrics_summary

    def load_artifacts(self) -> bool:
        """Load trained classifier, scaler, and feature metadata from disk."""
        if not (BEST_CLASSIFIER_PATH.exists() and SCALER_PATH.exists() and FEATURE_INFO_PATH.exists()):
            return False
        self.best_model = joblib.load(BEST_CLASSIFIER_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        meta = json.loads(FEATURE_INFO_PATH.read_text(encoding="utf-8"))
        self.selected_features = meta["selected_features"]
        self.feature_medians = meta["feature_medians"]
        self.best_model_name = meta["best_model_name"]
        if METRICS_PATH.exists():
            self.metrics_summary = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        return True

    def predict_single(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Predict failure flag & probability for a single machine sensor payload."""
        if self.best_model is None and not self.load_artifacts():
            raise RuntimeError("Trained failure classifier not found. Please run training first.")

        col_mapping = {
            "air_temperature": "Air temperature [K]",
            "process_temperature": "Process temperature [K]",
            "rotational_speed": "Rotational speed [rpm]",
            "torque": "Torque [Nm]",
            "tool_wear": "Tool wear [min]",
            "vibration": "Vibration [mm/s]",
            "pressure": "Pressure [bar]",
        }

        imputed_fields: List[str] = []
        row: Dict[str, Any] = {"Type": payload.get("machine_type", "M") or "M"}
        for key, col in col_mapping.items():
            val = payload.get(key)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                val = self.feature_medians.get(col, 0.0)
                imputed_fields.append(key)
            row[col] = float(val)

        df_in = pd.DataFrame([row])
        df_feat = self.engineer_features(df_in)
        X_scaled = self.scaler.transform(df_feat[self.selected_features])

        prob = float(self.best_model.predict_proba(X_scaled)[0][1])
        pred_flag = int(prob >= 0.5)

        return {
            "machine_id": payload.get("machine_id", "M104"),
            "failure_prediction": "Yes" if pred_flag == 1 else "No",
            "failure_flag": pred_flag,
            "failure_probability": round(prob, 4),
            "model_used": self.best_model_name,
            "imputed_fields": imputed_fields,
        }

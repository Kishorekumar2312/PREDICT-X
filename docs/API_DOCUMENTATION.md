# PredictX – REST API Documentation

Base URL (Local): `http://localhost:8000`  
Interactive Swagger UI: `http://localhost:8000/docs`

---

## 1. System & Fleet Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Check backend readiness, loaded models, and indexed manuals |
| `GET` | `/api/machines` | List all monitored machines with latest telemetry & health score |
| `GET` | `/api/machines/{machine_id}/history` | Historical sensor readings & maintenance tasks for a machine |

---

## 2. Dataset & Model Training

### `POST /api/dataset/upload`
- **Content-Type**: `multipart/form-data` (`file`: `.csv`)
- **Response**: Row count, column names, and active dataset path.

### `POST /api/models/train`
- **Request Body**:
```json
{
  "retrain_lstm": true,
  "epochs": 12
}
```
- **Response**: Best selected classifier, comparison metrics (Accuracy, Precision, Recall, F1, ROC AUC, Confusion Matrix), LSTM metrics (RMSE, MAE, R²), and generated EDA chart filenames.

### `GET /api/models/metrics`
- Returns persisted model evaluation metrics and feature importances.

---

## 3. Inference & Recommendations

### `POST /api/predict/failure`
- **Request Body**:
```json
{
  "machine_id": "M104",
  "machine_type": "H",
  "air_temperature": 301.2,
  "process_temperature": 315.4,
  "rotational_speed": 1140.0,
  "torque": 64.0,
  "tool_wear": 218.0,
  "vibration": 6.7,
  "pressure": 3.5
}
```
- **Response**: `failure_prediction` (`"Yes"` / `"No"`), `failure_probability`, `model_used`, `imputed_fields`.

### `POST /api/predict/rul`
- **Request Body**: `{"machine_id": "M104", "current_reading": {...}}` or `"sequence": [{...}, ...]`
- **Response**: `remaining_useful_life_days`, `display_text` (e.g., `"Machine ID: M104 | Remaining Useful Life: 13 Days"`).

### `POST /api/health-score`
- Accepts `SensorInput` and returns `health_score` (0–100), `category` (`Excellent`/`Good`/`Warning`/`Critical`), `color`, `failure_probability`, and `rul_days`.

### `POST /api/maintenance/recommend`
- Accepts `SensorInput` and returns prioritized recommendations (`Critical` -> `Low`), subsystems, downtime estimates, and `scheduled_date`.

### `GET /api/maintenance/calendar`
- Returns scheduled fleet maintenance tasks ordered by due date.

---

## 4. RAG AI Assistant

### `POST /api/rag/upload-manual`
- **Content-Type**: `multipart/form-data` (`file`: `.pdf`, `.docx`, or `.txt`)
- Indexes the manual into chunks and updates the vector store.

### `POST /api/rag/ask`
- **Request Body**:
```json
{
  "question": "What causes high vibration?",
  "top_k": 4
}
```
- **Response**: Grounded `answer`, `sources` (filename, chunk ID, relevance score, excerpt), and `found_in_manuals` boolean. Returns `"I couldn't find this information in the uploaded manuals."` if unavailable.

---

## 5. Reports & EDA

### `POST /api/reports/generate`
- **Request Body**: `{"format": "pdf" | "csv" | "excel", "machine_id": null}`
- **Response**: `filename` and `download_url`.

### `GET /api/reports/download/{filename}`
- Downloads the generated PDF, CSV, or Excel report.

### `GET /api/eda/charts` & `GET /api/eda/charts/{chart_name}`
- Lists and serves generated EDA PNG visualizations.

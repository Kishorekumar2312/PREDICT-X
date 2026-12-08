# PredictX – User Manual

Welcome to **PredictX – Industrial Predictive Maintenance System**. This guide walks plant operators, reliability engineers, and students through every feature of the platform.

## 1. Dashboard Navigation

Use the left sidebar to switch between the 6 operational modules and toggle **Dark Mode** or filter machines by **Machine ID / Name**, **Health Tier**, and **Load Type (`L`, `M`, `H`)**.

### 📊 Fleet Overview
- **KPI Cards**: Displays total monitored machines, average fleet health, critical alerts, high failure risk count, and mean fleet Remaining Useful Life (RUL).
- **Live Machine Status Matrix**: Sortable table showing health scores, failure probabilities, RUL days, and key sensors.
- **Spotlight Health Gauge**: Select any machine (such as `M104`) to inspect its color-coded radial health gauge:
  - **90–100 (Green)**: Excellent
  - **75–89 (Blue)**: Good
  - **50–74 (Amber)**: Warning
  - **0–49 (Red)**: Critical
- **Sensor Telemetry Trends**: Interactive Plotly line charts for vibration, pressure, process temperature, and air temperature.

### 🔬 Machine Diagnostics & Lab
- Adjust sensor sliders (Air/Process Temp, RPM, Torque, Tool Wear, Vibration, Pressure) and click **Run PredictX AI Diagnostics**.
- Instantly view Failure Prediction (`Yes`/`No`), LSTM RUL estimate, Health Score gauge, and prioritized maintenance recommendations (e.g., *High vibration → Inspect bearings*).

### 📅 Maintenance Calendar
- Filter scheduled tasks by priority (`Critical`, `High`, `Medium`, `Low`) and inspect the timeline chart showing upcoming maintenance dates per machine.

### 🤖 RAG AI Assistant
- Upload `.pdf`, `.docx`, or `.txt` equipment maintenance manuals.
- Ask natural-language troubleshooting questions (e.g., *"What causes high vibration?"*, *"What is the replacement interval for spindle bearings?"*).
- Every answer includes source citations. If a topic is not present in the uploaded manuals, PredictX strictly responds: `"I couldn't find this information in the uploaded manuals."`.

### 🧠 ML Pipeline & EDA
- Compare Accuracy, Precision, Recall, F1 Score, and ROC AUC across Random Forest, XGBoost, LightGBM, and Logistic Regression, plus LSTM RUL metrics (RMSE, MAE, R²).
- Browse all 7 automatically generated Exploratory Data Analysis charts and retrain models on demand.

### 📄 Reports & Data Upload
- Export fleet-wide or machine-specific reports in **PDF**, **CSV**, or **Excel** format.
- Upload a custom AI4I-compatible CSV dataset to clean, engineer features, and retrain the classifier.

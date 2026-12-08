# ⚙️ PredictX – Industrial Predictive Maintenance System

**PredictX** is a production-ready AI-powered predictive maintenance platform built to simulate a real industrial manufacturing environment. It predicts equipment failures before they occur, estimates Remaining Useful Life (RUL) using a TensorFlow/Keras LSTM network, computes normalized 0–100 machine health scores, generates prioritized maintenance schedules, exports PDF/CSV/Excel reports, and includes a Retrieval-Augmented Generation (RAG) AI Assistant grounded strictly in uploaded maintenance manuals.

---

## ✨ Key Capabilities

- **End-to-End ML Pipeline (`backend/ml_pipeline.py`)**: Data loading, duplicate removal, median imputation, IQR outlier capping, physics-based feature engineering, StandardScaler normalization, SelectKBest feature selection, and 7 automated EDA charts (`reports/eda/`).
- **Automated Failure Classifier Selection**: Benchmarks **Random Forest**, **XGBoost**, **LightGBM**, and **Logistic Regression** on Accuracy, Precision, Recall, F1 Score, ROC AUC, and Confusion Matrix—automatically selecting and persisting the winning model.
- **Deep Learning RUL Estimator (`backend/rul_model.py`)**: 2-layer **TensorFlow/Keras LSTM** trained on multivariate degradation sequences (C-MAPSS-inspired trajectories) evaluated via RMSE, MAE, and R² Score.
- **Health Score Engine (`backend/health_engine.py`)**: Assigns a 0–100 score (`90–100 Excellent`, `75–89 Good`, `50–74 Warning`, `0–49 Critical`) with color indicators.
- **Maintenance Recommendation Engine (`backend/maintenance_engine.py`)**: Automatically maps sensor faults (High Vibration → Inspect bearings, High Temperature → Check lubrication, Low Pressure → Inspect hydraulic system, Low RPM → Inspect motor) into a prioritized schedule.
- **Manual-Grounded RAG AI Assistant (`rag/rag_engine.py`)**: Upload `.pdf`, `.docx`, or `.txt` manuals and query maintenance procedures. Answers strictly from uploaded manuals and responds `"I couldn't find this information in the uploaded manuals."` if unavailable.
- **FastAPI REST API (`backend/main.py`)**: Full REST endpoints backed by SQLAlchemy ORM (SQLite for dev, PostgreSQL for production).
- **Industrial Blue-and-White Streamlit Dashboard (`dashboard/app.py`)**: KPI cards, Plotly health gauges, sensor trends, interactive fault simulator, maintenance calendar, RAG chat, EDA gallery, and dark mode toggle.
- **Multi-Format Reports (`backend/report_generator.py`)**: One-click **PDF**, **CSV**, and **Excel** exports.

---

## 📁 Project Structure

```text
├── backend/                # FastAPI API, ORM database, ML pipeline, LSTM RUL, health, maintenance, reports
├── dashboard/              # Streamlit industrial dashboard
├── data/                   # Telemetry datasets, RUL sequences, sample manuals, SQLite DB
├── docs/                   # Architecture, ER diagram, API docs, User Manual, Deployment Guide, PPTX slides
├── frontend/               # Theme styling & UI helpers
├── models/                 # Trained classifier, scalers, LSTM model (.keras), metrics JSON
├── rag/                    # LangChain + FAISS / TF-IDF + OpenAI/Gemini RAG assistant
├── reports/                # Generated PDF/CSV/Excel reports, EDA plots, testing evaluation report
├── tests/                  # 12+ automated test scenarios & evaluation report generator
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate datasets, train ML + LSTM models, generate EDA charts & seed DB
python -m backend.bootstrap

# 3. Start FastAPI backend (Terminal 1)
python -m uvicorn backend.main:app --reload --port 8000

# 4. Start Streamlit dashboard (Terminal 2)
python -m streamlit run dashboard/app.py
```

- **Enterprise Web Portal (Company Demo UI)**: `http://localhost:8000/` *(also deployable on Netlify via `netlify.toml`)*
- **Streamlit Dashboard**: `http://localhost:8501`
- **API Swagger Docs**: `http://localhost:8000/docs`

---

## 🧪 Testing & Verification

```bash
python -m pytest -v
python tests/run_evaluation.py
```

---

## 📚 Documentation

- [System Architecture](docs/ARCHITECTURE.md)
- [ER Diagram](docs/ER_DIAGRAM.md)
- [API Documentation](docs/API_DOCUMENTATION.md)
- [User Manual](docs/USER_MANUAL.md)
- [Installation Guide](docs/INSTALLATION_GUIDE.md)
- [Deployment Guide (Local, Docker, Streamlit Cloud, Render, Railway)](docs/DEPLOYMENT_GUIDE.md)
- [Presentation Slides Outline](docs/PRESENTATION_SLIDES.md) & `docs/PredictX_Presentation.pptx`

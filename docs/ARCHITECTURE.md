# PredictX – System Architecture

## Overview

PredictX follows a modular, decoupled 4-layer architecture designed for industrial telemetry ingestion, real-time ML/DL inference, grounded RAG knowledge retrieval, and executive visualization.

```mermaid
flowchart TB
    subgraph DataLayer["1. Data & Knowledge Sources"]
        CSV["AI4I / C-MAPSS Telemetry CSVs"]
        Manuals["PDF / DOCX / TXT Maintenance Manuals"]
        Sensors["Simulated Live Machine Sensors"]
    end

    subgraph EngineLayer["2. AI & Analytics Engines"]
        ML["PredictiveMaintenancePipeline\n(Cleaning, Feature Eng, RF / XGBoost / LightGBM / LR)"]
        LSTM["LSTMRemainingUsefulLife\n(TensorFlow/Keras Sequence RUL)"]
        Health["HealthScoreEngine (0-100 Score & Tier)"]
        Maint["MaintenanceRecommendationEngine\n(Rule + Risk Priority Planner)"]
        RAG["ManualRAGEngine\n(LangChain Splitter + FAISS / TF-IDF + OpenAI/Gemini)"]
    end

    subgraph BackendLayer["3. Backend & Persistence"]
        API["FastAPI REST API (backend/main.py)"]
        DB[("SQLite Dev / PostgreSQL Prod\n(SQLAlchemy ORM)")]
        Reports["ReportGenerator (PDF / CSV / Excel)"]
    end

    subgraph PresentationLayer["4. Industrial UI"]
        UI["Streamlit Dashboard (dashboard/app.py)\nBlue & White Theme + Dark Mode"]
    end

    CSV --> ML
    CSV --> LSTM
    Manuals --> RAG
    Sensors --> API
    API --> ML
    API --> LSTM
    ML --> Health
    LSTM --> Health
    Health --> Maint
    API --> RAG
    API --> DB
    API --> Reports
    UI <--> API
    UI <--> DB
```

## Key Architectural Decisions

1. **Automated Best-Model Selection**: Every training run benchmarks Random Forest, XGBoost, LightGBM, and Logistic Regression on Accuracy, Precision, Recall, F1, and ROC-AUC, automatically persisting the winning classifier (`models/best_classifier.joblib`).
2. **Dual-Horizon Diagnostics**: Binary failure probability answers *whether* a machine is failing now, while the 2-layer Keras LSTM answers *when* failure will occur in days (RUL).
3. **Strict RAG Grounding**: `ManualRAGEngine` indexes uploaded manuals using LangChain chunking + SentenceTransformer/FAISS dense search blended with TF-IDF lexical scoring. Queries outside the uploaded manuals strictly return `"I couldn't find this information in the uploaded manuals."`.
4. **Zero-Config Development, Production-Ready Scaling**: Runs locally on SQLite out of the box and switches seamlessly to PostgreSQL via `DATABASE_URL`.

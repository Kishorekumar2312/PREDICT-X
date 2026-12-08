# PredictX – Installation Guide

## Prerequisites

- **Python**: 3.12+ (tested on Python 3.12 and 3.13)
- **RAM**: 4 GB minimum (8 GB recommended for TensorFlow LSTM & SentenceTransformers)
- **Disk Space**: ~2 GB free for ML/DL dependencies and artifacts
- **Optional**: Docker & Docker Compose for containerized deployment

---

## Step 1: Clone or Open the Project

```bash
cd "d:\PROJECT\PREDICT X"
```

## Step 2: Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

## Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Step 4: Configure Environment Variables (Optional)

```bash
cp .env.example .env
```
- By default, PredictX runs on SQLite (`sqlite:///./data/predictx.db`) and offline-capable TF-IDF + FAISS RAG.
- To enable LLM synthesis with OpenAI or Gemini, set `OPENAI_API_KEY` or `GEMINI_API_KEY` in `.env`.
- To use PostgreSQL instead of SQLite, set `DATABASE_URL=postgresql+psycopg2://user:pass@host:5432/predictx_db`.

## Step 5: Bootstrap Datasets, Train Models & Seed Database

```bash
python -m backend.bootstrap
```
This automatically generates the AI4I & C-MAPSS-style datasets, cleans data, generates 7 EDA charts in `reports/eda/`, trains & compares 4 classification models + the Keras LSTM RUL model, indexes sample manuals, and seeds the database.

## Step 6: Run the Applications

**Terminal 1 – FastAPI Backend:**
```bash
python -m uvicorn backend.main:app --reload --port 8000
```
Swagger docs: `http://localhost:8000/docs`

**Terminal 2 – Streamlit Dashboard:**
```bash
python -m streamlit run dashboard/app.py
```
Dashboard UI: `http://localhost:8501`

## Step 7: Run Tests & Evaluation Report

```bash
python -m pytest -v
python tests/run_evaluation.py
```

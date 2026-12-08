# PredictX – Deployment Guide

PredictX supports deployment on **Local Machines**, **Docker / Docker Compose**, **Streamlit Cloud**, **Render**, and **Railway**.

---

## 1. Local Machine

1. Install dependencies: `pip install -r requirements.txt`
2. Bootstrap models: `python -m backend.bootstrap`
3. Start FastAPI: `uvicorn backend.main:app --host 0.0.0.0 --port 8000`
4. Start Streamlit: `streamlit run dashboard/app.py --server.port 8501`

---

## 2. Docker & Docker Compose (Backend + Dashboard + PostgreSQL)

```bash
docker compose up --build -d
```
- **Dashboard**: `http://localhost:8501`
- **FastAPI Swagger**: `http://localhost:8000/docs`
- **PostgreSQL**: `localhost:5432`

To run the single combined container via `Dockerfile`:
```bash
docker build -t predictx:latest .
docker run -p 8000:8000 -p 8501:8501 predictx:latest
```

---

## 3. Streamlit Cloud (Frontend + Integrated AI Engines)

`dashboard/app.py` automatically bootstraps models and SQLite persistence when launched standalone, making Streamlit Cloud deployment effortless:

1. Push the repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch, and set **Main file path** to:
   `dashboard/app.py`
4. (Optional) Add Secrets in Streamlit Cloud Settings:
   ```toml
   OPENAI_API_KEY = "sk-..."
   GEMINI_API_KEY = "..."
   ```
5. Click **Deploy**.

---

## 4. Render (FastAPI Backend + Managed PostgreSQL)

1. Push repository to GitHub.
2. Create a **PostgreSQL** database on Render and copy its `Internal Database URL` (convert `postgres://` to `postgresql+psycopg2://` if needed).
3. Create a **Web Service** on Render:
   - **Environment**: Python 3
   - **Build Command**: `pip install -r requirements.txt && python -m backend.bootstrap`
   - **Start Command**: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
   - **Environment Variables**:
     - `DATABASE_URL` = `<your Render PostgreSQL URL>`
     - `OPENAI_API_KEY` / `GEMINI_API_KEY` (optional)
4. (Optional) Create a second Web Service for Streamlit:
   - **Start Command**: `streamlit run dashboard/app.py --server.port $PORT --server.address 0.0.0.0`

---

## 5. Railway (Full Stack via Dockerfile or Procfile)

1. Connect your GitHub repository in [railway.app](https://railway.app).
2. Add a **PostgreSQL** plugin to your Railway project.
3. Add a service for the FastAPI Backend:
   - **Start Command**: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
   - Link `DATABASE_URL` from the PostgreSQL service.
4. Add a second service for the Streamlit Dashboard:
   - **Start Command**: `streamlit run dashboard/app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
5. Railway automatically provisions HTTPS endpoints for both services.

# FoodOps AI — Deployment Guide

## 1. Local Development / Evaluation (Zero External Infrastructure)
1. Ensure Python virtual environment `.venv` and built frontend `frontend/dist/` exist (already built).
2. Run:
   ```powershell
   .\.venv\Scripts\python.exe run_foodops.py
   ```
   - Backend API + Static React UI: `http://localhost:8000`
   - Swagger API Docs: `http://localhost:8000/api/docs`
   - Local database: `foodops.db` (auto-created and seeded idempotently on startup).

3. Optional Vite Hot-Reload Mode:
   ```powershell
   .\.venv\Scripts\python.exe run_foodops.py --dev
   ```
   - Frontend: `http://localhost:5173` (proxies `/api` to `http://127.0.0.1:8000`).

## 2. Production Docker Compose (PostgreSQL + Redis + FastAPI + Nginx)
1. Copy `.env.example` to `.env` and set strong secrets (`FOODOPS_SECRET_KEY`, `POSTGRES_PASSWORD`).
2. Start services:
   ```bash
   docker compose up --build -d
   ```
3. Run Alembic database migrations inside backend container:
   ```bash
   docker compose exec backend alembic -c backend/alembic.ini upgrade head
   ```

## 3. Environment Variables Reference
See [.env.example](file:///c:/VIT/TY/DS/CP/.env.example) for `FOODOPS_DATABASE_URL`, `FOODOPS_SECRET_KEY`, `FOODOPS_CORS_ORIGINS`, `REDIS_URL`, optional `OPENAI_API_KEY` / `GEMINI_API_KEY`, and integration credentials.

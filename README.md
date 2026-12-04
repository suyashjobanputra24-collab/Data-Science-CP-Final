# FoodOps AI — AI-Powered Food Delivery Operations & Intelligence Platform

**FoodOps AI** is a full-stack, multi-tenant SaaS operational intelligence platform evolved from the *Food Delivery Time Prediction and Customer Satisfaction Risk Intelligence* project. It serves **FoodOps Kitchen** (cloud kitchens & multi-outlet restaurant chains) and **FoodOps Enterprise** (food delivery aggregators and fleet networks) on a shared AI intelligence engine.

---

## Key Capabilities

- **Dual Operating Environments:** Switch seamlessly between **FoodOps Kitchen** (prep throughput, kitchen capacity, outlet reliability) and **FoodOps Enterprise** (zone SLA risk, delivery network hotspots, fleet analytics).
- **Multi-Model ML & Uncertainty Engine (`src/`):**
  - **Delivery Time Regression:** `HistGradientBoostingRegressor` (`MAE = 2.59 min`, `RMSE = 3.32 min`, $R^2 = 0.9406$) benchmarked against 5 candidate architectures.
  - **Split Conformal Prediction:** Distribution-free 90% prediction intervals (`89.45%` empirical coverage, margin $\pm 5.20\text{ min}$).
  - **Cost-Sensitive Dissatisfaction Risk:** `Balanced HistGradientBoosting` (`65.14%` minority recall) & `Calibrated Balanced Random Forest` (`ROC-AUC = 0.9068`, `Brier = 0.0622`).
  - **Explainable AI (SHAP):** Global and per-order `TreeExplainer` attributions explaining *why* a delivery is delayed or at risk.
  - **Priority Risk Queue (Audited & Fixed):** Fixed index-alignment bug in queue evaluation—achieving **100.0% Precision@10%/20%/30%** (`1.61x` operational lift) and **PR-AUC = 0.9894**.
  - **Chronological Demand Forecasting:** Hourly/daily/outlet volume forecasts (`MAE = 1.98 orders/hr`) with zero temporal leakage.
  - **Isolation Forest Anomaly Detection:** Flags multivariate operational outliers (`4.0%` / `220` orders).
  - **Kitchen Capacity, Retention Indicators, What-If Simulator & Action Engine.**
- **Full-Stack SaaS Architecture (`backend/` & `frontend/`):**
  - **Backend:** FastAPI + SQLAlchemy ORM + Alembic migrations (PostgreSQL in production via `DATABASE_URL`, SQLite local fallback `foodops.db`), bcrypt + JWT auth, 5-role RBAC, API keys, audit logs, CSV/Excel import validation, ReportLab PDF & CSV exports, and a controlled AI Business Assistant.
  - **Frontend:** React + TypeScript + Vite + Tailwind CSS + Recharts dark enterprise dashboard with all **15 sidebar modules**, order detail SHAP drawer, spatial delivery zone plot, and live simulators.

---

## Quick Start (Local Windows / Linux / macOS)

### 1. Run the Full SaaS Platform (Single Command)
```powershell
.\.venv\Scripts\python.exe run_foodops.py
```
- Opens **FoodOps AI Dashboard** at `http://localhost:8000` (served from `frontend/dist/` via FastAPI).
- Interactive OpenAPI Swagger Docs: `http://localhost:8000/api/docs`.
- For frontend hot-reload dev mode (`http://localhost:5173`): `.\.venv\Scripts\python.exe run_foodops.py --dev`.

### 2. Demo Credentials (Pre-Seeded Isolated Tenants)
Password for all demo accounts: `FoodOps@2026`
- **Tenant 1 — CloudBite Kitchens (5,000 orders, 4 outlets):**
  - `ops@cloudbite.ai` (`ops_manager`)
  - `kitchen@cloudbite.ai` (`kitchen_manager`)
  - `orgadmin@cloudbite.ai` (`org_admin`)
  - `analyst@cloudbite.ai` (`analyst` — read-only RBAC demo)
  - `admin@foodops.ai` (`super_admin`)
- **Tenant 2 — MetroEats Aggregator Network (500 orders, 2 outlets):**
  - `ops@metroeats.ai` (`org_admin` — verifies strict tenant data isolation)

### 3. Preserve & Run Legacy CLI Pipeline & All 25 Automated Tests
```powershell
# Run all 25 unit & integration tests (13 legacy ML + 12 SaaS/API/RBAC/Isolation tests)
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v

# Run canonical ML pipeline CLI
.\.venv\Scripts\python.exe main.py --auto
```

---

## Data Provenance & Research Integrity Disclosure
- The canonical dataset (`data/food_delivery_prototype_raw.csv`, 5,500 canonical rows post-deduplication, `seed=42`) is an **academic synthetic prototype**.
- Geographic coordinates, customer IDs, courier IDs, and 30-day calendar timestamps in the SaaS layer are **deterministic demo overlays** clearly labeled across the UI and documentation.
- Mock/sandbox integrations (`POS`, `OMS`, `Fleet`, `Maps`, `Weather`, `SMS/WhatsApp`) never pretend to be live integrations and list exact required environment credentials.

---

## Documentation Index
- [Product Overview](file:///c:/VIT/TY/DS/CP/docs/PRODUCT_OVERVIEW.md)
- [System Architecture](file:///c:/VIT/TY/DS/CP/docs/SYSTEM_ARCHITECTURE.md)
- [ML Model Documentation](file:///c:/VIT/TY/DS/CP/docs/ML_MODEL_DOCUMENTATION.md)
- [API Documentation](file:///c:/VIT/TY/DS/CP/docs/API_DOCUMENTATION.md)
- [Database Schema](file:///c:/VIT/TY/DS/CP/docs/DATABASE_SCHEMA.md)
- [Security Architecture](file:///c:/VIT/TY/DS/CP/docs/SECURITY.md)
- [Deployment Guide](file:///c:/VIT/TY/DS/CP/docs/DEPLOYMENT_GUIDE.md)
- [Testing Report](file:///c:/VIT/TY/DS/CP/docs/TESTING_REPORT.md)
- [Implementation Status](file:///c:/VIT/TY/DS/CP/docs/IMPLEMENTATION_STATUS.md)

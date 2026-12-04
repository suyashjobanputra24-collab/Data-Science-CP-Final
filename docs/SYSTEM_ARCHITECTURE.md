# FoodOps AI — System Architecture

## 1. High-Level Architecture Diagram

```mermaid
flowchart LR
    UI["React + TypeScript + Tailwind + Recharts\n(15 SaaS Modules | Kitchen & Enterprise Modes)"]
    API["FastAPI REST Gateway\n(JWT / API-Key Auth, RBAC, Rate Limiter)"]
    DB[("PostgreSQL / SQLite\nMulti-Tenant Schema")]
    ML["Unified FoodOpsMLService\n(HGB, Conformal, RF, SHAP, IsoForest, Forecast)"]
    INT["Integration Interfaces\n(POS, OMS, Fleet, Maps, Weather, SMS - Mock/Ready)"]

    UI -->|"Bearer JWT / HTTPS"| API
    API --> DB
    API --> ML
    API --> INT
```

## 2. Repository Structure

```text
c:/VIT/TY/DS/CP/
├── src/                         # Canonical & upgraded ML/AI engine (preserved + extended)
│   ├── config.py                # Centralized thresholds, weights, schema
│   ├── data_loader.py           # Canonical dataset loader & schema validator
│   ├── data_cleaning.py         # Deduplication, median/mode imputation, winsorization
│   ├── conformal_prediction.py  # Finite-sample Split Conformal Predictor
│   ├── risk_intelligence.py     # Fixed & upgraded queue scoring, PR-AUC, calibration
│   ├── xai_explainer.py         # SHAP TreeExplainer (global + local order explanations)
│   ├── prep_time_model.py       # Dedicated kitchen prep time regressor
│   ├── demand_forecasting.py    # Chronological hourly/daily/outlet demand forecasting
│   ├── kitchen_capacity.py      # Capacity utilization & overload warning engine
│   ├── retention_intelligence.py# Descriptive customer retention indicators
│   ├── anomaly_detection.py     # Isolation Forest operational outlier detection
│   ├── scenario_simulator.py    # Counterfactual what-if simulator
│   └── action_engine.py         # Structured rule-based recommendation engine
├── backend/
│   ├── alembic/                 # Schema migrations
│   ├── app/
│   │   ├── core/                # Settings, bcrypt/JWT security, RBAC & tenant deps
│   │   ├── db/                  # SQLAlchemy ORM models, session, idempotent seeder
│   │   ├── services/            # ml_service, assistant_service, report_service
│   │   ├── api/                 # auth, operations, intelligence, platform routers
│   │   └── main.py              # FastAPI app + SPA static serving + rate limiter
│   └── Dockerfile
├── frontend/                    # React 19 + TypeScript + Vite 6 + Tailwind v4 + Recharts
│   ├── src/
│   │   ├── api/client.ts
│   │   ├── components/          # Layout (15 nav items), LoginView, OrderDetailDrawer
│   │   └── pages/               # 15 full-featured SaaS modules
│   └── Dockerfile
├── tests/
│   ├── test_suite.py            # 13 original ML & pipeline tests (preserved)
│   └── test_foodops_saas.py     # 12 SaaS, ML, RBAC, Tenant Isolation & API tests
├── docker-compose.yml           # Postgres 16 + Redis 7 + FastAPI + Nginx Frontend
├── run_foodops.py               # One-command launcher
└── main.py                      # Legacy CLI pipeline (--auto, --benchmark)
```

## 3. Multi-Tenant & Shared-Engine Design
Every query in `backend/app/api/` resolves `current_user.organization_id` strictly from the verified JWT or hashed API key—never from a client-supplied org parameter—ensuring strict tenant data isolation while sharing the in-memory `FoodOpsMLService` inference pipelines.

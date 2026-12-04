# FoodOps AI — REST API Documentation

Base URL: `/api/v1` | Interactive Swagger UI: `/api/docs`

All endpoints except `/health`, `/auth/login`, `/auth/token`, and `/auth/register` require either `Authorization: Bearer <JWT>` or `X-API-Key: <key>`.

## Authentication
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/auth/login` | Authenticate email + password, returns JWT carrying `org_id` and `role`. |
| `POST` | `/auth/register` | Create a new isolated tenant organization and initial `org_admin`. |
| `GET` | `/auth/me` | Return authenticated user profile & tenant metadata. |

## Operations & Risk Intelligence
| Method | Endpoint | Roles | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/overview` | Any | Tenant KPIs, hourly trend, high-priority alerts, outlet table. |
| `GET` | `/orders` | Any | Searchable, filterable, paginated order list. |
| `GET` | `/orders/{order_id}` | Any | Order detail + local SHAP explanation + structured recommendations + logs. |
| `POST` | `/orders/{order_id}/intervene` | `org_admin`, `ops_manager`, `kitchen_manager` | Record intervention status & notes. |
| `GET` | `/live-operations` | Any | Active `PREPARING`/`IN_TRANSIT` queue + Isolation Forest anomalies. |
| `GET` | `/risk-queue` | Any | Prioritized queue + PR-AUC, Lift@K, calibration bins, resolution history. |

## AI Predictions, Forecasting, Kitchen & Network
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/predictions/benchmarks` | Regression, classification, prep-time, conformal & global SHAP benchmarks. |
| `POST` | `/predictions/predict` | Single-order prediction + prep forecast + 90% conformal bounds + local SHAP. |
| `POST` | `/simulator/what-if` | Counterfactual what-if simulation (with causal disclaimer). |
| `GET` | `/forecasting` | Chronological 24h & 7-day demand forecasts, peak hours, outlet split. |
| `GET` | `/kitchen-intelligence` | Outlet capacity utilization %, overload warnings, prep trends. |
| `GET` | `/delivery-network` | Zone delay rates, traffic impact, distance bands, courier stats, map points. |
| `GET` | `/customers/retention` | Descriptive customer retention indicators. |
| `GET` | `/outlets` | Cross-outlet reliability & SLA benchmarking. |
| `POST` | `/outlets` | Create outlet (`org_admin`, `ops_manager`). |

## Assistant, Reports, Data Imports, Integrations & Admin
| Method | Endpoint | Roles | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/assistant/query` | Any | Controlled natural-language query over live tenant DB & ML outputs. |
| `GET` | `/reports/export/csv` | Any | Download tenant orders & AI scores as CSV. |
| `GET` | `/reports/export/pdf` | Any | Download executive operations report as PDF. |
| `POST` | `/data-import/upload` | `org_admin`, `ops_manager`, `analyst` | Upload CSV/Excel, apply column mapping, audit missingness, optional ingestion. |
| `GET` | `/integrations` | Any | List POS/OMS/Fleet/Maps/Weather/SMS sandbox configs. |
| `PATCH` | `/integrations/{id}` | `org_admin` | Toggle sandbox status. |
| `GET` | `/admin/organization` | Any | View tenant info, users, API keys, audit logs. |
| `POST` | `/admin/users` | `org_admin` | Invite tenant user with RBAC role. |
| `POST` | `/admin/api-keys` | `org_admin` | Generate hashed tenant API key (plaintext shown once). |

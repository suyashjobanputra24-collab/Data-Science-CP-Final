# FoodOps AI — Database Schema

Defined in `backend/app/db/models.py` with Alembic migrations in `backend/alembic/`. Supports **PostgreSQL** (`FOODOPS_DATABASE_URL`) and **SQLite** local fallback (`foodops.db`).

```mermaid
erDiagram
    Organization ||--o{ Brand : owns
    Organization ||--o{ Outlet : operates
    Organization ||--o{ User : employs
    Organization ||--o{ Order : scopes
    Organization ||--o{ ApiKey : issues
    Organization ||--o{ AuditLog : records
    Organization ||--o{ DatasetImport : tracks
    Organization ||--o{ IntegrationConfig : configures
    Brand ||--o{ Outlet : groups
    Outlet ||--o{ Order : fulfills
    Order ||--o{ InterventionLog : logs
```

## Core Tables
- **`organizations`**: Multi-tenant root (`id`, `name`, `slug`, `environment_mode`, `plan_tier`, `is_active`).
- **`brands`**: Brand groupings inside an organization (`id`, `organization_id`, `name`, `cuisine_type`).
- **`outlets`**: Kitchen/restaurant hubs (`organization_id`, `brand_id`, `code`, `name`, `city`, `zone_name`, `latitude`, `longitude`, `hourly_capacity`, `sla_target_min`).
- **`users`**: Tenant-scoped RBAC users (`organization_id`, `outlet_id`, `email`, `full_name`, `hashed_password`, `role`).
- **`orders`**: Canonical 14 attributes + simulated geo/date overlays + ML intelligence columns (`predicted_prep_min`, `predicted_delivery_min`, `conformal_lower_min`, `conformal_upper_min`, `delay_probability`, `dissatisfaction_probability`, `priority_risk_score`, `risk_category`, `is_anomaly`, `anomaly_score`, `anomaly_reason`, `intervention_status`), indexed on `(organization_id, priority_risk_score)` and `(organization_id, outlet_id)`.
- **`intervention_logs`**: Immutable operator action trail linked to `orders`.
- **`dataset_imports`**: Audit log of CSV/Excel uploads, missingness reports, and column mappings.
- **`api_keys`**: Stores `key_prefix` + SHA-256 `key_hash` (plaintext never persisted).
- **`audit_logs`**: Security & operational audit trail per tenant.
- **`integration_configs`**: Mock/sandbox connector registry per tenant.

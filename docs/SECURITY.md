# FoodOps AI — Security & Multi-Tenant Isolation

## 1. Authentication & Credential Storage
- **Password Hashing:** `bcrypt` with per-password random salt (`rounds=12`) via `backend/app/core/security.py`.
- **Stateless Tokens:** HS256-signed JWTs (`PyJWT`) carrying `sub`, `org_id`, `role`, and `exp`.
- **API Keys:** Cryptographically random `fops_live_...` keys; only the prefix and SHA-256 digest are stored in `api_keys`.
- **Secret Management:** All secrets (`FOODOPS_SECRET_KEY`, `FOODOPS_DATABASE_URL`, optional `OPENAI_API_KEY` / `GEMINI_API_KEY`) are read from environment variables and never exposed to `frontend/`.

## 2. Role-Based Access Control (RBAC)
Supported roles enforced server-side via `require_roles(...)` in `backend/app/core/deps.py`:
- `super_admin`
- `org_admin` (user management, API keys, integration toggles, org settings, outlets, interventions)
- `ops_manager` (outlets, interventions, dataset imports)
- `kitchen_manager` (order interventions)
- `analyst` (read-only dashboards, predictions, simulator, reports, dataset validation)

## 3. Strict Tenant Isolation
- `organization_id` is always derived from the verified JWT/API-key `User` record—never accepted from query params or request bodies.
- All SQLAlchemy queries filter explicitly on `organization_id == current_user.organization_id`.
- Verified by automated cross-tenant tests (`test_strict_tenant_isolation` in `tests/test_foodops_saas.py`).

## 4. Operational & Assistant Guardrails
- **Rate Limiting:** In-memory sliding-window middleware (`FOODOPS_RATE_LIMIT_RPM`, default 300 req/min/IP).
- **AI Assistant Safety:** Routes natural-language prompts to safe, parameterized SQLAlchemy queries—never executing raw user SQL.
- **No Unapproved Automated Actions:** Action recommendations require human approval (`requires_human_approval=True`) before any external POS/courier mutation.

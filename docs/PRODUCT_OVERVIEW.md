# FoodOps AI — Product Overview

## 1. Vision & Target Market
**FoodOps AI** transforms raw delivery telemetry into proactive operational decisions across two unified operating modes powered by one shared AI intelligence engine:

### A. FoodOps Kitchen (Cloud Kitchens & Multi-Outlet Restaurant Chains)
- **Kitchen Capacity Intelligence:** Real-time active ticket count, next-hour demand pressure, utilization %, bottleneck detection, and overload warnings.
- **Preparation-Time Intelligence:** Dedicated preparation-time prediction (`src/prep_time_model.py`) and hourly prep trends.
- **Outlet Performance & Benchmarking:** Reliability scoring, SLA breach rates, average prep/delivery times, and gross revenue across brands and outlets.
- **Customer Retention Indicators:** Descriptive indicators tracking repeat dissatisfaction, delay exposure, and order value.

### B. FoodOps Enterprise (Delivery Aggregators & Fleet Networks)
- **Network-Wide ETA & Conformal Bounds:** `HistGradientBoosting` delivery duration forecasts wrapped in distribution-free 90% Split Conformal Prediction intervals.
- **Prioritized Risk Triage Queue:** Multi-factor scoring (`0–100`) ranking orders by delay probability, dissatisfaction probability, delay severity, and prediction uncertainty.
- **Delivery Network Intelligence:** Spatial zone visualization, traffic impact analysis, distance-band scaling, and courier performance metrics.
- **Isolation Forest Anomaly Detection:** Automated identification of extreme ETA discrepancies, abnormal durations, and kitchen outliers.
- **What-If Scenario Simulation & AI Business Assistant:** Interactive capacity/traffic counterfactual sandbox and natural-language analytics assistant.

---

## 2. Explicit Scope & Operational Guardrails
1. **Human-in-the-Loop Controls:** Recommendations include problem, evidence, suggested action, impact note, and priority level, but never auto-cancel orders, auto-issue refunds, or reassign couriers without authorized integrations.
2. **Honest Demo Boundaries:** Prototype uses the canonical 5,500-record dataset with clearly labeled simulated overlays for outlet coordinates, customer/courier IDs, and 30-day calendar timestamps.
3. **Mock Integrations:** External connectors (`POS`, `OMS`, `Fleet`, `Maps`, `Weather`, `Twilio`) run in `MOCK_SANDBOX` / `READY_FOR_CREDENTIALS` mode until real API keys are configured.
